from __future__ import annotations

import argparse
import math
import os
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
ACTION_DIM = len(ACTIONS)
OBS_DIM = 18

N_PREV = 30
OBS_STACK = 30
USE_OBS_DELTA = True

HIST_DIM = N_PREV * ACTION_DIM
STACK_DIM = OBS_DIM * OBS_STACK
DELTA_DIM = OBS_DIM if USE_OBS_DELTA else 0
STEP_DIM = 1
INPUT_DIM = STACK_DIM + DELTA_DIM + HIST_DIM + STEP_DIM


class RunningStats:
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0

    def update(self, x: float):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.M2 += d * (x - self.mean)

    @property
    def var(self):
        return self.M2 / max(1, self.n - 1)

    @property
    def std(self):
        return math.sqrt(self.var + 1e-8)

    def normalise(self, x: np.ndarray):
        return (x - self.mean) / (self.std + 1e-8)


class TemporalEncoder:
    def __init__(self):
        self.action_buf = deque([0] * N_PREV, maxlen=N_PREV)
        self.obs_buf = deque(
            [np.zeros(OBS_DIM, dtype=np.float32) for _ in range(OBS_STACK)],
            maxlen=OBS_STACK,
        )
        self.prev_obs = np.zeros(OBS_DIM, dtype=np.float32)
        self.step_count = 0
        self.last_actions = deque([], maxlen=8)

    def reset(self, obs: np.ndarray | None = None):
        self.action_buf = deque([0] * N_PREV, maxlen=N_PREV)
        z = (
            np.zeros(OBS_DIM, dtype=np.float32)
            if obs is None
            else obs.astype(np.float32)
        )
        self.obs_buf = deque([z.copy() for _ in range(OBS_STACK)], maxlen=OBS_STACK)
        self.prev_obs = z.copy()
        self.step_count = 0
        self.last_actions = deque([], maxlen=8)

    def push_action(self, action_idx: int):
        self.action_buf.append(action_idx)
        self.last_actions.append(action_idx)

    def push_obs(self, obs: np.ndarray):
        obs = obs.astype(np.float32)
        self.obs_buf.append(obs.copy())
        self.prev_obs = obs.copy()
        self.step_count += 1

    def encode_actions(self):
        vec = np.zeros(HIST_DIM, dtype=np.float32)
        for i, a in enumerate(self.action_buf):
            vec[i * ACTION_DIM + a] = 1.0
        return vec

    def encode_obs_stack(self):
        return np.concatenate(list(self.obs_buf), axis=0)

    def encode_delta(self, obs: np.ndarray):
        obs = obs.astype(np.float32)
        return obs - self.prev_obs

    def augment(self, obs: np.ndarray):
        obs = obs.astype(np.float32)
        stack = self.encode_obs_stack()
        delta = (
            self.encode_delta(obs)
            if USE_OBS_DELTA
            else np.empty((0,), dtype=np.float32)
        )
        hist = self.encode_actions()
        step_feat = np.array([min(1.0, self.step_count / 1000.0)], dtype=np.float32)
        return np.concatenate([stack, delta, hist, step_feat], axis=0)

    def turning_streak(self):
        if len(self.last_actions) < 6:
            return 0
        turn_actions = {0, 1, 3, 4}
        if all(a in turn_actions for a in self.last_actions):
            left = sum(a in {0, 1} for a in self.last_actions)
            right = sum(a in {3, 4} for a in self.last_actions)
            if max(left, right) >= 5:
                return len(self.last_actions)
        return 0


class LSTMPolicy(nn.Module):
    def __init__(self, hidden_size: int = 192):
        super().__init__()
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(INPUT_DIM, 384)
        self.ln1 = nn.LayerNorm(384)
        self.fc2 = nn.Linear(384, 192)
        self.ln2 = nn.LayerNorm(192)
        self.fc3 = nn.Linear(192, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.policy_head = nn.Linear(hidden_size, ACTION_DIM)
        self.value_head = nn.Linear(hidden_size, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def forward(self, x, hidden):
        x = torch.tanh(self.fc1(x))
        x = self.ln1(x)
        x = torch.tanh(self.fc2(x))
        x = self.ln2(x)
        x = torch.tanh(self.fc3(x))
        x, hidden = self.lstm(x, hidden)
        logits = self.policy_head(x)
        values = self.value_head(x).squeeze(-1)
        return logits, values, hidden

    def init_hidden(self, batch_size: int = 1):
        h = torch.zeros(1, batch_size, self.hidden_size)
        c = torch.zeros(1, batch_size, self.hidden_size)
        return (h, c)


@dataclass
class Trajectory:
    obs: np.ndarray
    action: int
    reward: float
    shaped_r: float
    done: bool
    log_prob: float
    value: float


class PPOBuffer:
    def __init__(self):
        self.clear()

    def add(self, t: Trajectory):
        self.states.append(t.obs)
        self.actions.append(t.action)
        self.rewards.append(t.shaped_r)
        self.raw_rewards.append(t.reward)
        self.dones.append(t.done)
        self.log_probs.append(t.log_prob)
        self.values.append(t.value)

    def compute_advantages(self, gamma, lam, last_value, ret_stats: RunningStats):
        rewards = np.array(self.rewards, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)
        values = np.array(self.values + [last_value], dtype=np.float32)

        adv = []
        gae = 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + gamma * lam * (1 - dones[t]) * gae
            adv.insert(0, gae)

        self.advantages = np.array(adv, dtype=np.float32)
        raw_returns = self.advantages + np.array(self.values, dtype=np.float32)

        for r in raw_returns:
            ret_stats.update(float(r))
        self.returns = ret_stats.normalise(raw_returns)

    def clear(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.raw_rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.advantages = np.array([])
        self.returns = np.array([])


class RewardShaper:
    def __init__(
        self,
        arena_size,
        scaling_factor,
        dist_coef=0.7,
        align_coef=0.4,
        corner_coef=1.2,
        spin_coef=0.15,
        stagnation_coef=0.2,
    ):
        self.arena = arena_size
        self.dist_coef = dist_coef
        self.align_coef = align_coef
        self.corner_coef = corner_coef
        self.spin_coef = spin_coef
        self.stagnation_coef = stagnation_coef
        margin = 10 + 12 * scaling_factor // 2
        self.corners = [
            (margin, margin),
            (arena_size - margin, margin),
            (margin, arena_size - margin),
            (arena_size - margin, arena_size - margin),
        ]
        self._prev_dist = None
        self._prev_corner_dist = None
        self._prev_obs = None

    def reset(self, env, obs=None):
        bx, by = env.bot_center_x, env.bot_center_y
        ox, oy = env.box_center_x, env.box_center_y
        self._prev_dist = math.hypot(bx - ox, by - oy)
        self._prev_corner_dist = self._nearest_corner_dist(ox, oy)
        self._prev_obs = None if obs is None else obs.astype(np.float32).copy()

    def _nearest_corner_dist(self, x, y):
        return min(math.hypot(x - cx, y - cy) for cx, cy in self.corners)

    def shape(self, env, env_reward, obs, next_obs, temporal: TemporalEncoder):
        shaping = 0.0
        bx, by = env.bot_center_x, env.bot_center_y
        ox, oy = env.box_center_x, env.box_center_y

        if not env.enable_push:
            cur_dist = math.hypot(bx - ox, by - oy)
            if self._prev_dist is not None:
                shaping += self.dist_coef * (self._prev_dist - cur_dist) / self.arena
            self._prev_dist = cur_dist

            angle_to_box = math.atan2(oy - by, ox - bx)
            facing_rad = math.radians(env.facing_angle)
            shaping += (
                self.align_coef * max(0.0, math.cos(angle_to_box - facing_rad)) * 0.1
            )
        else:
            cur_cd = self._nearest_corner_dist(ox, oy)
            if self._prev_corner_dist is not None:
                shaping += (
                    self.corner_coef * (self._prev_corner_dist - cur_cd) / self.arena
                )
            self._prev_corner_dist = cur_cd

        if temporal.turning_streak() >= 6:
            shaping -= self.spin_coef

        obs_change = float(
            np.mean(np.abs(next_obs.astype(np.float32) - obs.astype(np.float32)))
        )
        if obs_change < 1e-3:
            shaping -= self.stagnation_coef * 0.05

        return env_reward + shaping, shaping


class PPO:
    def __init__(self, args):
        self.policy = LSTMPolicy(hidden_size=args.hidden_size)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=args.lr, eps=1e-5)

        self.gamma = args.gamma
        self.lam = args.gae_lambda
        self.clip = args.clip_ratio
        self.dual_clip_c = args.dual_clip_c
        self.vf_coef = args.value_coef
        self.update_epochs = args.update_epochs
        self.max_grad_norm = args.max_grad_norm

        self.ent_start = args.entropy_start
        self.ent_end = args.entropy_end
        self.ent_decay_eps = args.entropy_decay_eps
        self.current_ep = 0

        self.lr = args.lr
        self.warmup_eps = args.warmup_eps

        self.buffer = PPOBuffer()
        self.temporal = TemporalEncoder()
        self.ret_stats = RunningStats()
        self.best_reward = -np.inf

    @property
    def ent_coef(self):
        frac = min(1.0, self.current_ep / max(1, self.ent_decay_eps))
        return self.ent_start + frac * (self.ent_end - self.ent_start)

    def _set_lr(self, ep):
        lr = self.lr * (ep + 1) / self.warmup_eps if ep < self.warmup_eps else self.lr
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def act(self, obs_aug, hidden):
        obs_t = torch.FloatTensor(obs_aug).view(1, 1, -1)
        with torch.no_grad():
            logits, value, hidden = self.policy(obs_t, hidden)
            logits = logits.squeeze(0)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item(), hidden

    def update(self, last_value):
        self.current_ep += 1
        self._set_lr(self.current_ep)
        self.buffer.compute_advantages(self.gamma, self.lam, last_value, self.ret_stats)

        adv = self.buffer.advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        states = torch.FloatTensor(np.stack(self.buffer.states)).unsqueeze(1)
        actions = torch.LongTensor(self.buffer.actions)
        old_lp = torch.FloatTensor(self.buffer.log_probs)
        returns = torch.FloatTensor(self.buffer.returns)
        advantages = torch.FloatTensor(adv)

        for _ in range(self.update_epochs):
            hidden = self.policy.init_hidden(batch_size=len(states))
            logits, values, _ = self.policy(states, hidden)
            logits = logits.squeeze(1)
            values = values.squeeze(1)

            dist = torch.distributions.Categorical(logits=logits)
            new_lp = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_lp - old_lp)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * advantages
            clipped = torch.min(surr1, surr2)

            dual_floor = self.dual_clip_c * advantages
            policy_loss_per = torch.where(
                advantages < 0, torch.max(clipped, dual_floor), clipped
            )
            policy_loss = -policy_loss_per.mean()

            value_loss = F.mse_loss(values, returns)
            loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

        metrics = {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "ent_coef": self.ent_coef,
            "ratio_mean": ratio.mean().item(),
        }
        self.buffer.clear()
        return metrics

    def save(self, path):
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "best_reward": self.best_reward,
                "ret_stats_n": self.ret_stats.n,
                "ret_stats_mean": self.ret_stats.mean,
                "ret_stats_M2": self.ret_stats.M2,
            },
            path,
        )

    def load(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.policy.load_state_dict(ck["policy"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.best_reward = ck.get("best_reward", -np.inf)
        self.ret_stats.n = ck.get("ret_stats_n", 0)
        self.ret_stats.mean = ck.get("ret_stats_mean", 0.0)
        self.ret_stats.M2 = ck.get("ret_stats_M2", 0.0)


def train(args):
    from importlib.util import spec_from_file_location, module_from_spec

    spec = spec_from_file_location("obelix", args.obelix_py)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    OBELIX = mod.OBELIX

    agent = PPO(args)
    shaper = (
        None
        if args.no_shaping
        else RewardShaper(
            arena_size=args.arena_size,
            scaling_factor=args.scaling_factor,
            dist_coef=args.dist_coef,
            align_coef=args.align_coef,
            corner_coef=args.corner_coef,
            spin_coef=args.spin_coef,
            stagnation_coef=args.stagnation_coef,
        )
    )

    raw_rewards = []
    best_avg = -np.inf

    for ep in range(args.episodes):
        env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            difficulty=args.difficulty,
            box_speed=args.box_speed,
        )

        obs = env.reset()
        agent.temporal.reset(obs)
        hidden = agent.policy.init_hidden()
        if shaper:
            shaper.reset(env, obs)

        obs_aug = agent.temporal.augment(obs)
        ep_raw = 0.0
        ep_shaping = 0.0
        done = False

        for _ in range(args.max_steps):
            action, log_prob, value, hidden = agent.act(obs_aug, hidden)
            next_obs, env_reward, done = env.step(ACTIONS[action], render=args.render)

            if shaper:
                total_reward, shaping = shaper.shape(
                    env, env_reward, obs, next_obs, agent.temporal
                )
            else:
                total_reward, shaping = env_reward, 0.0

            agent.buffer.add(
                Trajectory(
                    obs_aug, action, env_reward, total_reward, done, log_prob, value
                )
            )

            agent.temporal.push_action(action)
            agent.temporal.push_obs(next_obs)
            obs = next_obs
            obs_aug = agent.temporal.augment(obs)

            ep_raw += env_reward
            ep_shaping += shaping

            if done:
                break

        obs_t = torch.FloatTensor(obs_aug).view(1, 1, -1)
        with torch.no_grad():
            _, last_val, _ = agent.policy(obs_t, hidden)
        last_value = 0.0 if done else last_val.item()

        metrics = agent.update(last_value)
        raw_rewards.append(ep_raw)

        avg100 = np.mean(raw_rewards[-100:])
        if avg100 > best_avg and len(raw_rewards) >= 10:
            best_avg = avg100
            agent.best_reward = avg100
            agent.save(os.path.join(args.save_dir, "ppo_adv_best.pth"))

        if ep % args.log_every == 0:
            print(
                f"Ep {ep:5d} | Raw: {ep_raw:8.1f} | Shp: {ep_shaping:7.3f} | "
                f"Avg100: {avg100:7.2f} | pi: {metrics['policy_loss']:7.3f} | "
                f"V: {metrics['value_loss']:6.3f} | H: {metrics['entropy']:.3f} | "
                f"ent_c: {metrics['ent_coef']:.4f}"
            )

    agent.save(os.path.join(args.save_dir, "ppo_adv_final.pth"))


def evaluate(args):
    from importlib.util import spec_from_file_location, module_from_spec

    spec = spec_from_file_location("obelix", args.obelix_py)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    OBELIX = mod.OBELIX

    agent = PPO(args)
    model_path = os.path.join(args.save_dir, f"ppo_adv_{args.eval}.pth")
    agent.load(model_path)
    agent.policy.eval()

    all_rewards = []

    for ep in range(args.eval_episodes):
        env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            difficulty=args.difficulty,
            box_speed=args.box_speed,
        )

        obs = env.reset()
        agent.temporal.reset(obs)
        hidden = agent.policy.init_hidden()
        obs_aug = agent.temporal.augment(obs)
        ep_reward = 0.0

        for _ in range(args.max_steps):
            action, _, _, hidden = agent.act(obs_aug, hidden)
            next_obs, reward, done = env.step(ACTIONS[action], render=True)
            agent.temporal.push_action(action)
            agent.temporal.push_obs(next_obs)
            obs = next_obs
            obs_aug = agent.temporal.augment(obs)
            ep_reward += reward
            if done:
                break

        all_rewards.append(ep_reward)
        print(f"Ep {ep+1}: reward={ep_reward:.1f}")

    print(f"Mean: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--obelix_py", type=str, required=True)
    p.add_argument("--eval", type=str, default=None)
    p.add_argument("--eval_episodes", type=int, default=10)

    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--arena_size", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--scaling_factor", type=int, default=2)
    p.add_argument("--difficulty", type=int, default=3)
    p.add_argument("--box_speed", type=int, default=2)
    p.add_argument("--render", action="store_true")

    p.add_argument("--hidden_size", type=int, default=192)

    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae_lambda", type=float, default=0.97)
    p.add_argument("--clip_ratio", type=float, default=0.15)
    p.add_argument("--dual_clip_c", type=float, default=2.5)
    p.add_argument("--value_coef", type=float, default=0.5)
    p.add_argument("--update_epochs", type=int, default=4)
    p.add_argument("--max_grad_norm", type=float, default=0.5)

    p.add_argument("--entropy_start", type=float, default=0.18)
    p.add_argument("--entropy_end", type=float, default=0.04)
    p.add_argument("--entropy_decay_eps", type=int, default=4500)
    p.add_argument("--warmup_eps", type=int, default=200)

    p.add_argument("--no_shaping", action="store_true")
    p.add_argument("--dist_coef", type=float, default=0.7)
    p.add_argument("--align_coef", type=float, default=0.4)
    p.add_argument("--corner_coef", type=float, default=1.2)
    p.add_argument("--spin_coef", type=float, default=0.15)
    p.add_argument("--stagnation_coef", type=float, default=0.2)

    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_dir", type=str, default=".")

    args = p.parse_args()

    if args.eval:
        evaluate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
