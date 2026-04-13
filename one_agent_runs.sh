#!/usr/bin/env zsh

# =============================================================================
# run_single_eval.sh  —  zsh compatible
# Runs evaluate.py for ONE specific submission .py file across all difficulty
# levels.
#
# Usage:
#   chmod +x run_single_eval.sh
#   ./run_single_eval.sh /path/to/submission_template_xyz.py
#
# Override defaults via env vars:
#   RUNS=20 DIFFICULTY_LEVELS="0 1 2 3" ./run_single_eval.sh ./agent.py
# =============================================================================

AGENT_FILE="$1"

LEADERBOARD_CSV="${LEADERBOARD_CSV:-./leaderboard.csv}"
RUNS="${RUNS:-20}"
SCALING_FACTOR="${SCALING_FACTOR:-2}"
EVALUATE_SCRIPT="${EVALUATE_SCRIPT:-evaluate.py}"
DIFFICULTY_LEVELS="${DIFFICULTY_LEVELS:-0 1 2 3}"

log_info()    { print -P "%F{cyan}[INFO]%f  $*"; }
log_ok()      { print -P "%F{green}[OK]%f    $*"; }
log_warn()    { print -P "%F{yellow}[WARN]%f  $*"; }
log_error()   { print -P "%F{red}[ERROR]%f $*"; }
log_section() { print -P "\n%B========== $* ==========%b"; }

# =============================================================================
# Pre-flight checks
# =============================================================================
log_section "Pre-flight checks"

if [[ -z "$AGENT_FILE" ]]; then
    log_error "No agent file provided"
    print "Usage: ./run_single_eval.sh /path/to/submission.py"
    exit 1
fi

if [[ ! -f "$AGENT_FILE" ]]; then
    log_error "Agent file not found: $AGENT_FILE"
    exit 1
fi

if [[ ! -f "$EVALUATE_SCRIPT" ]]; then
    log_error "evaluate.py not found at: $EVALUATE_SCRIPT"
    exit 1
fi

BASENAME=$(basename "$AGENT_FILE" .py)
AGENT_NAME=$(echo "$BASENAME" \
    | sed 's/submission_template[_-]*//' \
    | sed 's/^[_-]*//' \
    | sed 's/[_-]*$//')
[[ -z "$AGENT_NAME" ]] && AGENT_NAME="$BASENAME"

log_ok "Agent file       : $AGENT_FILE"
log_ok "Agent name       : $AGENT_NAME"
log_ok "Difficulty levels: $DIFFICULTY_LEVELS"
log_ok "Episodes per run : $RUNS"
log_ok "Scaling factor   : $SCALING_FACTOR"
log_ok "Leaderboard CSV  : $LEADERBOARD_CSV"

# =============================================================================
# Counters
# =============================================================================
TOTAL=0
PASSED=0
FAILED=0
FAILED_LIST=()
START_TIME=$(date +%s)

# =============================================================================
# Main loop
# =============================================================================
log_section "Running evaluations"

for DIFF in ${=DIFFICULTY_LEVELS}; do
    TOTAL=$((TOTAL + 1))
    log_info "Running diff=$DIFF | agent=$AGENT_NAME | runs=$RUNS"

    CMD=(python "$EVALUATE_SCRIPT"
         --agent_file      "$AGENT_FILE"
         --agent_name      "${AGENT_NAME}_diff${DIFF}"
         --runs            "$RUNS"
         --difficulty      "$DIFF"
         --scaling_factor  "$SCALING_FACTOR"
         --leaderboard_csv "$LEADERBOARD_CSV")

    print -P "  %F{yellow}CMD:%f ${CMD[*]}"

    "${CMD[@]}" 2>&1
    EXIT_CODE=$?

    if [[ $EXIT_CODE -eq 0 ]]; then
        PASSED=$((PASSED + 1))
        log_ok "  ✓ diff=$DIFF passed"
    else
        FAILED=$((FAILED + 1))
        FAILED_LIST+=("${AGENT_NAME} | diff=${DIFF} | exit=${EXIT_CODE}")
        log_warn "  ✗ diff=$DIFF failed (exit $EXIT_CODE) — continuing"
    fi

    sleep 1
done

# =============================================================================
# Summary
# =============================================================================
END_TIME=$(date +%s)
ELAPSED=$(( END_TIME - START_TIME ))

log_section "Summary"
print "  Agent file     : $AGENT_FILE"
print "  Total runs     : $TOTAL"
print "  Passed         : $PASSED"
print "  Failed         : $FAILED"
print "  Time elapsed   : $(( ELAPSED/60 ))m $(( ELAPSED%60 ))s"
print "  Leaderboard    : $LEADERBOARD_CSV"

if [[ $FAILED -gt 0 ]]; then
    print ""
    log_warn "Failed runs:"
    for ITEM in "${FAILED_LIST[@]}"; do
        print "    ✗ $ITEM"
    done
fi

print ""
log_ok "Done. Results saved to $LEADERBOARD_CSV"