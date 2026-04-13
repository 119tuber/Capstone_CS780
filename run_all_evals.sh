#!/usr/bin/env zsh

# =============================================================================
# run_all_evals.sh  —  zsh compatible (macOS default shell)
# Extracts every .zip in ZIPS_DIR, finds submission_template*.py inside
# each, then runs evaluate.py for every difficulty level.
#
# NOTE: No --weights flag — agent template loads weights internally.
#
# Usage:
#   chmod +x run_all_evals.sh
#   ./run_all_evals.sh
#
# Override defaults via env vars:
#   ZIPS_DIR=./my_zips DIFFICULTY_LEVELS="0 1 2 3" RUNS=20 ./run_all_evals.sh
# =============================================================================

ZIPS_DIR="${ZIPS_DIR:-../submission}"
EXTRACT_DIR="${EXTRACT_DIR:-./extracted}"
LEADERBOARD_CSV="${LEADERBOARD_CSV:-./leaderboard.csv}"
RUNS="${RUNS:-20}"
SCALING_FACTOR="${SCALING_FACTOR:-2}"
EVALUATE_SCRIPT="${EVALUATE_SCRIPT:-evaluate.py}"
DIFFICULTY_LEVELS="${DIFFICULTY_LEVELS:-0 1 2 3}"

log_info()    { print -P "%F{cyan}[INFO]%f  $*"; }
log_ok()      { print -P "%F{green}[OK]%f    $*"; }
log_warn()    { print -P "%F{yellow}[WARN]%f  $*"; }
log_error()   { print -P "%F{red}[ERROR]%f $*"; }
log_skip()    { print -P "%F{magenta}[SKIP]%f  $*"; }
log_section() { print -P "\n%B========== $* ==========%b"; }

# =============================================================================
# Pre-flight checks
# =============================================================================
log_section "Pre-flight checks"

if [[ ! -f "$EVALUATE_SCRIPT" ]]; then
    log_error "evaluate.py not found at: $EVALUATE_SCRIPT"
    exit 1
fi

if [[ ! -d "$ZIPS_DIR" ]]; then
    log_error "Zips directory not found: $ZIPS_DIR"
    exit 1
fi

setopt nullglob
ZIP_FILES=("$ZIPS_DIR"/*.zip)
setopt nonullglob

if [[ ${#ZIP_FILES[@]} -eq 0 ]]; then
    log_error "No .zip files found in: $ZIPS_DIR"
    exit 1
fi

mkdir -p "$EXTRACT_DIR"

log_ok "Found ${#ZIP_FILES[@]} zip(s) in $ZIPS_DIR"
log_ok "Difficulty levels : $DIFFICULTY_LEVELS"
log_ok "Episodes per run  : $RUNS"
log_ok "Scaling factor    : $SCALING_FACTOR"
log_ok "Leaderboard CSV   : $LEADERBOARD_CSV"

# =============================================================================
# Counters
# =============================================================================
TOTAL=0; PASSED=0; FAILED=0; SKIPPED=0
FAILED_LIST=()
SKIPPED_LIST=()
START_TIME=$(date +%s)

# =============================================================================
# Main loop — one iteration per zip
# =============================================================================
log_section "Processing zips"

for ZIP_PATH in "${ZIP_FILES[@]}"; do

    ZIP_NAME=$(basename "$ZIP_PATH" .zip)
    UNZIP_DIR="$EXTRACT_DIR/$ZIP_NAME"

    log_section "Zip: $ZIP_NAME"

    # ── 1. Extract ────────────────────────────────────────────────────────────
    mkdir -p "$UNZIP_DIR"
    if ! unzip -q -o "$ZIP_PATH" -d "$UNZIP_DIR" 2>/dev/null; then
        log_error "Failed to extract $ZIP_PATH"
        SKIPPED=$((SKIPPED + 1))
        SKIPPED_LIST+=("$ZIP_NAME  [reason: unzip failed]")
        continue
    fi
    log_ok "Extracted → $UNZIP_DIR"

    # ── 2. Find agent .py — skip __MACOSX and ._ ghost files ─────────────────
    AGENT_FILE=$(find "$UNZIP_DIR" \
        -not -path "*/__MACOSX/*" \
        -not -name "._*" \
        -name "submission_template*.py" 2>/dev/null | head -1)

    # fallback: any .py that is not a ghost file
    [[ -z "$AGENT_FILE" ]] && \
        AGENT_FILE=$(find "$UNZIP_DIR" \
            -not -path "*/__MACOSX/*" \
            -not -name "._*" \
            -name "*.py" 2>/dev/null | head -1)

    if [[ -z "$AGENT_FILE" ]]; then
        log_skip "No real .py file found in $ZIP_NAME — skipping"
        SKIPPED=$((SKIPPED + 1))
        SKIPPED_LIST+=("$ZIP_NAME  [reason: no .py file]")
        continue
    fi
    log_ok "Agent file  : $AGENT_FILE"

    # ── 3. Derive agent name ──────────────────────────────────────────────────
    BASENAME=$(basename "$AGENT_FILE" .py)
    AGENT_NAME=$(echo "$BASENAME" \
        | sed 's/submission_template[_-]*//' \
        | sed 's/^[_-]*//' \
        | sed 's/[_-]*$//')
    [[ -z "$AGENT_NAME" ]] && AGENT_NAME="$ZIP_NAME"
    log_ok "Agent name  : $AGENT_NAME"

    # ── 4. Run evaluate.py for every difficulty ───────────────────────────────
    for DIFF in ${=DIFFICULTY_LEVELS}; do

        TOTAL=$((TOTAL + 1))
        log_info "  Running diff=$DIFF | agent=$AGENT_NAME | runs=$RUNS"

        # Mirrors the working command exactly:
        # python evaluate.py --agent_file X --agent_name Y --runs N
        #   --difficulty D --scaling_factor S --leaderboard_csv CSV
        CMD=(python "$EVALUATE_SCRIPT"
             --agent_file      "./extracted/submission_3_22_1/submission_template1.py"
             --agent_name      "${AGENT_NAME}_diff${DIFF}"
             --runs            12 
             --difficulty      3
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

done

# =============================================================================
# Summary
# =============================================================================
END_TIME=$(date +%s)
ELAPSED=$(( END_TIME - START_TIME ))

log_section "Summary"
print "  Zips found     : ${#ZIP_FILES[@]}"
print "  Zips skipped   : $SKIPPED"
print "  Total runs     : $TOTAL"
print "  Passed         : $PASSED"
print "  Failed         : $FAILED"
print "  Time elapsed   : $(( ELAPSED/60 ))m $(( ELAPSED%60 ))s"
print "  Leaderboard    : $LEADERBOARD_CSV"

if [[ $SKIPPED -gt 0 ]]; then
    print ""
    log_skip "Skipped zips:"
    for ITEM in "${SKIPPED_LIST[@]}"; do
        print "    ⊘ $ITEM"
    done
fi

if [[ $FAILED -gt 0 ]]; then
    print ""
    log_warn "Failed runs:"
    for ITEM in "${FAILED_LIST[@]}"; do
        print "    ✗ $ITEM"
    done
fi

print ""
log_ok "Done. Results saved to $LEADERBOARD_CSV"