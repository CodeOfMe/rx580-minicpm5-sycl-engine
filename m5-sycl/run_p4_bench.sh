#!/usr/bin/env bash
# run_p4_bench.sh - same-day Tesla-P4 benchmark + correctness re-verification for the
# dual-GPU report (CONTRIBUTING: compare against a same-day run of the build under test).
# Runs the P4 runner (m5_p4, unchanged this session) on the smoke anchor + the two
# oracle-anchored prompts, prints timings and diffs GEN_IDS against the fp32 oracle.
set -uo pipefail
GOLDEN=/home/hadoop/RX580/golden
MODEL=${M5_MODEL:-/home/hadoop/RX580/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf}
P4="$GOLDEN/m5_p4"
P1="0,608,4894,304,6918,357,280,4321,2837,374,836,2890,33,5311,33,316,3499,35,7338,1338,7570"
P2="0,28898,5217,4759"

check() {  # check <name> <out> <golden>
    local name="$1" out="$2" golden="$3"
    grep GEN_IDS "$out" > "$out.gen" || true
    local n; n=$(wc -l < "$out.gen")
    if diff -q "$out.gen" "$golden" > /dev/null 2>&1; then
        echo "$name: PASS ($n/$n identical to oracle)"
    else
        echo "$name: FAIL ($n lines; first differences:)"
        diff "$out.gen" "$golden" | head -8
    fi
}

echo "== P4 smoke (anchor [33,354]) =="
"$P4" -m "$MODEL" --tokens "0,19301" -n 48 --time \
    > "$GOLDEN/p4_smoke_today.txt" 2> "$GOLDEN/p4_smoke_today.err"
echo "exit: $?"; grep TIMING "$GOLDEN/p4_smoke_today.err"
head -3 "$GOLDEN/p4_smoke_today.txt" | tail -2

echo "== P4 P1 =="
"$P4" -m "$MODEL" --tokens "$P1" -n 48 --time \
    > "$GOLDEN/p4_p1_today.txt" 2> "$GOLDEN/p4_p1_today.err"
echo "exit: $?"; grep TIMING "$GOLDEN/p4_p1_today.err"
check P1 "$GOLDEN/p4_p1_today.txt" "$GOLDEN/p1_m5.txt"

echo "== P4 P2 =="
"$P4" -m "$MODEL" --tokens "$P2" -n 48 --time \
    > "$GOLDEN/p4_p2_today.txt" 2> "$GOLDEN/p4_p2_today.err"
echo "exit: $?"; grep TIMING "$GOLDEN/p4_p2_today.err"
check P2 "$GOLDEN/p4_p2_today.txt" "$GOLDEN/p2_m5.txt"