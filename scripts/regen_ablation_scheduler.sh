#!/bin/bash
# Phase 3 ablation regen serial scheduler (V1 -> V2 -> V3)
# - Waits for Phase 2 regen (regen_trajectories_with_retrieval) to finish (14754 ok)
# - Runs variants serially, only during off-peak hours
# - Peak hours (weekday 09:00-12:00, 14:00-18:00): kills running variant regen
# - 2026 National Day holiday (Oct 1-8): runs all day
# Resume-safe: regen_trajectories_ablation.py skips already-done qids itself.
LOG=/root/autodl-tmp/logs/regen_ablation_scheduler.log
BASE=/root/autodl-tmp
SCRIPTS=$BASE/scripts
PYTHON=$BASE/envs/soup/bin/python
TARGET=14754
PHASE2_OUT=$BASE/teacher_trajectories_t3_retrieval.jsonl
VARIANTS="v1 v2 v3"

traj_out() { echo "$BASE/teacher_trajectories_t3_retrieval_$1.jsonl"; }

count_ok() {
    local f=$1
    [ -f "$f" ] || { echo 0; return; }
    grep -c '"status": "ok"' "$f" 2>/dev/null || echo 0
}

phase2_done() {
    [ "$(count_ok "$PHASE2_OUT")" -ge "$TARGET" ]
}

variant_done() {
    [ "$(count_ok "$(traj_out "$1")")" -ge "$TARGET" ]
}

ablation_running() { ps aux | grep "[r]egen_trajectories_ablation" > /dev/null; }

in_offpeak() {
    local hm=$(date +%H%M)
    local dow=$(date +%u)
    local d=$(date +%Y%m%d)
    # 2026 National Day holiday: all day off-peak
    if [ "$d" -ge 20261001 ] && [ "$d" -le 20261008 ]; then return 0; fi
    # Weekend: all day off-peak
    [ "$dow" -ge 6 ] && return 0
    # Weekday off-peak: 00:00-08:59, 12:00-13:59, 18:00-23:59
    [ "$hm" -lt 900 ] && return 0
    [ "$hm" -ge 1200 ] && [ "$hm" -lt 1400 ] && return 0
    [ "$hm" -ge 1800 ] && return 0
    return 1
}

echo "$(date) ablation scheduler started" >> "$LOG"

# Phase 1: wait for Phase 2 regen to complete
while ! phase2_done; do
    echo "$(date) waiting for phase2 ($(count_ok "$PHASE2_OUT")/$TARGET)" >> "$LOG"
    sleep 300
done
echo "$(date) phase2 complete, starting ablation variants" >> "$LOG"

# Phase 2: run variants serially
while true; do
    current=""
    for v in $VARIANTS; do
        if ! variant_done "$v"; then
            current=$v
            break
        fi
    done
    if [ -z "$current" ]; then
        echo "$(date) all variants complete ($VARIANTS), scheduler exiting" >> "$LOG"
        exit 0
    fi

    out=$(traj_out "$current")
    n=$(count_ok "$out")
    if in_offpeak; then
        if ! ablation_running; then
            cd "$SCRIPTS"
            nohup $PYTHON regen_trajectories_ablation.py --variant "$current" --limit 0 \
                > "$BASE/logs/regen_ablation_$current.log" 2>&1 &
            echo "$(date) started variant=$current ($n/$TARGET)" >> "$LOG"
        fi
    else
        if ablation_running; then
            pkill -f "regen_trajectories_ablation"
            echo "$(date) killed variant=$current for peak hours ($n/$TARGET)" >> "$LOG"
            sleep 5
        fi
    fi
    sleep 60
done
