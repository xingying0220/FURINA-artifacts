#!/bin/bash
# Off-peak scheduler for regen v2
# Peak: weekday 09:00-12:00, 14:00-18:00
# Off-peak: weekday 00:00-08:59, 12:00-13:59, 18:00-23:59 + weekend all day
LOG=/root/autodl-tmp/logs/regen_scheduler.log
DONE_FILE=/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl
TARGET=14754
PYTHON=/root/autodl-tmp/envs/soup/bin/python

is_running() { ps aux | grep "[r]egen_trajectories_with_retrieval" > /dev/null; }

in_offpeak() {
    local hm=$(date +%H%M)
    local dow=$(date +%u)  # 1=Mon ... 7=Sun
    # Weekend = all off-peak
    [ "$dow" -ge 6 ] && return 0
    # Weekday: peak 09:00-12:00 and 14:00-18:00
    # Off-peak: 00:00-08:59, 12:00-13:59, 18:00-23:59
    [ "$hm" -lt 900 ] && return 0
    [ "$hm" -ge 1200 ] && [ "$hm" -lt 1400 ] && return 0
    [ "$hm" -ge 1800 ] && return 0
    return 1
}

echo "$(date) scheduler v2 started" >> "$LOG"

while true; do
    # stop permanently if regen output reached target
    if [ -f "$DONE_FILE" ]; then
        n=$(grep -c '"status": "ok"' "$DONE_FILE" 2>/dev/null || echo 0)
        if [ "$n" -ge "$TARGET" ]; then
            echo "$(date) regen complete ($n >= $TARGET), scheduler exiting" >> "$LOG"
            exit 0
        fi
    fi

    if in_offpeak; then
        if ! is_running; then
            cd /root/autodl-tmp/scripts
            nohup $PYTHON regen_trajectories_with_retrieval.py --limit 0 > /root/autodl-tmp/logs/regen_retrieval_full.log 2>&1 &
            echo "$(date) regen started (off-peak)" >> "$LOG"
        fi
    else
        # peak: kill regen if running
        if is_running; then
            pkill -f "regen_trajectories_with_retrieval"
            echo "$(date) regen killed (peak hours)" >> "$LOG"
            sleep 5
        fi
    fi
    sleep 60
done
