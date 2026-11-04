#!/bin/bash
# 等 xenc 链写出 XENC_DONE 后，自动生成 tab:xenc（不改动正在运行的 _chain_xenc.sh）
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
LOG=$BASE/paper_data/tables_gen.log
mkdir -p $BASE/paper_data
for i in $(seq 1 2880); do
  grep -q XENC_DONE "$BASE/xenc_baseline.log" 2>/dev/null && break
  sleep 300
done
$PY "$BASE/scripts/make_pending_tables.py" --base "$BASE" >> $LOG 2>&1
echo "[tblwait] done $(date)" >> $LOG
