#!/bin/bash
# 首题落盘验证器：等批量模式产出第一个结果文件，把关键字段记入日志后退出
LOG=/root/autodl-tmp/no_answer_batch.log
while true; do
  HHMM=$(date +%H%M)
  # 只在 23:00-08:30（API 实际运行窗口）检查；峰时长睡
  if [ "$HHMM" -ge 2300 ] || [ "$HHMM" -lt 830 ]; then
    n=$(ls /root/autodl-tmp/no_answer_results/ 2>/dev/null | wc -l)
    if [ "$n" -ge 1 ]; then
      echo "[verify] first result appeared at $(date), total=$n" >> $LOG
      f=$(ls /root/autodl-tmp/no_answer_results/ | head -1)
      echo "[verify] file: $f" >> $LOG
      /root/autodl-tmp/envs/soup/bin/python - "$f" >> $LOG 2>&1 <<PYEOF
import json, sys
d = json.load(open("/root/autodl-tmp/no_answer_results/" + sys.argv[1]))
print("[verify] keys:", sorted(d.keys()))
print("[verify] qid:", d.get("qid") or d.get("QuestionId"))
print("[verify] gate:", json.dumps(d.get("gate"), ensure_ascii=False)[:300])
print("[verify] draft_head:", str(d.get("draft", ""))[:200].replace("\n", " "))
PYEOF
      exit 0
    fi
    sleep 120
  else
    sleep 1800
  fi
done
