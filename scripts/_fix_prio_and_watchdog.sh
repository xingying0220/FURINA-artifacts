#!/bin/bash
# 一次性执行：1) SFT gen 降到最低优先级（CPU/IO），把 CPU 让给 a4only eval
#             2) 部署看门狗：任一链 FATAL 自动重启（每条链最多 2 次），DONE_FILTERED_ALL 后退出
BASE=/root/autodl-tmp

echo "== before =="
nproc
ps -o pid,ni,pri,%cpu,cmd -p $(pgrep -f 'prepare_sft_data_t3.py' | head -1)

# 1. renice SFT gen 全部线程到 +19，IO 降 idle
SPID=$(pgrep -f 'prepare_sft_data_t3.py' | head -1)
for t in /proc/$SPID/task/*; do renice -n 19 -p ${t##*/} >/dev/null 2>&1; done
ionice -c 3 -p $SPID 2>/dev/null
echo "== after renice =="
ps -o pid,ni,pri,%cpu,cmd -p $SPID

# 2. 部署看门狗
cat > $BASE/scripts/_watchdog_chains.sh <<'EOS'
#!/bin/bash
BASE=/root/autodl-tmp
COUNTER=$BASE/logs/.watchdog_retries
WLOG=$BASE/logs/watchdog.log
touch $COUNTER
START=$(date +%s)
while true; do
  sleep 120
  now=$(date +%s); [ $((now-START)) -gt 172800 ] && { echo "$(date) watchdog 48h timeout, exit" >> $WLOG; exit 0; }
  grep -q DONE_FILTERED_ALL $BASE/logs/chain_filtered.log 2>/dev/null && { echo "$(date) DONE_FILTERED_ALL seen, watchdog exit" >> $WLOG; exit 0; }
  # a4only 链 FATAL 且进程已死 -> 重启（脚本开头会清空旧日志，FATAL 标记随之消失）
  if grep -q FATAL_CV_A4ONLY $BASE/chain_cv_a4only.log 2>/dev/null && ! pgrep -f '_chain_cv_a4only.sh' >/dev/null; then
    n=$(grep -c a4only $COUNTER)
    if [ $n -lt 2 ]; then
      echo a4only >> $COUNTER
      echo "$(date '+%m-%d %H:%M:%S') restart a4only (retry $n)" >> $WLOG
      nohup bash $BASE/scripts/_chain_cv_a4only.sh >/dev/null 2>&1 &
    else
      echo "$(date '+%m-%d %H:%M:%S') a4only retry exhausted, give up" >> $WLOG
    fi
  fi
  # filtered 链 FATAL 且进程已死 -> 重启（幂等：已完成步骤自动跳过）
  if grep -q '^FATAL_' $BASE/logs/chain_filtered.log 2>/dev/null && ! pgrep -f '_chain_filtered.sh' >/dev/null; then
    n=$(grep -c filtered $COUNTER)
    if [ $n -lt 2 ]; then
      echo filtered >> $COUNTER
      echo "$(date '+%m-%d %H:%M:%S') restart filtered (retry $n)" >> $WLOG
      sed -i '/^FATAL_/d' $BASE/logs/chain_filtered.log
      nohup bash $BASE/scripts/_chain_filtered.sh >/dev/null 2>&1 &
    else
      echo "$(date '+%m-%d %H:%M:%S') filtered retry exhausted, give up" >> $WLOG
    fi
  fi
done
EOS
chmod +x $BASE/scripts/_watchdog_chains.sh

# 防重复启动
if ! pgrep -f '_watchdog_chains.sh' >/dev/null; then
  nohup bash $BASE/scripts/_watchdog_chains.sh >/dev/null 2>&1 &
  echo "watchdog started: $(pgrep -f '_watchdog_chains.sh')"
else
  echo "watchdog already running: $(pgrep -f '_watchdog_chains.sh')"
fi
