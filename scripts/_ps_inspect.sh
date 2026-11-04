#!/bin/bash
echo "===PYPROC==="
ps aux | grep python | grep -v grep | awk '{print $2, $11, $12, $13, $14, $15}'
echo "===NOUP==="
ps aux | grep nohup | grep -v grep | awk '{print $2, $11, $12, $13, $14}'
echo "===LOGS_MTIME==="
ls -lt /root/autodl-tmp/*.log 2>/dev/null | head -12
