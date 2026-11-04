#!/bin/bash
# 探测 ModelScope 上候选更小底座是否存在（仅查 API，不下载）
for M in Qwen/Qwen3-14B Qwen/Qwen3-8B Qwen/Qwen3-14B-AWQ Qwen/Qwen3-4B \
         Qwen/Qwen2.5-14B-Instruct Qwen/Qwen3.8-14B Qwen/Qwen3.6-14B; do
  U="https://www.modelscope.cn/api/v1/models/$M"
  C=$(timeout 12 curl -s -o /dev/null -w "%{http_code}" "$U")
  echo "$C  $M"
done
