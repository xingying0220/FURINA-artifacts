#!/bin/bash
# 下载第二底座 Qwen3-14B（训练用 bf16 + 评测用 AWQ）
export MODELSCOPE_CACHE=/root/autodl-tmp/modelscope_cache
PY=/root/autodl-tmp/envs/soup/bin/python
$PY -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen3-14B', local_dir='/root/autodl-tmp/models/Qwen3-14B')" && echo DL_14B_OK
$PY -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen3-14B-AWQ', local_dir='/root/autodl-tmp/models/Qwen3-14B-AWQ')" && echo DL_14B_AWQ_OK
du -sh /root/autodl-tmp/models/Qwen3-14B /root/autodl-tmp/models/Qwen3-14B-AWQ
echo DONE_DL_14B
