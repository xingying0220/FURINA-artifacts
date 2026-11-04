#!/bin/bash
echo "===DISK==="
df -h /root/autodl-tmp | tail -2
echo "===MS==="
/root/autodl-tmp/envs/soup/bin/python -c "import modelscope; print('modelscope', modelscope.__version__)" 2>&1 | tail -1
echo "===HFCACHE==="
ls /root/autodl-tmp/modelscope_cache/hub 2>/dev/null
ls /root/.cache/huggingface 2>/dev/null
echo "===NET==="
timeout 10 curl -sI https://www.modelscope.cn 2>&1 | head -1
timeout 10 curl -sI https://huggingface.co 2>&1 | head -1
echo "===TRAINMODEL==="
sed -n '1,20p' /root/autodl-tmp/scripts/train_qlora.py
