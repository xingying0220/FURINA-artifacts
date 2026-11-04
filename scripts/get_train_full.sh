#!/bin/bash
echo '=== full train_qlora.py ==='
cat /root/autodl-tmp/scripts/train_qlora.py
echo ''
echo '=== vLLM version ==='
/root/autodl-tmp/envs/soup/bin/python -c "import vllm; print(vllm.__version__)" 2>&1 | head -5
echo '=== LoRARequest importable? ==='
/root/autodl-tmp/envs/soup/bin/python -c "from vllm import LLM, SamplingParams, LoRARequest; print('LoRARequest OK')" 2>&1 | head -10
echo '=== adapter_config full (A1 final) ==='
cat /root/autodl-tmp/adapters/A1_seed42/final/adapter_config.json
