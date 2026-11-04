#!/bin/bash
echo '=== check LoRA import paths in vllm 0.30.0 ==='
/root/autodl-tmp/envs/soup/bin/python -c "
import vllm
print('vllm', vllm.__version__)
# try various import paths
for path in ['vllm.lora.request', 'vllm.model_executor.layers.lora', 'vllm.lora']:
    try:
        mod = __import__(path, fromlist=['LoRARequest'])
        if hasattr(mod, 'LoRARequest'):
            print(f'OK: from {path} import LoRARequest')
    except Exception as e:
        print(f'FAIL {path}: {e}')
" 2>&1 | head -20
echo ''
echo '=== check LLM enable_lora param ==='
/root/autodl-tmp/envs/soup/bin/python -c "
import inspect
from vllm import LLM
sig = inspect.signature(LLM.__init__)
params = list(sig.parameters.keys())
lora_params = [p for p in params if 'lora' in p.lower()]
print('lora-related LLM params:', lora_params)
" 2>&1 | head -10
