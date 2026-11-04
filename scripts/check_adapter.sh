#!/bin/bash
echo '=== train_qlora.py lines 138-end ==='
sed -n '138,200p' /root/autodl-tmp/scripts/train_qlora.py
echo ''
echo '=== A1_seed42 adapter structure ==='
find /root/autodl-tmp/adapters/A1_seed42 -maxdepth 2 -type f | head -40
echo ''
echo '=== A1_seed42/final contents ==='
ls -la /root/autodl-tmp/adapters/A1_seed42/final/ 2>/dev/null
echo ''
echo '=== adapter_config.json (A1 final) ==='
cat /root/autodl-tmp/adapters/A1_seed42/final/adapter_config.json 2>/dev/null
echo ''
echo '=== A2_seed42 structure ==='
ls /root/autodl-tmp/adapters/A2_seed42/
ls -la /root/autodl-tmp/adapters/A2_seed42/final/ 2>/dev/null
