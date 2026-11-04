#!/bin/bash
cd /root/autodl-tmp
echo '=== build_teacher_payloads.py ==='
cat scripts/build_teacher_payloads.py
echo ''
echo '=== data-like files on server ==='
ls -la /root/autodl-tmp/ | head -30
