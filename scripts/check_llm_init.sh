#!/bin/bash
/root/autodl-tmp/envs/soup/bin/python -c "
import inspect
from vllm import LLM
src = inspect.getsource(LLM.__init__)
# print first 60 lines
for i, line in enumerate(src.split(chr(10))[:80]):
    print(line)
" 2>&1 | head -90
