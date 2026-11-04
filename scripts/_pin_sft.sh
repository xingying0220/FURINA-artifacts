#!/bin/bash
SPID=$(pgrep -f 'prepare_sft_data_t3' | head -1)
taskset -acp 0-3 $SPID
echo "---"
ps -o pid,psr,ni,%cpu,cmd -p $SPID
