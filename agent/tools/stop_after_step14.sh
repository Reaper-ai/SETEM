#!/bin/bash
# Wait until Step 14 finishes in the uniform-five-seeds chain, then stop
# the driver before Step 16 begins (user needs to power off the device).
LOG=/home/gaurav/Programming/TEM/results/uniform_five_seeds.log
DRIVER=140633
while ! grep -q '^\[END\] step14_tem_variations ' "$LOG"; do
    if ! kill -0 "$DRIVER" 2>/dev/null; then
        echo "$(date +%T) driver already exited" >> "$LOG"
        exit 0
    fi
    sleep 10
done
echo "$(date +%T) STEP14 COMPLETE — stopping chain as requested" >> "$LOG"
pkill -TERM -P "$DRIVER" 2>/dev/null
kill -TERM "$DRIVER" 2>/dev/null
sleep 2
pkill -TERM -f "uniform_five_seeds.py" 2>/dev/null
echo "$(date +%T) STOPPED AFTER STEP 14" >> "$LOG"
