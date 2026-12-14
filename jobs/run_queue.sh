#!/bin/bash
# Single-slot queue runner.
cd /home/claude/afterimage; export PYTHONPATH=.
while read -r cmd; do out=$(echo "$cmd" | sed -E "s/.*--out ([^ ]+).*/\1/"); [ -f $out/summary.json ] && continue; mkdir -p $out; echo "$(date +%T) start $out" >> runs/queue/progress.log; $cmd > $out.log 2>&1; echo "$(date +%T) done $out rc=$?" >> runs/queue/progress.log; done < "$1"
