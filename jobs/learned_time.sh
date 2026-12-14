cd /home/claude/afterimage; export PYTHONPATH=.
while pgrep -f latch_curriculum > /dev/null; do sleep 30; done
python3 -m scripts.fourdoor_learned_time train --time supplied --fold 0 --init-seed 1 --predictions-commit 4b5faffc342c5c37dd3a0687657f789e51b257e7 --out runs/fourdoor/time/f0-supplied-i1 > runs/fourdoor/time_f0_supplied.log 2>&1
python3 -m scripts.fourdoor_learned_time train --time learned --fold 0 --init-seed 1 --predictions-commit 4b5faffc342c5c37dd3a0687657f789e51b257e7 --out runs/fourdoor/time/f0-learned-i1 > runs/fourdoor/time_f0_learned.log 2>&1
