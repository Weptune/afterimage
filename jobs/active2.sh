cd /home/claude/afterimage; export PYTHONPATH=.
python3 -m scripts.fourdoor_active_learners --offers balanced --predictions-commit f657fed6d3022e2c839870a049fdd875c1b53805 --out runs/fourdoor/active/v2 > runs/fourdoor_active_v2.log 2>&1
python3 -m scripts.fourdoor_active_learners --offers balanced --folds 2 --seeds 1 --updates 20000 --predictions-commit f657fed6d3022e2c839870a049fdd875c1b53805 --out runs/fourdoor/active/v2-long-f2-i1 > runs/fourdoor_active_v2_long.log 2>&1
