cd /home/claude/afterimage; export PYTHONPATH=.
while pgrep -f "fourdoor_active_learners --predictions" > /dev/null; do sleep 30; done
python3 -m scripts.fourdoor_active_learners --folds 2 --seeds 1 --updates 20000 --predictions-commit 74324457a57fbc4c7d7a94f0e98b3c36349b55b8 --out runs/fourdoor/active/long-f2-i1 > runs/fourdoor_active_long.log 2>&1
