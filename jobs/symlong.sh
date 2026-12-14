cd /home/claude/afterimage; export PYTHONPATH=.
python3 -m scripts.fourdoor_symbolic --task parity --models mlp gru --folds 0 --seeds 1 2 --updates 30000 --predictions-commit 8bf1043845a91e60a319547cd0badfe760f1c01e --out runs/fourdoor/symbolic/parity-long > runs/fourdoor_symbolic_long.log 2>&1
