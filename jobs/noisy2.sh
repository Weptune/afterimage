cd /home/claude/afterimage; export PYTHONPATH=.
python3 -m scripts.fourdoor_noisy_learners --tokens parity --condition lamp --predictions-commit 50d4ad6aafba164e2c53534ad3ef573cd9c8eb86 --out runs/fourdoor/noisy/parity-lamp > runs/fourdoor_noisy_plamp.log 2>&1
python3 -m scripts.fourdoor_noisy_learners --tokens parity --condition numeric --predictions-commit 50d4ad6aafba164e2c53534ad3ef573cd9c8eb86 --out runs/fourdoor/noisy/parity-numeric > runs/fourdoor_noisy_pnum.log 2>&1
