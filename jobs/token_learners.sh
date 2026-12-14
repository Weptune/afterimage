cd /home/claude/afterimage; export PYTHONPATH=.
python3 -m scripts.fourdoor_noisy_learners --condition lamp --predictions-commit 16f1c6f1c6d4c76a20b70f04404fc599d0bb3781 --out runs/fourdoor/noisy/lamp > runs/fourdoor_noisy_lamp.log 2>&1
python3 -m scripts.fourdoor_noisy_learners --condition numeric --predictions-commit 16f1c6f1c6d4c76a20b70f04404fc599d0bb3781 --out runs/fourdoor/noisy/numeric > runs/fourdoor_noisy_numeric.log 2>&1
python3 -m scripts.fourdoor_active_learners --predictions-commit 16f1c6f1c6d4c76a20b70f04404fc599d0bb3781 --out runs/fourdoor/active/v1 > runs/fourdoor_active.log 2>&1
cd /home/claude/afterimage; export PYTHONPATH=.
while pgrep -f fourdoor_active_learners > /dev/null; do sleep 30; done
python3 -m scripts.fourdoor_noisy_learners --condition lamp --predictions-commit 16f1c6f1c6d4c76a20b70f04404fc599d0bb3781 --out runs/fourdoor/noisy/lamp > runs/fourdoor_noisy_lamp.log 2>&1
python3 -m scripts.fourdoor_noisy_learners --condition numeric --predictions-commit 16f1c6f1c6d4c76a20b70f04404fc599d0bb3781 --out runs/fourdoor/noisy/numeric > runs/fourdoor_noisy_numeric.log 2>&1
