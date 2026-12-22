# Afterimage study index

This is a snapshot of the simulator and world-model reports in this checkout. Earlier studies retain their original decisions, time estimates and labels. Use them to reconstruct the evidence at that point. For the earlier manuscript and inspection work see [the historical evidence map](AFTERIMAGE_EVIDENCE_MAP.md).

## Which report answers my question?

- For the current 256-action path, open batched-futures, then scene-cache and external-budget. Read adaptive-budget to understand the separate two-model policy.
- For the 83.7% result, start with cross-engine/miss. Read generator, diversity and selection before attributing gains to learning. The placement sets changed.
- For hidden physics and actuator transfer, compare gen2-live, v2-imports, motor-study and decision-study. Look at abstentions.
- For historical scaling, distinguish wm-scaling, mesh-scaling and gen2-factorial. They model different inputs and optimize different objectives.
- For visibility and evidence of memory, trace the wm gates, mechanism experiments and direct-readout controls in the vision section.

## Generalization and accelerated planning

- [general/adaptive-budget.md](evidence/afterimage-general/adaptive-budget.md) Adaptive simulation budgeting
- [general/batched-futures.md](evidence/afterimage-general/batched-futures.md) Screening 256 candidate futures on an RTX 3050 laptop
- [general/development.md](evidence/afterimage-general/development.md) Afterimage development baselines
- [general/external-budget.md](evidence/afterimage-general/external-budget.md) Adaptive simulation budgets on unfamiliar imports
- [general/goal-selection.md](evidence/afterimage-general/goal-selection.md) Does each objective need a different model?
- [general](evidence/afterimage-general/README.md) Afterimage generalization benchmark
- [general/scene-cache.md](evidence/afterimage-general/scene-cache.md) Persistent scene caching on imported meshes

## Shared planner and transfer

- [cross-engine/diversity.md](evidence/afterimage-cross-engine/diversity.md) Do more diverse launches solve more tasks?
- [cross-engine/generator.md](evidence/afterimage-cross-engine/generator.md) Can a learned launch generator recover misses?
- [cross-engine/guided.md](evidence/afterimage-cross-engine/guided.md) Do frozen scores make guided search faster?
- [cross-engine/miss.md](evidence/afterimage-cross-engine/miss.md) Training on missed launches
- [cross-engine](evidence/afterimage-cross-engine/README.md) Cross-engine proposal benchmark
- [cross-engine/selection.md](evidence/afterimage-cross-engine/selection.md) Choosing five launches from 96
- [decision](evidence/afterimage-decision/README.md) Decision-focused V2 before training
- [decision-study](evidence/afterimage-decision-study/README.md) Decision head training on held-out MuJoCo systems
- [proposal](evidence/afterimage-proposal/README.md) Action proposals before training
- [ranking](evidence/afterimage-ranking/README.md) Frozen candidate ranking in unfamiliar MuJoCo worlds

## Robotics and demonstration calibration

- [incomplete-physics](evidence/afterimage-incomplete-physics/README.md) Can one demonstration improve planning with missing physical information?
- [motor-study/PROTOCOL.md](evidence/afterimage-motor-study/PROTOCOL.md) Motor transfer experiment
- [motor-study](evidence/afterimage-motor-study/README.md) Can learned motor calibration beat conventional estimation?
- [motor-v2](evidence/afterimage-motor-v2/README.md) V2 motor context before training
- [native-mujoco](evidence/afterimage-native-mujoco/README.md) Native MuJoCo verification
- [scenario-v2](evidence/afterimage-scenario-v2/README.md) Does frozen V2 improve scenario search?
- [scenarios](evidence/afterimage-scenarios/README.md) Scenario search on imported MJCFs
- [v2-diagnostic](evidence/afterimage-v2-diagnostic/README.md) Why frozen V2 misses mass changes in MuJoCo
- [v2-imports/METHODS.md](evidence/afterimage-v2-imports/METHODS.md) Frozen V2 import evaluation
- [v2-imports](evidence/afterimage-v2-imports/README.md) Afterimage V2 on 25 unfamiliar imports

## Second-generation dynamics

- [diverse-audit](evidence/afterimage-diverse-audit/README.md) Frozen Afterimage audit against diverse-v1
- [gen2](evidence/afterimage-gen2/README.md) Afterimage V2, demonstration-conditioned rigid dynamics
- [gen2-data](evidence/afterimage-gen2-data/README.md) V2 procedural physics scaling study
- [gen2-factorial/protocol.md](evidence/afterimage-gen2-factorial/protocol.md) How to reproduce the V2 factorial screen
- [gen2-factorial](evidence/afterimage-gen2-factorial/README.md) Afterimage V2 on the RTX 3050 Laptop GPU
- [gen2-live](evidence/afterimage-gen2-live/README.md) V2 comparison in the Afterimage sandbox
- [gen2-oracle](evidence/afterimage-gen2-oracle/README.md) Afterimage V2, Choosing dynamics from a demonstration
- [gen2-pilot](evidence/afterimage-gen2-pilot/README.md) Afterimage V2, First controlled dynamics training run
- [gen2-residual](evidence/afterimage-gen2-residual/README.md) Afterimage V2, Residual dynamics and counterfactual supervision
- [gen2-scale](evidence/afterimage-gen2-scale/README.md) Afterimage V2, Scaling dynamics on a 4 GB RTX 3050 Laptop GPU
- [gen2-swaps/protocol.md](evidence/afterimage-gen2-swaps/protocol.md) Single-law substitution protocol
- [gen2-swaps](evidence/afterimage-gen2-swaps/README.md) Which physical mechanisms transfer in Afterimage?
- [rigid-design](evidence/afterimage-rigid-design/README.md) 3D world model, preflight evidence

## Sandbox planning and timestep controls

- [world-search/DIRECTION.md](evidence/afterimage-world-search/DIRECTION.md) Afterimage, A local tool for searching possible futures
- [ADAPTIVE.md](../sandbox/pilot/ADAPTIVE.md) Adaptive search on 512 held-out layouts
- [FROZEN_AUDIT.md](../sandbox/pilot/FROZEN_AUDIT.md) Why did geometry win the hard pilot?
- [README.md](../sandbox/pilot/README.md) Ball launch pilot
- [ROUTES.md](../sandbox/pilot/ROUTES.md) Harder goal search with the frozen model
- [SCENE.md](../sandbox/pilot/SCENE.md) Scene-aware launch search
- [STAGES.md](../sandbox/pilot/STAGES.md) Multi-stage planning and moving worlds
- [diverse](../sandbox/pilot/diverse/README.md) Afterimage physics transfer benchmark
- [unfamiliar/ACCURACY.md](../sandbox/pilot/unfamiliar/ACCURACY.md) Timestep sensitivity in Afterimage
- [unfamiliar](../sandbox/pilot/unfamiliar/README.md) Unfamiliar imported worlds
- [unfamiliar/delivery-v2](../sandbox/pilot/unfamiliar/delivery-v2/README.md) Delivery v2

## Vision, transfer and early scaling

- [wm-cascade](evidence/afterimage-wm-cascade/README.md) Afterimage, Cascade v1
- [wm-cascade-geometry](evidence/afterimage-wm-cascade-geometry/README.md) Afterimage, Three contacts with unseen spacing
- [wm-context](evidence/afterimage-wm-context/README.md) Afterimage, Can learned context beat three observed launches?
- [wm-dino-precision](evidence/afterimage-wm-dino-precision/README.md) Frozen DINOv2, Can the visible puck be localized precisely?
- [wm-early-geometry](evidence/afterimage-wm-early-geometry/README.md) Experiment C, Preserving early geometry in imagined pushes
- [wm-gate-a5](evidence/afterimage-wm-gate-a5/README.md) Gate A.5 Evidence — Real Frozen DINOv2-Small Representation Feasibility & Persistent-Residual CUDA Audit
- [wm-gate-b1](evidence/afterimage-wm-gate-b1/README.md) Afterimage, Gate B1 Evidence Report (Hidden-Collision Counterfactual Memory)
- [wm-gate-b15](evidence/afterimage-wm-gate-b15/README.md) Afterimage, Gate B1.5 development benchmark
- [wm-gate-b15-diagnostics](evidence/afterimage-wm-gate-b15-diagnostics/README.md) Gate B1.5, Where starting geometry stops influencing predictions
- [wm-gate-b16](evidence/afterimage-wm-gate-b16/README.md) Afterimage, Revised training data and shortcut audit
- [wm-gate-b16-eight](evidence/afterimage-wm-gate-b16-eight/README.md) Afterimage B1.6, Can the existing world model fit eight layouts?
- [wm-gate-b16-eight-ranked](evidence/afterimage-wm-gate-b16-eight-ranked/README.md) Afterimage B1.6, Counterfactual exit ranking on eight layouts
- [wm-gate-b16-pilot](evidence/afterimage-wm-gate-b16-pilot/README.md) Afterimage B1.6, Data-only training pilot
- [wm-gradient-audit](evidence/afterimage-wm-gradient-audit/README.md) Afterimage, Gradient audit and single-pair fit
- [wm-hidden-first](evidence/afterimage-wm-hidden-first/README.md) Afterimage, First hidden-physics training run
- [wm-hidden-physics](evidence/afterimage-wm-hidden-physics/README.md) Afterimage, Hidden physics
- [wm-intervention](evidence/afterimage-wm-intervention/README.md) Afterimage, Timed intervention
- [wm-joint-choice](evidence/afterimage-wm-joint-choice/README.md) Afterimage, Joint shot supervision on layout 08
- [wm-joint-stability](evidence/afterimage-wm-joint-stability/README.md) Afterimage, Three controlled changes on layout 08
- [wm-mechanism](evidence/afterimage-wm-mechanism/README.md) Afterimage, Which changes made the successful shot planner work?
- [wm-position-head](evidence/afterimage-wm-position-head/README.md) Experiment A, Can a position head recover useful decisions from a frozen world model?
- [wm-position-trace](evidence/afterimage-wm-position-trace/README.md) Where the frozen world model carries puck position
- [wm-puck-position](evidence/afterimage-wm-puck-position/README.md) Milestone 1, Predicting where the hidden puck stops
- [wm-rollout-positions](evidence/afterimage-wm-rollout-positions/README.md) Experiment B, Supervision throughout the rollout
- [wm-scaling/GENERATOR.md](evidence/afterimage-wm-scaling/GENERATOR.md) Twelve mechanisms for the Afterimage scaling study
- [wm-scaling/PILOT.md](evidence/afterimage-wm-scaling/PILOT.md) Eight-run scaling pilot
- [wm-scaling](evidence/afterimage-wm-scaling/README.md) Afterimage, Measuring scale under a consumer GPU budget
- [wm-scaling/RESOURCES.md](evidence/afterimage-wm-scaling/RESOURCES.md) Where to run the Afterimage scaling study
- [wm-scaling/RESULTS.md](evidence/afterimage-wm-scaling/RESULTS.md) Model size helped most on two unseen laws
- [wm-short-demo](evidence/afterimage-wm-short-demo/README.md) Afterimage, Three short demonstrations
- [wm-transfer-first](evidence/afterimage-wm-transfer-first/README.md) Afterimage, First shared-world experiment
- [wm-transfer-suite](evidence/afterimage-wm-transfer-suite/README.md) Afterimage, Transfer suite
- [wm-turn-trace](evidence/afterimage-wm-turn-trace/README.md) Afterimage, Where the turning prediction breaks
- [wm-two-push](evidence/afterimage-wm-two-push/README.md) Afterimage, Two pushes on layout 08

## Mesh dynamics, collisions and materials

- [chain-audit](evidence/afterimage-chain-audit/README.md) Where the frozen world model loses collision accuracy
- [fresh-delivery/protocol.md](evidence/afterimage-fresh-delivery/protocol.md) Frozen imported-world evaluation
- [fresh-delivery](evidence/afterimage-fresh-delivery/README.md) Afterimage on fresh imported worlds
- [inference/method.md](evidence/afterimage-inference/method.md) Frozen inference protocol
- [inference](evidence/afterimage-inference/README.md) Can Afterimage rank 3,553 plans in 136 ms?
- [material-context](evidence/afterimage-material-context/README.md) Inferring friction and restitution from 0.9 seconds of motion
- [mesh-impact](evidence/afterimage-mesh-impact/README.md) Afterimage, Where the collision prediction goes wrong
- [mesh-response](evidence/afterimage-mesh-response/README.md) Afterimage, Does explicit collision response improve planning?
- [mesh-rollout](evidence/afterimage-mesh-rollout/README.md) Afterimage, Mesh rollout on a 4 GB RTX 3050 Laptop
- [mesh-scaling](evidence/afterimage-mesh-scaling/README.md) Afterimage, How far can the RTX 3050 scale?
- [mesh-training](evidence/afterimage-mesh-training/README.md) Afterimage, Controlled width comparison on imported worlds
- [mesh-training/tables.md](evidence/afterimage-mesh-training/tables.md) Width comparison, detailed measurements
- [multibody](evidence/afterimage-multibody/README.md) Multi-object collision chains on the RTX 3050 Laptop GPU
- [scene-setup/method.md](evidence/afterimage-scene-setup/method.md) Measuring scene startup on the frozen delivery planner
- [scene-setup](evidence/afterimage-scene-setup/README.md) Afterimage, Scene initialization on the RTX 3050 Laptop GPU
- [triangle-contact](evidence/afterimage-triangle-contact/README.md) Continuous surface contact on the RTX 3050 Laptop GPU
- [unknown-material](evidence/afterimage-unknown-material/README.md) Unknown materials from one short demonstration
