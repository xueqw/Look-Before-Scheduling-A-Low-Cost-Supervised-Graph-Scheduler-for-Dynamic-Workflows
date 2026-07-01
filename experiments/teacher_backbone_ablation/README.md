# Teacher and Backbone Ablation Artifacts

This directory packages the supervised ablation used by the paper:

- Teachers: `HEFT` and `SDL`
- Backbones: `GAT` and `GATv2`
- Scenarios: `5x5_5.4`, `5x5_9`, `6x4_5.4`, `6x4_9`
- Seeds: `3`, `4`, `5`, `6`

## Contents

```text
memory/HEFT/    HEFT teacher trajectories
memory/SDL/     SDL teacher trajectories
models/         trained actor state_dict files
logs/           original training logs for each teacher/backbone/seed
scripts/        helper scripts used to generate SDL labels and run the grid
```

Each teacher memory contains 500 training instances and 14,253 state-action pairs.
The SDL memories relabel the same HEFT states with Sum-Descendant Lookahead:

```text
SDL_score = EFT + Wd2End / sigma
```

## Memory Naming

```text
memory/HEFT/HEFT_memory_500_5x5_5.4_14253.pkl
memory/HEFT/HEFT_memory_500_5x5_9_14253.pkl
memory/HEFT/HEFT_memory_500_6x4_5.4_14253.pkl
memory/HEFT/HEFT_memory_500_6x4_9_14253.pkl

memory/SDL/SDL_memory_500_5x5_5.4.pkl
memory/SDL/SDL_memory_500_5x5_9.pkl
memory/SDL/SDL_memory_500_6x4_5.4.pkl
memory/SDL/SDL_memory_500_6x4_9.pkl
```

`train_supervised.py` reads these files directly.

## Model Naming

```text
models/{HEFT,SDL}/{scenario}/{gat,gatv2}_seed{seed}.pth
```

Each `.pth` file is a bare actor `state_dict`. Rebuild the actor with matching
arguments before loading it, especially:

- `--teacher`
- `--gnn_version`
- `--vm_types`
- `--each_vm_type_num`
- `--arr_rate`

For example:

```powershell
.\.venv\Scripts\python.exe evaluate_actor.py --device cpu --teacher sdl --gnn_version gatv2 --vm_types 6 --each_vm_type_num 4 --arr_rate 5.4 --algo_seed 3 --test_num 100
```

Linux:

```bash
./.venv/bin/python evaluate_actor.py --device cpu --teacher sdl --gnn_version gatv2 --vm_types 6 --each_vm_type_num 4 --arr_rate 5.4 --algo_seed 3 --test_num 100
```

Use `--test_num 1` for a quick local CPU check.

## Reported Ablation

The paper reports the all-seed mean over seeds `{3, 4, 5, 6}`. The original
logs are kept here for reproducibility and auditability.
