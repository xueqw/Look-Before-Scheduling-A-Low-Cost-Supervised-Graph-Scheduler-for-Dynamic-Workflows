# A Low-Cost Supervised Graph Scheduler for Dynamic Workflow Scheduling

This repository contains the code and packaged experiment artifacts for the paper
**A Low-Cost Supervised Graph Scheduler for Dynamic Workflow Scheduling**.

The repository focuses on supervised graph scheduling for dynamic workflow scheduling
(DWS). It keeps only the algorithms and artifacts used by the paper:

- HEFT teacher labels
- Sum-Descendant Lookahead (SDL) teacher labels
- GAT and GATv2 graph backbones
- Supervised behavior cloning over four DWS scenarios
- Teacher/backbone ablation logs, memory files, and trained actor checkpoints

## Repository Layout

```text
train_supervised.py                         # supervised HEFT/SDL training entrypoint
evaluate_actor.py                           # evaluate a packaged trained actor
config/Params.py                            # paper-focused command-line arguments
policy/graph_scheduler.py                   # graph scheduler model implementation
env/workflow_scheduling_v3/                 # DWS simulator
experiments/teacher_backbone_ablation/      # packaged ablation artifacts
figures/                                    # paper figures and tables
requirements-supervised*.txt                # install manifests
```

The ablation package contains:

```text
experiments/teacher_backbone_ablation/
  memory/
    HEFT/                                   # HEFT teacher trajectories
    SDL/                                    # SDL relabeled teacher trajectories
  models/                                   # trained GAT/GATv2 actor state_dicts
  logs/                                     # original training logs for each seed
  scripts/                                  # relabeling and ablation launch scripts
```

## Requirements

Use Python 3.11. For a CPU-only Windows setup:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -r requirements-supervised-torch-cpu.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-supervised-runtime.txt
```

If the Python launcher is not available, replace `py -3.11` with the local
Python 3.11 executable, for example `python`.

If PyTorch is already installed, install only the project runtime packages:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-supervised.txt
```

For a CPU-only Linux setup:

```bash
python3.11 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip setuptools wheel
./.venv/bin/python -m pip install -r requirements-supervised-torch-cpu.txt
./.venv/bin/python -m pip install -r requirements-supervised-runtime.txt
```

If `python3.11` is not available, install Python 3.11 first or replace it with
the local Python 3.11 executable.

## Quick Smoke Test

Run one supervised update on the `6x4_5.4` scenario:

```powershell
.\.venv\Scripts\python.exe train_supervised.py --device cpu --teacher sdl --gnn_version gatv2 --vm_types 6 --each_vm_type_num 4 --arr_rate 5.4 --lr_a 0.0001 --log_interval 1 --max_updates 1
```

Linux:

```bash
./.venv/bin/python train_supervised.py --device cpu --teacher sdl --gnn_version gatv2 --vm_types 6 --each_vm_type_num 4 --arr_rate 5.4 --lr_a 0.0001 --log_interval 1 --max_updates 1
```

The script reads teacher memory directly from:

```text
experiments/teacher_backbone_ablation/memory/
```

Newly trained actors are written to:

```text
outputs/
```

## Paper-Style Supervised Runs

The paper evaluates four scenarios:

```text
5x5_5.4
5x5_9
6x4_5.4
6x4_9
```

For example, to train GATv2+SDL on `6x4_5.4`:

```powershell
.\.venv\Scripts\python.exe train_supervised.py --device cpu --teacher sdl --gnn_version gatv2 --vm_types 6 --each_vm_type_num 4 --arr_rate 5.4 --lr_a 0.0001 --batch_size 64 --max_updates 5 --algo_seed 3
```

Linux:

```bash
./.venv/bin/python train_supervised.py --device cpu --teacher sdl --gnn_version gatv2 --vm_types 6 --each_vm_type_num 4 --arr_rate 5.4 --lr_a 0.0001 --batch_size 64 --max_updates 5 --algo_seed 3
```

To run the HEFT-supervised counterpart:

```powershell
.\.venv\Scripts\python.exe train_supervised.py --device cpu --teacher heft --gnn_version gatv2 --vm_types 6 --each_vm_type_num 4 --arr_rate 5.4 --lr_a 0.0001 --batch_size 64 --max_updates 5 --algo_seed 3
```

Use `--gnn_version gat` for the GAT backbone.

## Evaluate Packaged Actors

The trained actors packaged under `experiments/teacher_backbone_ablation/models/`
can be evaluated without retraining. For example, to evaluate the packaged
`SDL + GATv2` actor for `6x4_5.4`, seed `3`:

```powershell
.\.venv\Scripts\python.exe evaluate_actor.py --device cpu --teacher sdl --gnn_version gatv2 --vm_types 6 --each_vm_type_num 4 --arr_rate 5.4 --algo_seed 3 --test_num 100
```

Linux:

```bash
./.venv/bin/python evaluate_actor.py --device cpu --teacher sdl --gnn_version gatv2 --vm_types 6 --each_vm_type_num 4 --arr_rate 5.4 --algo_seed 3 --test_num 100
```

For a quick local check on CPU, use `--test_num 1`; full CPU evaluation can take
several minutes.

By default, `evaluate_actor.py` loads:

```text
experiments/teacher_backbone_ablation/models/{HEFT,SDL}/{scenario}/{gat,gatv2}_seed{seed}.pth
```

You can also point to a checkpoint explicitly:

```powershell
.\.venv\Scripts\python.exe evaluate_actor.py --device cpu --teacher sdl --gnn_version gatv2 --vm_types 6 --each_vm_type_num 4 --arr_rate 5.4 --model_path experiments\teacher_backbone_ablation\models\SDL\6x4_5.4\gatv2_seed3.pth
```
