#!/usr/bin/env python3
"""Relabel packaged HEFT teacher memories with SDL actions.

SDL score:
    score_i = EFT_i + Wd2End / sigma_i

The script uses the HEFT memories under ../memory/HEFT and writes SDL memories
under ../memory/SDL. It keeps the state and reward fields unchanged and replaces
only the machine-action labels.
"""

from pathlib import Path
import pickle

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HEFT_DIR = ROOT / "memory" / "HEFT"
SDL_DIR = ROOT / "memory" / "SDL"

SCENARIOS = {
    "5x5_5.4": (
        HEFT_DIR / "HEFT_memory_500_5x5_5.4_14253.pkl",
        SDL_DIR / "SDL_memory_500_5x5_5.4.pkl",
    ),
    "5x5_9": (
        HEFT_DIR / "HEFT_memory_500_5x5_9_14253.pkl",
        SDL_DIR / "SDL_memory_500_5x5_9.pkl",
    ),
    "6x4_5.4": (
        HEFT_DIR / "HEFT_memory_500_6x4_5.4_14253.pkl",
        SDL_DIR / "SDL_memory_500_6x4_5.4.pkl",
    ),
    "6x4_9": (
        HEFT_DIR / "HEFT_memory_500_6x4_9_14253.pkl",
        SDL_DIR / "SDL_memory_500_6x4_9.pkl",
    ),
}


def relabel_one(name, src, dst):
    rng = np.random.RandomState(42)
    with src.open("rb") as f:
        memory = pickle.load(f)

    states, actions = memory[0], memory[1]
    new_actions = []
    heft_matches = 0
    changed = 0

    for state, action in zip(states, actions):
        candidate_task = int(np.asarray(state[0]).ravel()[0])
        workflow_features = np.asarray(state[1], dtype=np.float64)
        vm_features = np.asarray(state[5], dtype=np.float64)

        finish_time = vm_features[:, 1]
        vm_speed = vm_features[:, 2]
        descendant_workload = workflow_features[candidate_task, 2]

        heft_min = np.where(finish_time == finish_time.min())[0]
        if int(action) in heft_min:
            heft_matches += 1

        sdl_score = finish_time + descendant_workload / vm_speed
        sdl_min = np.where(sdl_score == sdl_score.min())[0]
        sdl_action = int(rng.choice(sdl_min))
        new_actions.append(sdl_action)
        changed += int(sdl_action != int(action))

    match_rate = heft_matches / len(states)
    changed_rate = changed / len(states)
    print(f"{name}: n={len(states)} HEFT_match={match_rate:.4f} SDL_changed={changed_rate:.4f}")
    if match_rate <= 0.98:
        raise RuntimeError(f"{name}: HEFT validation gate failed")

    SDL_DIR.mkdir(parents=True, exist_ok=True)
    relabeled = [states, new_actions, memory[2], memory[3], memory[4]] + list(memory[5:])
    with dst.open("wb") as f:
        pickle.dump(relabeled, f)
    print(f"wrote {dst}")


def main():
    for name, (src, dst) in SCENARIOS.items():
        relabel_one(name, src, dst)


if __name__ == "__main__":
    main()
