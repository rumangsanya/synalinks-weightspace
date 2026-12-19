"""Reproducible experiment: budgeted weight-space programming vs zero-shot.

Trains a small classifier from scratch (XOR quadrants) with no gradients.
Compares max_evaluations=0 (zero-feedback: the initial network is submitted
as written) against a budgeted optimizer. Deterministic seeds; CPU seconds.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weightspace import (  # noqa: E402
    NeuralNetworkModule,
    WeightSpaceOptimizer,
    forward,
    heuristic_proposer,
    init_network,
)


def make_data(n=600, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (n, 2))
    y = (x[:, 0] * x[:, 1] > 0).astype(int)
    return x, np.eye(2)[y]


def accuracy(var, x, y):
    return float(np.mean(np.argmax(forward(var, x), 1) == np.argmax(y, 1)))


def run(seed):
    x, y = make_data(seed=42)
    x_tr, y_tr, x_val, y_val = x[:450], y[:450], x[450:], y[450:]
    zero = init_network(2, [6], 2, "xor quadrants", seed=seed)
    zero_acc = accuracy(zero, x_val, y_val)
    mod = NeuralNetworkModule(init_network(2, [6], 2, "xor quadrants", seed=seed))
    opt = WeightSpaceOptimizer(heuristic_proposer(), max_evaluations=1500)
    opt.optimize(mod, x_tr, y_tr, x_val, y_val, rounds=30, seed=seed)
    budgeted = accuracy(mod.variable, x_val, y_val)
    return {
        "seed": seed,
        "zero_evaluation_val_accuracy": round(zero_acc, 4),
        "budgeted_val_accuracy": round(budgeted, 4),
        "evaluations_used": opt.history[-1]["evaluations"],
        "final_params": mod.variable.param_count(),
        "history": opt.history,
    }


if __name__ == "__main__":
    results = [run(s) for s in range(5)]
    summary = {
        "task": "xor-quadrants classifier from scratch, no gradients",
        "zero_evaluation_mean": round(
            float(np.mean([r["zero_evaluation_val_accuracy"] for r in results])), 4
        ),
        "budgeted_mean": round(
            float(np.mean([r["budgeted_val_accuracy"] for r in results])), 4
        ),
        "runs": results,
    }
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in summary if k != "runs"}, indent=2))
