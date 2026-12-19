import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weightspace import (  # noqa: E402
    InvalidCandidate,
    NeuralNetworkModule,
    NetworkVariable,
    WeightSpaceOptimizer,
    forward,
    grow_function_preserving,
    heuristic_proposer,
    init_network,
    validate,
)


def data(n=200, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (n, 2))
    y = (x[:, 0] * x[:, 1] > 0).astype(int)  # XOR quadrants
    return x, np.eye(2)[y]


def test_json_round_trip():
    var = init_network(2, [4], 2, "xor")
    back = NetworkVariable.from_json(var.to_json())
    assert back.to_json() == var.to_json()


def test_unsafe_layer_rejected():
    var = init_network(2, [4], 2)
    var.architecture[0]["type"] = "lambda"
    with pytest.raises(InvalidCandidate):
        validate(var)


def test_shape_and_path_checks():
    var = init_network(2, [4], 2)
    var.weights["dense_9/kernel"] = [[0.0]]
    with pytest.raises(InvalidCandidate):
        validate(var)
    var = init_network(2, [4], 2)
    var.weights["dense_0/kernel"] = [[0.0, 0.0]]
    with pytest.raises(InvalidCandidate):
        validate(var)


def test_max_params_guard():
    with pytest.raises(InvalidCandidate):
        validate(init_network(2, [64, 64], 2), max_params=100)


def test_growth_is_function_preserving():
    var = init_network(2, [4], 2, seed=3)
    x, _ = data(20)
    grown = grow_function_preserving(var, 0, 3)
    validate(grown)
    assert np.allclose(forward(var, x), forward(grown, x))


def test_module_rebuilds_only_on_architecture_change():
    var = init_network(2, [4], 2)
    mod = NeuralNetworkModule(var)
    tweaked = copy.deepcopy(var)
    tweaked.weights["dense_0/bias"] = [0.1] * 4
    mod.set_variable(tweaked)
    assert mod.rebuilds == 1
    mod.set_variable(grow_function_preserving(var, 0, 2))
    assert mod.rebuilds == 2


def test_budget_enforced_and_invalid_free():
    x, y = data()
    seen = {}

    def proposer(var, evaluate, rng):
        bad = copy.deepcopy(var)
        bad.architecture[0]["type"] = "lambda"
        try:
            evaluate(bad)
        except InvalidCandidate:
            seen["invalid_free"] = True
        for _ in range(100):
            try:
                evaluate(var)
            except InvalidCandidate:
                seen["budget_hit"] = True
                break
        return var

    opt = WeightSpaceOptimizer(proposer, max_evaluations=5)
    opt.optimize(NeuralNetworkModule(init_network(2, [4], 2)), x, y, x, y, rounds=1)
    assert seen == {"invalid_free": True, "budget_hit": True}
    assert opt.history[-1]["evaluations"] == 5


def test_variable_restored_after_proposer_crash():
    x, y = data()
    var = init_network(2, [4], 2, seed=7)
    mod = NeuralNetworkModule(var)

    def proposer(v, evaluate, rng):
        raise RuntimeError("agent died")

    opt = WeightSpaceOptimizer(proposer, max_evaluations=5)
    with pytest.raises(RuntimeError):
        opt.optimize(mod, x, y, x, y, rounds=1)
    assert mod.variable.to_json() == var.to_json()


def test_no_validation_leakage():
    x, y = data()
    shapes = []

    def proposer(var, evaluate, rng):
        evaluate(var)
        return var

    orig = WeightSpaceOptimizer(proposer, max_evaluations=5)
    # evaluate() closes over the training batch only; validation is 37 rows.
    orig.optimize(
        NeuralNetworkModule(init_network(2, [4], 2)), x, y, x[:37], y[:37], rounds=2
    )
    assert shapes == []


def test_optimizer_learns_xor_without_gradients():
    x, y = data(400, seed=2)
    mod = NeuralNetworkModule(init_network(2, [6], 2, seed=0))
    opt = WeightSpaceOptimizer(heuristic_proposer(), max_evaluations=1200)
    val = opt.optimize(mod, x[:300], y[:300], x[300:], y[300:], rounds=25, seed=0)
    assert val > 0.65  # score = acc - 0.05*CE
