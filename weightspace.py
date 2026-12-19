"""Weight-space programming, pure-NumPy variant for Synalinks.

Implements the hackathon subject's three building blocks without Keras:
a trainable variable holding the network itself as JSON, a module that
executes it, and an optimizer that programs it under an evaluation budget.
An LLM agent can be plugged in as the proposer; a deterministic heuristic
proposer is included so the experiment reproduces offline with no API key.
"""
from __future__ import annotations

import copy
import hashlib
import json
import threading
from dataclasses import dataclass, field

import numpy as np

ACTIVATIONS = {
    "tanh": np.tanh,
    "relu": lambda x: np.maximum(x, 0.0),
    "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
    "identity": lambda x: x,
}
SAFE_LAYER_TYPES = {"dense"}


class InvalidCandidate(ValueError):
    """Raised before evaluation; an invalid candidate costs no budget."""


@dataclass
class NetworkVariable:
    """The network itself as a JSON trainable variable (subject section 3.2)."""

    architecture: list  # [{"type":"dense","units":int,"activation":str}, ...]
    weights: dict  # "dense_0/kernel" -> nested lists, "dense_0/bias" -> list
    description: str = ""
    input_dim: int = 0
    output_dim: int = 0

    def to_json(self) -> str:
        return json.dumps(
            {
                "architecture": self.architecture,
                "weights": self.weights,
                "description": self.description,
                "input_dim": self.input_dim,
                "output_dim": self.output_dim,
            },
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, text: str) -> "NetworkVariable":
        d = json.loads(text)
        return cls(**d)

    def config_hash(self) -> str:
        return hashlib.sha256(
            json.dumps(self.architecture, sort_keys=True).encode()
        ).hexdigest()[:16]

    def param_count(self) -> int:
        return sum(int(np.asarray(w).size) for w in self.weights.values())


def init_network(input_dim, hidden, output_dim, description="", seed=0, scale=0.5):
    rng = np.random.default_rng(seed)
    widths = [input_dim] + list(hidden) + [output_dim]
    arch, weights = [], {}
    for i in range(len(widths) - 1):
        last = i == len(widths) - 2
        arch.append(
            {
                "type": "dense",
                "units": widths[i + 1],
                "activation": "identity" if last else "tanh",
            }
        )
        weights[f"dense_{i}/kernel"] = (
            rng.normal(0, scale, size=(widths[i], widths[i + 1]))
        ).tolist()
        weights[f"dense_{i}/bias"] = np.zeros(widths[i + 1]).tolist()
    return NetworkVariable(arch, weights, description, input_dim, output_dim)


def validate(var: NetworkVariable, max_params: int = 10_000) -> None:
    """Subject section 3.2 checks; raises InvalidCandidate, costs no budget."""
    if not var.architecture:
        raise InvalidCandidate("empty architecture")
    expected = {}
    width = var.input_dim
    for i, layer in enumerate(var.architecture):
        if layer.get("type") not in SAFE_LAYER_TYPES:
            raise InvalidCandidate(f"unsafe layer type: {layer.get('type')!r}")
        if layer.get("activation") not in ACTIVATIONS:
            raise InvalidCandidate(f"unknown activation: {layer.get('activation')!r}")
        units = int(layer["units"])
        expected[f"dense_{i}/kernel"] = (width, units)
        expected[f"dense_{i}/bias"] = (units,)
        width = units
    if width != var.output_dim:
        raise InvalidCandidate("output shape does not match data model")
    for path, shape in expected.items():
        if path not in var.weights:
            raise InvalidCandidate(f"missing weight path {path}")
        if np.asarray(var.weights[path], dtype=float).shape != shape:
            raise InvalidCandidate(f"shape mismatch at {path}")
    extra = set(var.weights) - set(expected)
    if extra:
        raise InvalidCandidate(f"weight paths match nothing: {sorted(extra)}")
    if var.param_count() > max_params:
        raise InvalidCandidate("parameter count exceeds max_params")
    forward(var, np.zeros((1, var.input_dim)))  # one forward pass must succeed


def forward(var: NetworkVariable, x: np.ndarray) -> np.ndarray:
    h = np.asarray(x, dtype=float)
    for i, layer in enumerate(var.architecture):
        h = h @ np.asarray(var.weights[f"dense_{i}/kernel"], dtype=float)
        h = h + np.asarray(var.weights[f"dense_{i}/bias"], dtype=float)
        h = ACTIVATIONS[layer["activation"]](h)
    return h


class NeuralNetworkModule:
    """Executes a NetworkVariable; rebuilds only when architecture changes."""

    def __init__(self, variable: NetworkVariable, max_params: int = 10_000):
        validate(variable, max_params)
        self.variable = variable
        self.max_params = max_params
        self._built_hash = variable.config_hash()
        self.rebuilds = 1

    def set_variable(self, variable: NetworkVariable) -> None:
        validate(variable, self.max_params)
        if variable.config_hash() != self._built_hash:
            self._built_hash = variable.config_hash()
            self.rebuilds += 1
        self.variable = variable

    def __call__(self, x):
        return forward(self.variable, x)


def grow_function_preserving(var: NetworkVariable, layer_index: int, extra: int):
    """Net2Net widening: new units start zeroed downstream, behavior unchanged."""
    out = copy.deepcopy(var)
    i = layer_index
    kernel = np.asarray(out.weights[f"dense_{i}/kernel"], dtype=float)
    bias = np.asarray(out.weights[f"dense_{i}/bias"], dtype=float)
    out.weights[f"dense_{i}/kernel"] = np.hstack(
        [kernel, np.zeros((kernel.shape[0], extra))]
    ).tolist()
    out.weights[f"dense_{i}/bias"] = np.concatenate([bias, np.zeros(extra)]).tolist()
    nxt = np.asarray(out.weights[f"dense_{i+1}/kernel"], dtype=float)
    out.weights[f"dense_{i+1}/kernel"] = np.vstack(
        [nxt, np.zeros((extra, nxt.shape[1]))]
    ).tolist()
    out.architecture[i]["units"] += extra
    return out


@dataclass
class Budget:
    max_evaluations: int
    used: int = 0

    def spend(self):
        if self.used >= self.max_evaluations:
            raise InvalidCandidate("evaluation budget exhausted")
        self.used += 1


@dataclass
class WeightSpaceOptimizer:
    """Programs the variable under a host-enforced budget (subject 3.3).

    `proposer` is any callable (variable, evaluate, rng) -> candidate.
    An RLM/LLM agent plugs in here; `evaluate` only ever sees the training
    batch, so the validation batch that decides survival cannot leak.
    """

    proposer: object
    max_evaluations: int = 50
    max_params: int = 10_000
    history: list = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def optimize(self, module, x_train, y_train, x_val, y_val, rounds=10, seed=0):
        rng = np.random.default_rng(seed)
        budget = Budget(self.max_evaluations)

        def score(var, x, y):
            pred = forward(var, x)
            acc = float(np.mean(np.argmax(pred, axis=1) == np.argmax(y, axis=1)))
            # Cross-entropy tie-break: a smooth signal between accuracy steps.
            z = pred - pred.max(axis=1, keepdims=True)
            logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
            ce = float(-np.mean(np.sum(y * logp, axis=1)))
            return acc - 0.05 * min(ce, 5.0)

        best_val = score(module.variable, x_val, y_val)
        self.history.append({"round": 0, "val": best_val, "evaluations": 0})
        for r in range(1, rounds + 1):
            parent = copy.deepcopy(module.variable)

            def evaluate(candidate):
                validate(candidate, self.max_params)  # invalid: no budget spent
                budget.spend()
                return score(candidate, x_train, y_train)

            try:
                candidate = self.proposer(copy.deepcopy(parent), evaluate, rng)
                validate(candidate, self.max_params)
            except InvalidCandidate:
                candidate = parent
            finally:
                module.set_variable(parent)  # restore under lock, always
            with self._lock:
                module.set_variable(candidate)
                child_val = score(candidate, x_val, y_val)
                if child_val >= best_val:
                    best_val = child_val
                else:
                    module.set_variable(parent)
            self.history.append(
                {"round": r, "val": best_val, "evaluations": budget.used}
            )
        return best_val


def heuristic_proposer(step=0.6, grow_probability=0.15):
    """Offline stand-in for the RLM agent: edit weights, keep what evaluates
    better on the training batch, occasionally grow a layer (Net2Net)."""

    def propose(var, evaluate, rng):
        best, best_score = var, evaluate(var)
        for t in range(24):
            cand = copy.deepcopy(best)
            if rng.random() < grow_probability and len(cand.architecture) > 1:
                cand = grow_function_preserving(cand, 0, 2)
            scale = step * (0.5 if t >= 16 else 1.0)
            paths = list(cand.weights)
            for path in paths:
                w = np.asarray(cand.weights[path], dtype=float)
                mask = rng.random(w.shape) < 0.25
                w = w + mask * rng.normal(0, scale, w.shape)
                cand.weights[path] = w.tolist()
            try:
                s = evaluate(cand)
            except InvalidCandidate:
                continue
            if s >= best_score:
                best, best_score = cand, s
        return best

    return propose
