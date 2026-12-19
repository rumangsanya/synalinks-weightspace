# Weight-space programming for Synalinks (pure-NumPy variant)

Entry for the SynaLinks *Weight Space Programming* hackathon
(4 Dec 2026 → 15 Jan 2027). Implements the subject's three building blocks
in the pure-NumPy form the subject explicitly welcomes (§6), with no Keras
dependency, so the whole loop runs and reproduces on CPU in seconds.

## What is here

- `NetworkVariable` — the network itself as a JSON trainable variable:
  architecture (layer list) + weights keyed by path (`dense_0/kernel`),
  plus a description for the optimizer. JSON round-trip is exact.
- `NeuralNetworkModule` — executes the variable; rebuilds only when the
  architecture hash changes, a weights-only edit just reloads.
- `WeightSpaceOptimizer` — programs the variable under a host-enforced
  evaluation budget. The proposer is any callable
  `(variable, evaluate, rng) -> candidate`: an RLM/LLM agent plugs in
  there. `evaluate` only ever sees the **training** batch; the validation
  batch decides whether a child survives, so selection cannot leak.
  Invalid candidates (unsafe layer type, wrong shape/path, over
  `max_params`) are rejected **before** evaluation and cost no budget.
  The parent variable is restored in a `finally` block under a lock.
- `grow_function_preserving` — Net2Net widening: new units are zeroed
  downstream, so behavior is unchanged when the network grows.
- `heuristic_proposer` — deterministic offline stand-in for the agent
  (weight edits + occasional growth, kept only when training evaluation
  improves), so the experiment reproduces with no API key.

## Experiment

`python3 examples/experiment.py` — XOR-quadrant classifier written from
scratch, no gradients, 5 seeds, comparing the zero-evaluation setting
(`max_evaluations=0`, network submitted as initialized) with a budgeted
optimizer (1,500 evaluations):

| setting | validation accuracy (mean of 5 seeds) |
|---|---|
| zero-evaluation | 0.4987 |
| budgeted | 0.7546 |

Full per-seed history in `examples/results.json`. Score used for
selection is accuracy minus a small cross-entropy tie-break
(`acc - 0.05 * min(CE, 5)`), giving a smooth signal between accuracy steps.

## Tests

`python3 tests/run_tests.py` (plain asserts, no pytest needed) or
`pytest tests/` — 10 tests: JSON round-trip, unsafe-layer rejection,
shape/path checks, `max_params` guard, function-preserving growth,
rebuild-on-architecture-change only, budget enforcement with invalid
candidates free, variable restoration after proposer crash, no
validation leakage, and end-to-end learning without gradients.

## Language-model usage

This code was written with AI assistance during the hackathon period.
The optimizer's proposer interface is designed for an RLM agent; the
shipped heuristic proposer is the reproducible offline baseline, and the
README/results above are from that baseline, not from a paid model run.

## License

Apache License 2.0, matching the Synalinks framework.
