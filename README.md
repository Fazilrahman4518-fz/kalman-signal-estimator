# Kalman Signal Estimator

A dependency-free Python implementation of a one-dimensional Kalman filter for estimating a hidden signal from noisy measurements. It exposes each prediction, Kalman gain, posterior estimate, and uncertainty so the recursive Bayesian update remains easy to inspect.

## Why this project

The portfolio includes forecasting, regression, Gaussian processes, classification, ensembles, clustering, reinforcement learning, and monitoring. This project adds sequential state estimation: it combines a process model with noisy observations to maintain a continuously updated belief about a hidden value.

## Quick start

```bash
python -m unittest discover -s tests -v
PYTHONPATH=. python -m kalman_filter.cli --data examples/signal.csv --process-variance 0.02 --measurement-variance 1.0
```

The CSV demo expects `measurement` and `truth` columns, with an optional `step` column.

## Methodology

The filter first predicts that the hidden signal remains near the previous estimate and increases uncertainty by the process variance. It then computes the Kalman gain from predicted and measurement uncertainty, pulls the prediction toward the new observation, and reduces uncertainty after incorporating that observation. The process variance controls responsiveness while measurement variance controls trust in observations.

## Limitations

This educational implementation models one scalar state with constant dynamics. It does not cover multidimensional matrices, control inputs, nonlinear transitions, or adaptive noise estimation. Those are natural extensions for tracking motion or sensor fusion.

## Project structure

```text
kalman_filter/model.py       recursive estimator and error metric
kalman_filter/cli.py         CSV command-line demo
examples/signal.csv          noisy constant-signal example
tests/test_model.py          five unit tests
```

MIT licensed. No third-party runtime dependencies.
