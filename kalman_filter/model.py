"""One-dimensional Kalman filter for noisy signal estimation."""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class Estimate:
    prediction: float
    measurement: float
    estimate: float
    variance: float
    gain: float


class KalmanFilter1D:
    """Recursive Bayesian estimator for a scalar signal with Gaussian noise."""

    def __init__(self, process_variance: float = 0.01,
                 measurement_variance: float = 1.0,
                 initial_estimate: float = 0.0,
                 initial_variance: float = 1.0) -> None:
        if process_variance < 0 or measurement_variance <= 0 or initial_variance < 0:
            raise ValueError("process variance must be non-negative; measurement variance must be positive")
        for value in (initial_estimate, process_variance, measurement_variance, initial_variance):
            if not math.isfinite(value):
                raise ValueError("parameters must be finite")
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.estimate = initial_estimate
        self.variance = initial_variance

    def update(self, measurement: float) -> Estimate:
        if not math.isfinite(measurement):
            raise ValueError("measurement must be finite")
        prediction = self.estimate
        predicted_variance = self.variance + self.process_variance
        gain = predicted_variance / (predicted_variance + self.measurement_variance)
        self.estimate = prediction + gain * (measurement - prediction)
        self.variance = (1.0 - gain) * predicted_variance
        return Estimate(prediction, measurement, self.estimate, self.variance, gain)

    def filter(self, measurements: Sequence[float]) -> list[Estimate]:
        if not measurements:
            raise ValueError("measurements must be non-empty")
        return [self.update(measurement) for measurement in measurements]

    @staticmethod
    def mean_absolute_error(estimates: Sequence[Estimate], truth: Sequence[float]) -> float:
        if not estimates or len(estimates) != len(truth):
            raise ValueError("estimates and truth must be non-empty and have matching lengths")
        return sum(abs(item.estimate - actual) for item, actual in zip(estimates, truth)) / len(truth)
