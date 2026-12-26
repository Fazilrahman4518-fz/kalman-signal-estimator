import unittest
from kalman_filter import KalmanFilter1D


class KalmanFilterTests(unittest.TestCase):
    def test_estimate_moves_toward_measurement(self):
        model = KalmanFilter1D(process_variance=0, measurement_variance=1, initial_estimate=0, initial_variance=1)
        result = model.update(10)
        self.assertAlmostEqual(result.estimate, 5.0)
        self.assertAlmostEqual(result.gain, 0.5)

    def test_variance_decreases_with_repeated_observations(self):
        model = KalmanFilter1D(process_variance=0.01, measurement_variance=1)
        estimates = model.filter([5, 5, 5, 5])
        self.assertLess(estimates[-1].variance, estimates[0].variance)

    def test_filter_reduces_error_on_noisy_signal(self):
        truth = [10.0] * 8
        measurements = [8.0, 12.0, 9.0, 11.0, 8.5, 11.5, 9.5, 10.5]
        model = KalmanFilter1D(process_variance=0.02, measurement_variance=1.0, initial_estimate=measurements[0])
        estimates = model.filter(measurements)
        raw_error = sum(abs(value - 10) for value in measurements) / len(measurements)
        self.assertLess(model.mean_absolute_error(estimates, truth), raw_error)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            KalmanFilter1D(measurement_variance=0)
        with self.assertRaises(ValueError):
            KalmanFilter1D().filter([])
        with self.assertRaises(ValueError):
            KalmanFilter1D().update(float("nan"))

    def test_metric_requires_matching_lengths(self):
        with self.assertRaises(ValueError):
            KalmanFilter1D.mean_absolute_error([], [])


if __name__ == "__main__":
    unittest.main()
