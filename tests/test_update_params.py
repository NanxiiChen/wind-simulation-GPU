"""Regression tests for changing parameters on an existing simulator."""

import unittest

import numpy as np

from stochastic_wind_simulate import create_simulator


POSITIONS = np.array([[0.0, 0.0, 20.0], [0.0, 0.0, 40.0]])
WIND_SPEEDS = np.array([25.0, 28.0])


class ThreeArgumentSpectrum:
    """Custom spectrum without support for keyword overrides."""

    def __init__(self, xp, params):
        self.params = params

    def __call__(self, freq, heights, component):
        return self.params["Us10"] / (heights * (1.0 + freq))


class UpdateParamsTests(unittest.TestCase):
    def test_numpy_recomputes_parameters_and_uses_new_grid(self):
        sim = create_simulator("numpy", N=8, w_up=2.0)
        original = sim.params
        sim.update_params(N=12, w_up=4.0, H_bar=12.0, Us10=30.0)

        self.assertEqual((sim.params.M, sim.params.T), (24, 3.0))
        self.assertAlmostEqual(sim.params.dt, 1 / 8)
        self.assertAlmostEqual(sim.params.dw, 1 / 3)
        self.assertAlmostEqual(sim.params.z_d, 11.875)
        self.assertEqual(original.N, 8)
        self.assertEqual(original.M, 16)
        self.assertEqual(sim.spectrum.params, sim.params.to_dict())

        fresh = create_simulator(
            "numpy", N=12, w_up=4.0, H_bar=12.0, Us10=30.0
        )
        actual, freqs = sim.simulate_wind(POSITIONS, WIND_SPEEDS)
        expected, expected_freqs = fresh.simulate_wind(POSITIONS, WIND_SPEEDS)
        np.testing.assert_array_equal(freqs, expected_freqs)
        np.testing.assert_allclose(actual, expected)

    def test_jax_warm_update_matches_fresh_without_resetting_rng(self):
        try:
            import jax  # noqa: F401
        except ImportError:
            self.skipTest("JAX is not installed")

        for spectrum in ("kaimal", ThreeArgumentSpectrum):
            for batch_size in (None, 3):
                with self.subTest(spectrum=spectrum, batch_size=batch_size):
                    kwargs = dict(N=8, w_up=2.0, seed=91, spectrum=spectrum)
                    sim = create_simulator("jax", Us10=25.0, **kwargs)
                    fresh = create_simulator("jax", Us10=30.0, **kwargs)
                    heights = sim._asarray(POSITIONS[:, 2])
                    freq = sim._asarray(0.25)
                    run = dict(auto_batch=False, freq_batch_size=batch_size)

                    old_psd = np.asarray(sim._spec_fn(freq, heights, "u"))
                    sim.simulate_wind(POSITIONS, WIND_SPEEDS, **run)
                    fresh.simulate_wind(POSITIONS, WIND_SPEEDS, **run)
                    rng_before = np.array(sim._key)
                    spectrum_instance = sim.spectrum
                    sim.update_params(Us10=30.0)

                    self.assertIs(sim.spectrum, spectrum_instance)
                    np.testing.assert_array_equal(
                        sim._key, rng_before
                    )
                    psd = np.asarray(sim._spec_fn(freq, heights, "u"))
                    expected_psd = np.asarray(fresh._spec_fn(freq, heights, "u"))
                    self.assertFalse(np.allclose(psd, old_psd))
                    np.testing.assert_allclose(psd, expected_psd, rtol=1e-6)
                    actual, freqs = sim.simulate_wind(POSITIONS, WIND_SPEEDS, **run)
                    expected, expected_freqs = fresh.simulate_wind(
                        POSITIONS, WIND_SPEEDS, **run
                    )
                    np.testing.assert_array_equal(freqs, expected_freqs)
                    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
