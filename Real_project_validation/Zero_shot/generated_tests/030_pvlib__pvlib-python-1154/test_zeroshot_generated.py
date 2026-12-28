import numpy as np
import pytest
from numpy.testing import assert_allclose

from pvlib import irradiance


def test_reindl_ghi_zero_returns_zero():
    """reindl() should return 0 sky diffuse when GHI is zero, not NaN/Inf."""
    surface_tilt = 40
    surface_azimuth = 180
    dhi = 0.0
    dni = 0.0
    ghi = 0.0
    dni_extra = 1367.0
    zenith = 60.0
    azimuth = 180.0

    result = irradiance.reindl(
        surface_tilt, surface_azimuth, dhi, dni, ghi,
        dni_extra, zenith, azimuth
    )

    assert np.isfinite(result), f"Expected finite result, got {result}"
    assert_allclose(result, 0.0, atol=1e-6)


def test_reindl_ghi_zero_array_returns_zero():
    """Array input with GHI=0 should produce finite zeros, not NaN/Inf."""
    surface_tilt = np.array([0.0, 40.0, 90.0])
    surface_azimuth = np.array([180.0, 180.0, 180.0])
    dhi = np.zeros(3)
    dni = np.zeros(3)
    ghi = np.zeros(3)
    dni_extra = np.full(3, 1367.0)
    zenith = np.array([60.0, 60.0, 60.0])
    azimuth = np.array([180.0, 180.0, 180.0])

    result = irradiance.reindl(
        surface_tilt, surface_azimuth, dhi, dni, ghi,
        dni_extra, zenith, azimuth
    )

    assert np.all(np.isfinite(result)), f"Expected finite results, got {result}"
    assert_allclose(result, np.zeros(3), atol=1e-6)


def test_reindl_mixed_ghi_zero_and_nonzero():
    """Mixed array: GHI=0 entries should be 0, others finite and correct."""
    surface_tilt = np.array([40.0, 40.0])
    surface_azimuth = np.array([180.0, 180.0])
    dhi = np.array([0.0, 100.0])
    dni = np.array([0.0, 500.0])
    ghi = np.array([0.0, 600.0])
    dni_extra = np.array([1367.0, 1367.0])
    zenith = np.array([60.0, 60.0])
    azimuth = np.array([180.0, 180.0])

    result = irradiance.reindl(
        surface_tilt, surface_azimuth, dhi, dni, ghi,
        dni_extra, zenith, azimuth
    )

    assert np.all(np.isfinite(result)), f"Expected finite results, got {result}"
    assert_allclose(result[0], 0.0, atol=1e-6)
    assert result[1] > 0