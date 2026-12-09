"""Sanity tests for orbital_dc.py. Run with: pytest -q"""

import numpy as np
import pytest

import orbital_dc as odc


def test_eclipse_fraction_beta_zero_matches_simple_formula():
    # At beta = 0 the closed form reduces to asin(R/(R+h)) / pi
    h = 600.0
    expected = np.arcsin(odc.R_EARTH_KM / (odc.R_EARTH_KM + h)) / np.pi
    assert odc.eclipse_fraction(h, 0.0) == pytest.approx(expected, rel=1e-9)


def test_no_eclipse_above_beta_star():
    h = 600.0
    assert odc.eclipse_fraction(h, odc.beta_star_deg(h) + 0.1) == 0.0


@pytest.mark.parametrize("beta", [0.0, 30.0, 55.0])
def test_numerical_shadow_agrees_with_closed_form(beta):
    # Polar orbit with RAAN 90° lies in the y–z plane; its normal is +x.
    h, inc, raan = 600.0, 90.0, 90.0
    pos = odc.orbit_positions(h, inc, raan, n=20000)
    normal = odc.orbit_normal(inc, raan)
    # Sun direction tilted by beta out of the orbital plane
    b = np.radians(beta)
    s = np.cos(b) * np.array([0.0, 0.0, 1.0]) + np.sin(b) * normal
    shadow = 1 - odc.is_sunlit(pos, s).mean()
    assert shadow == pytest.approx(float(odc.eclipse_fraction(h, beta)), abs=2e-3)


def test_sso_inclination_is_retrograde_and_reasonable():
    i = odc.sso_inclination_deg(600.0)
    assert 97.0 < i < 98.5


def test_radiator_area_and_temperature_are_inverse():
    q, T = 120e3, 330.0
    area = odc.radiator_area_m2(q, T)
    assert odc.radiator_temperature_k(q, area) == pytest.approx(T, rel=1e-9)


def test_one_megawatt_radiator_at_300k():
    # Two-sided, emissivity 0.9, no environment: ~1,200 m² per MW
    assert odc.radiator_area_m2(1e6, 300.0) == pytest.approx(1209, rel=0.01)


def test_ferreira_reference_case():
    # One 250 kg satellite → ~30 kg alumina
    assert odc.alumina_t_per_year(1, 0.25, 1.0) == pytest.approx(0.030, rel=1e-6)


def test_methalox_stoichiometry():
    ch4, co2, h2o = odc.methalox_exhaust_t(460.0, of_ratio=3.6)
    assert ch4 == pytest.approx(100.0)
    assert co2 == pytest.approx(100.0 * 44.01 / 16.04)
    assert h2o == pytest.approx(100.0 * 2 * 18.02 / 16.04)


def test_payback_and_breakeven_are_consistent():
    # At the break-even intensity, payback equals the lifetime
    L, kwpt, launch = 5.0, 70.0, 29.0
    g = odc.breakeven_grid_intensity(L, kwpt, launch)
    assert odc.carbon_payback_years(1.0, kwpt, launch, g) == pytest.approx(L, rel=1e-9)


def test_deployment_milestones():
    assert odc.deployed_fraction(2026.0) == 0.0
    assert odc.deployed_fraction(2035.9) == pytest.approx(0.10)
    assert odc.deployed_fraction(2045.0) == 1.0
