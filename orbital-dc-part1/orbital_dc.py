"""
orbital_dc.py — back-of-the-envelope physics for orbital data centers.

Companion module for "A Million Suns in Orbit — Part 1: The Math"
(Code Beyond the Earth). Every function is deliberately simple and
transparent: the goal is defensible orders of magnitude, not engineering
design. All inputs are in SI units unless the name says otherwise
(e.g. `alt_km`, `mass_t`).
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
SIGMA = 5.670374419e-8        # Stefan–Boltzmann constant [W m^-2 K^-4]
SOLAR_CONSTANT = 1361.0       # Mean total solar irradiance at 1 AU [W m^-2]
R_EARTH_KM = 6371.0           # Mean Earth radius [km] (used for shadow geometry)
R_EQ_KM = 6378.137            # Equatorial radius [km] (used with J2)
MU_KM3_S2 = 398600.4418       # Earth's gravitational parameter [km^3 s^-2]
J2 = 1.08263e-3               # Earth's oblateness coefficient
OBLIQUITY_DEG = 23.44         # Obliquity of the ecliptic [deg]
YEAR_DAYS = 365.25
SECONDS_PER_YEAR = YEAR_DAYS * 86400.0

# Molar masses [g/mol]
M_CH4, M_CO2, M_H2O = 16.04, 44.01, 18.02
M_AL, M_AL2O3 = 26.98, 101.96
AL_MASS_FRACTION_IN_AL2O3 = 2 * M_AL / M_AL2O3   # ≈ 0.529


# ---------------------------------------------------------------------------
# 1. Sunlight and eclipses
# ---------------------------------------------------------------------------
def beta_star_deg(alt_km):
    """Critical beta angle above which a circular orbit never enters Earth's shadow."""
    return np.degrees(np.arcsin(R_EARTH_KM / (R_EARTH_KM + np.asarray(alt_km, float))))


def eclipse_fraction(alt_km, beta_deg=0.0):
    """
    Fraction of a circular orbit spent in Earth's (cylindrical) shadow.

    Uses the standard closed-form result:
        f = (1/pi) * arccos( sqrt(h^2 + 2 R h) / ((R + h) cos(beta)) )   for |beta| < beta*
        f = 0                                                            otherwise
    where beta is the angle between the orbital plane and the Sun direction.
    """
    h = np.asarray(alt_km, float)
    beta = np.radians(np.asarray(beta_deg, float))
    r = R_EARTH_KM + h
    arg = np.sqrt(h**2 + 2 * R_EARTH_KM * h) / (r * np.cos(beta))
    # Where arg >= 1 the orbit is fully sunlit; clip keeps arccos well-defined.
    return np.where(arg < 1.0, np.arccos(np.clip(arg, -1.0, 1.0)) / np.pi, 0.0)


def is_sunlit(r_vec_km, sun_hat):
    """
    Cylindrical shadow test for position vectors r (…, 3) and unit Sun vector s.

    A point is in shadow only if it is on the night side (r·s < 0) AND inside the
    cylinder of radius R_earth behind the planet: |r − (r·s)s| < R.
    """
    r = np.asarray(r_vec_km, float)
    s = np.asarray(sun_hat, float)
    proj = r @ s
    perp = np.linalg.norm(r - proj[..., None] * s, axis=-1)
    return (proj > 0) | (perp > R_EARTH_KM)


def orbit_positions(alt_km, inc_deg, raan_deg, n=3600):
    """Positions [km] of n points evenly spaced along a circular orbit (ECI frame)."""
    a = R_EARTH_KM + alt_km
    i, O = np.radians(inc_deg), np.radians(raan_deg)
    u = np.linspace(0, 2 * np.pi, n, endpoint=False)      # argument of latitude
    # Unit vectors: ascending node direction and the in-plane direction 90° ahead
    p = np.array([np.cos(O), np.sin(O), 0.0])
    q = np.array([-np.sin(O) * np.cos(i), np.cos(O) * np.cos(i), np.sin(i)])
    return a * (np.cos(u)[:, None] * p + np.sin(u)[:, None] * q)


def orbit_normal(inc_deg, raan_deg):
    """Unit angular-momentum vector of an orbit with given inclination and RAAN."""
    i, O = np.radians(inc_deg), np.radians(raan_deg)
    return np.stack([np.sin(i) * np.sin(O), -np.sin(i) * np.cos(O), np.cos(i) * np.ones_like(O)], axis=-1)


def sun_vector(day_of_year):
    """Low-precision unit Sun vector in ECI (circular Earth orbit, day 0 = March equinox)."""
    lam = 2 * np.pi * np.asarray(day_of_year, float) / YEAR_DAYS
    eps = np.radians(OBLIQUITY_DEG)
    return np.stack([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)], axis=-1)


def raan_rate_deg_per_day(alt_km, inc_deg):
    """Nodal precession rate due to J2 for a circular orbit [deg/day]."""
    a = R_EQ_KM + alt_km
    n = np.sqrt(MU_KM3_S2 / a**3)                         # mean motion [rad/s]
    rate = -1.5 * n * J2 * (R_EQ_KM / a) ** 2 * np.cos(np.radians(inc_deg))
    return np.degrees(rate) * 86400.0


def sso_inclination_deg(alt_km):
    """Inclination that makes a circular orbit Sun-synchronous at this altitude."""
    a = R_EQ_KM + alt_km
    n = np.sqrt(MU_KM3_S2 / a**3)
    target = 2 * np.pi / (YEAR_DAYS * 86400.0)             # one revolution per year [rad/s]
    cos_i = -target / (1.5 * n * J2 * (R_EQ_KM / a) ** 2)
    return np.degrees(np.arccos(cos_i))


def beta_over_year(alt_km, inc_deg, raan0_deg=0.0, days=None):
    """Beta angle [deg] through a year, including J2 nodal precession."""
    days = np.arange(0, 365) if days is None else np.asarray(days, float)
    raan = raan0_deg + raan_rate_deg_per_day(alt_km, inc_deg) * days
    s = sun_vector(days)
    n = orbit_normal(inc_deg, raan)                         # vectorised over days
    return np.degrees(np.arcsin(np.sum(n * s, axis=-1)))


# ---------------------------------------------------------------------------
# 2. Power and thermal
# ---------------------------------------------------------------------------
def solar_array_area_m2(power_w, sunlit_fraction, eta_sys=0.25, irradiance=SOLAR_CONSTANT):
    """
    Array area needed to deliver an orbit-average power.

    eta_sys lumps cell efficiency, packing, pointing and degradation. Battery
    round-trip losses are ignored, so this is an optimistic lower bound.
    """
    return power_w / (irradiance * eta_sys * sunlit_fraction)


def radiator_area_m2(heat_w, temp_k, emissivity=0.9, sides=2, q_env_w_m2=0.0):
    """
    Radiator area needed to reject heat_w at temperature temp_k.

    q_env_w_m2 is the absorbed environmental load (sunlight, Earth IR, albedo)
    per radiating face; it reduces the net heat each face can dump.
    """
    net_per_face = emissivity * SIGMA * np.asarray(temp_k, float) ** 4 - q_env_w_m2
    net_per_face = np.where(net_per_face > 0, net_per_face, np.nan)  # cannot reject heat
    return heat_w / (sides * net_per_face)


def radiator_temperature_k(heat_w, area_m2, emissivity=0.9, sides=2, q_env_w_m2=0.0):
    """Minimum radiator temperature needed to reject heat_w from area_m2."""
    flux_per_face = heat_w / (sides * area_m2) + q_env_w_m2
    return (flux_per_face / (emissivity * SIGMA)) ** 0.25


# ---------------------------------------------------------------------------
# 3. Re-entry and alumina
# ---------------------------------------------------------------------------
def reentries_per_year(n_sats, lifetime_yr):
    """Steady-state replacement rate: every satellite comes down once per lifetime."""
    return np.asarray(n_sats, float) / lifetime_yr


def alumina_t_per_year(n_sats, mass_t, lifetime_yr, alumina_frac=0.12):
    """
    Aluminium oxide injected into the upper atmosphere per year [t/yr].

    alumina_frac = alumina mass / satellite mass. Ferreira et al. (2024, GRL)
    find ~30 kg Al2O3 from a 250 kg satellite that is ~30% aluminium → 0.12.
    """
    return reentries_per_year(n_sats, lifetime_yr) * mass_t * alumina_frac


def aluminium_in_alumina_t(alumina_t):
    """Mass of aluminium contained in a given mass of Al2O3."""
    return np.asarray(alumina_t, float) * AL_MASS_FRACTION_IN_AL2O3


def meteoric_aluminium_t_per_year(influx_t_per_day=40.0, al_frac=0.012):
    """Natural aluminium delivered by ablating meteoroids [t/yr]."""
    return influx_t_per_day * YEAR_DAYS * al_frac


# ---------------------------------------------------------------------------
# 4. Launch emissions and carbon payback
# ---------------------------------------------------------------------------
def methalox_exhaust_t(propellant_t, of_ratio=3.6):
    """
    Ideal combustion products of CH4 + 2 O2 → CO2 + 2 H2O for a propellant load.

    of_ratio is the oxidiser-to-fuel mass ratio (an assumption, ~3.6 for Raptor).
    Returns (CH4 burned, CO2, H2O) in tonnes. Ignores soot, CO and unburned CH4.
    """
    ch4 = propellant_t / (1 + of_ratio)
    co2 = ch4 * M_CO2 / M_CH4
    h2o = ch4 * 2 * M_H2O / M_CH4
    return ch4, co2, h2o


def launches_per_year(mass_to_orbit_t_per_yr, payload_t=100.0):
    return np.asarray(mass_to_orbit_t_per_yr, float) / payload_t


def ground_co2_t_per_year(power_w, grid_kg_per_kwh, pue=1.2):
    """Annual operational CO2 of a ground data center delivering the same IT power."""
    kwh = power_w / 1000.0 * 8760.0 * pue
    return kwh * np.asarray(grid_kg_per_kwh, float) / 1000.0


def carbon_payback_years(sat_mass_t, kw_per_t, launch_co2_per_t, grid_kg_per_kwh,
                         manufacturing_co2_per_t=0.0, pue=1.2):
    """
    Years until a satellite's up-front CO2 (launch + extra manufacturing) is
    'repaid' by not running the same compute on the ground grid.
    """
    upfront = sat_mass_t * (launch_co2_per_t + manufacturing_co2_per_t)
    yearly_saving = ground_co2_t_per_year(sat_mass_t * kw_per_t * 1000.0, grid_kg_per_kwh, pue)
    return upfront / yearly_saving


def breakeven_grid_intensity(lifetime_yr, kw_per_t, launch_co2_per_t,
                             manufacturing_co2_per_t=0.0, pue=1.2):
    """Grid intensity [kg/kWh] below which a satellite never pays back within its lifetime."""
    upfront_kg = (launch_co2_per_t + manufacturing_co2_per_t) * 1000.0
    kwh = kw_per_t * 8760.0 * pue * lifetime_yr
    return upfront_kg / kwh


# ---------------------------------------------------------------------------
# 5. Deployment timeline (FCC milestones, Nov 2026 authorisation)
# ---------------------------------------------------------------------------
MILESTONES = {2027.0: 0.0, 2035.9: 0.10, 2038.9: 0.50, 2040.9: 1.00}


def deployed_fraction(year):
    """Linear interpolation between FCC milestone fractions (0 before 2027, 1 after 2040)."""
    years, fracs = zip(*sorted(MILESTONES.items()))
    return np.interp(year, years, fracs, left=0.0, right=1.0)
