"""Horizons, curvature, stress-energy, energy conditions (items 1, 2, 5, 9)."""

import math

import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

import blackpy as bp
from blackpy import geometry as geo
from blackpy.geometry.symbolic import line_element_tensors
from blackpy.metric import StaticSpherical


def test_schwarzschild_horizon(schwarzschild):
    res = geo.horizons(schwarzschild)
    assert not res.horizonless and len(res.horizons) == 1
    assert math.isclose(res.event_horizon, 2.0, rel_tol=1e-14)
    assert res.horizons[0].kind == "event" and res.cosmological_horizon is None


@pytest.mark.parametrize("q", [0.1, 0.5, 0.9, 0.999, 0.999999])
def test_rn_two_horizons(rn, q):
    """Validation items 2 and 9: r_pm = 1 +- sqrt(1 - Q^2)."""
    res = geo.horizons(rn, Q=q)
    root = math.sqrt(1 - q**2)
    assert [h.kind for h in res.horizons] == ["inner", "event"]
    # The horizon position is ill-conditioned near extremality (dr ~ eps / sqrt(1 - Q^2)).
    tol = 1e-13 / root
    assert math.isclose(res.horizons[0].radius, 1 - root, rel_tol=tol)
    assert math.isclose(res.event_horizon, 1 + root, rel_tol=tol)
    assert all(h.f_vanishes for h in res.horizons)


def test_rn_extremal_and_horizonless(rn):
    """Validation item 9: degenerate horizon and naked singularity are handled, not errors."""
    ext = geo.horizons(rn, Q=1.0)
    assert len(ext.horizons) == 1 and ext.horizons[0].kind == "extremal"
    assert math.isclose(ext.event_horizon, 1.0, rel_tol=1e-9) and ext.horizons[0].degenerate
    naked = geo.horizons(rn, Q=1.1)
    assert naked.horizonless and naked.event_horizon is None and naked.horizons == ()
    assert "horizonless" in naked.message
    assert np.isnan(geo.event_horizon(rn, Q=1.1))


def test_event_horizon_vectorised(rn):
    # The grid avoids Q = 1 exactly, where the horizon position is ill-conditioned.
    q = jnp.concatenate([jnp.linspace(0.0, 0.99, 23), jnp.array([1.01, 1.2])])
    out = np.asarray(geo.event_horizon(rn, Q=q))
    expected = np.where(q < 1.0, 1 + np.sqrt(np.clip(1 - np.asarray(q) ** 2, 0, None)), np.nan)
    np.testing.assert_allclose(out, expected, rtol=1e-9, equal_nan=True)


def test_sds_event_and_cosmological_horizon(sds):
    """The outermost root of g is the cosmological horizon, not the event horizon."""
    lam = 0.01
    res = geo.horizons(sds, Lambda=lam)
    assert [h.kind for h in res.horizons] == ["event", "cosmological"]
    for radius in res.radii:
        assert abs(1 - 2 / radius - lam * radius**2 / 3) < 1e-13
    assert res.event_horizon < res.cosmological_horizon
    assert math.isclose(float(geo.cosmological_horizon(sds, Lambda=lam)), res.cosmological_horizon)


def test_pure_de_sitter_is_horizonless_with_cosmological_horizon():
    ds = StaticSpherical(lambda r, Lambda=0.03: 1 - Lambda * r**2 / 3, name="de Sitter")
    res = geo.horizons(ds)
    assert res.horizonless and math.isclose(res.cosmological_horizon, 10.0, rel_tol=1e-13)


def test_root_of_g_without_root_of_f_is_not_a_horizon():
    """Wormhole-like throat: g vanishes, f does not."""
    wh = StaticSpherical(lambda r: 1.0 + 0.0 * r, g=lambda r: 1 - 2 / r, name="throat")
    res = geo.horizons(wh)
    assert res.horizonless and res.horizons[0].kind == "not a horizon"
    assert not res.horizons[0].f_vanishes and res.radii == ()


def _exact_extremal_configuration(name):
    """Solve g = g' = 0 exactly with sympy: (critical parameter, extremal radius)."""
    metric = bp.metric.CATALOGUE[name]()
    s = metric.symbolic
    (par,) = s.params
    if name == "Bardeen":
        # g' = 0  <=>  r^2 = 2 q^2 ; substitute into g = 0 and solve for q.
        r_of_par = sp.sqrt(2) * par
    else:
        # Hayward: g' = 0  <=>  r^3 = 4 l^2.
        r_of_par = (4 * par**2) ** sp.Rational(1, 3)
    positive = sp.Symbol("x", positive=True)
    g_prime = sp.diff(s.g, s.r).subs(s.r, r_of_par).subs(par, positive)
    assert sp.simplify(g_prime) == 0
    solutions = sp.solve(sp.simplify(s.g.subs(s.r, r_of_par).subs(par, positive)), positive)
    assert len(solutions) == 1
    critical = solutions[0]
    return critical, sp.simplify(r_of_par.subs(par, critical))


@pytest.mark.parametrize("name,par", [("Bardeen", "q"), ("Hayward", "l")])
def test_regular_black_holes_lose_horizon_at_exact_critical_value(name, par):
    """Extremal condition g = g' = 0, derived exactly, against the root finder (1e-10)."""
    critical_exact, r_ext_exact = _exact_extremal_configuration(name)
    assert sp.simplify(critical_exact - 4 / (3 * sp.sqrt(3))) == 0
    expected_radius = {"Bardeen": 4 * sp.sqrt(6) / 9, "Hayward": sp.Rational(4, 3)}[name]
    assert sp.simplify(r_ext_exact - expected_radius) == 0
    critical, r_ext = float(critical_exact), float(r_ext_exact)

    metric = bp.metric.CATALOGUE[name]()
    # At the critical value: one extremal (double) horizon at the exact radius.
    result = geo.horizons(metric, **{par: critical})
    assert [hz.kind for hz in result.horizons] == ["extremal"]
    assert math.isclose(result.event_horizon, r_ext, rel_tol=1e-10)

    # Bisect on "an event horizon exists" with a tight double-root tolerance.
    def has_horizon(value):
        r_h = geo.event_horizon(metric, degenerate_atol=1e-14, **{par: value})
        return bool(np.isfinite(r_h))

    lo, hi = 0.9 * critical, 1.1 * critical
    assert has_horizon(lo) and not has_horizon(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if has_horizon(mid) else (lo, mid)
    assert abs(0.5 * (lo + hi) - critical) < 1e-10
    # Just below: two distinct horizons; just above: horizonless.
    assert len(geo.horizons(metric, **{par: critical * (1 - 1e-6)}).horizons) == 2
    assert geo.horizons(metric, **{par: critical * (1 + 1e-6)}).horizonless


def test_closed_form_curvature_matches_full_tensor_computation():
    """The closed forms used numerically equal the textbook tensor definitions for
    arbitrary f(r), g(r), h(r)."""
    r = sp.Symbol("r", positive=True)
    f, g, h = (sp.Function(n)(r) for n in "fgh")
    out = line_element_tensors(f, g, h, r)
    f1, f2, g1, h1, h2 = (
        sp.diff(f, r),
        sp.diff(f, r, 2),
        sp.diff(g, r),
        sp.diff(h, r),
        sp.diff(h, r, 2),
    )
    e1 = g * (f2 / (2 * f) - f1**2 / (4 * f**2)) + g1 * f1 / (4 * f)
    e2 = g * f1 * h1 / (4 * f * h)
    e3 = g * (h2 / (2 * h) - h1**2 / (4 * h**2)) + g1 * h1 / (4 * h)
    e4 = 1 / h - g * h1**2 / (4 * h**2)
    ein = out["einstein_mixed"]
    assert sp.simplify(ein[0, 0] - (2 * e3 - e4)) == 0
    assert sp.simplify(ein[1, 1] - (2 * e2 - e4)) == 0
    assert sp.simplify(ein[2, 2] - (e1 + e2 + e3)) == 0
    assert sp.simplify(ein[3, 3] - ein[2, 2]) == 0
    assert all(ein[i, j] == 0 for i in range(4) for j in range(4) if i != j)
    assert sp.simplify(out["kretschmann"] - (4 * e1**2 + 8 * e2**2 + 8 * e3**2 + 4 * e4**2)) == 0
    assert sp.simplify(out["ricci_scalar"] - (-2 * e1 - 4 * e2 - 4 * e3 + 2 * e4)) == 0


def test_schwarzschild_is_vacuum(schwarzschild):
    """Validation item 5: zero effective stress-energy, symbolically and numerically."""
    assert geo.is_vacuum_symbolic(schwarzschild)
    assert all(v == 0 for v in geo.stress_energy_symbolic(schwarzschild).values())
    r = jnp.geomspace(2.1, 100.0, 30)
    for comp in geo.stress_energy(schwarzschild, r):
        assert np.max(np.abs(np.asarray(comp)) * np.asarray(r) ** 2) < 1e-14
    r_sym = schwarzschild.symbolic.r
    assert sp.simplify(geo.kretschmann_symbolic(schwarzschild) - 48 / r_sym**6) == 0
    np.testing.assert_allclose(geo.kretschmann(schwarzschild, r), 48 / r**6, rtol=1e-12)
    assert geo.ricci_scalar_symbolic(schwarzschild) == 0


def test_rn_stress_energy_is_coulomb_field(rn):
    """Validation item 5: rho = -p_r = p_t = Q^2 / (8 pi r^4), with
    rho = -T^t_t and G^mu_nu = 8 pi T^mu_nu."""
    sym = rn.symbolic
    (q,) = sym.params
    expected = q**2 / (8 * sp.pi * sym.r**4)
    se = geo.stress_energy_symbolic(rn)
    assert sp.simplify(se["rho"] - expected) == 0
    assert sp.simplify(se["p_r"] + expected) == 0
    assert sp.simplify(se["p_t"] - expected) == 0
    r = jnp.geomspace(2.0, 50.0, 20)
    num = geo.stress_energy(rn, r, Q=0.8)
    exact = 0.64 / (8 * np.pi * np.asarray(r) ** 4)
    np.testing.assert_allclose(num.rho, exact, rtol=1e-10)
    np.testing.assert_allclose(num.p_r, -exact, rtol=1e-10)
    np.testing.assert_allclose(num.p_t, exact, rtol=1e-10)
    # Kretschmann of RN: 48/r^6 - 96 Q^2/r^7 + 56 Q^4/r^8 (M = 1).
    k_exact = 48 / r**6 - 96 * 0.64 / r**7 + 56 * 0.64**2 / r**8
    np.testing.assert_allclose(geo.kretschmann(rn, r, Q=0.8), k_exact, rtol=1e-10)


def test_numeric_stress_energy_for_callable_metric_matches_symbolic(hayward):
    numeric_only = StaticSpherical(lambda r, l=0.5: 1 - 2 * r**2 / (r**3 + 2 * l**2))
    r = jnp.geomspace(2.0, 30.0, 12)
    sym = hayward.symbolic
    se = geo.stress_energy_symbolic(hayward)
    num = geo.stress_energy(numeric_only, r)
    for key, got in zip(("rho", "p_r", "p_t"), num, strict=True):
        fn = sp.lambdify(sym.r, se[key].subs(sym.params[0], 0.5), "numpy")
        np.testing.assert_allclose(got, fn(np.asarray(r)), rtol=1e-9, atol=1e-16)


def test_energy_conditions(schwarzschild, rn, sds, hayward):
    assert all(geo.energy_conditions(schwarzschild).holds(c) for c in ("NEC", "WEC", "SEC", "DEC"))
    assert all(geo.energy_conditions(rn, Q=0.9).holds(c) for c in ("NEC", "WEC", "SEC", "DEC"))
    # Positive cosmological constant: rho = -p = Lambda / 8 pi violates only the SEC.
    ec = geo.energy_conditions(sds, Lambda=0.01)
    assert ec.holds("NEC") and ec.holds("WEC") and ec.holds("DEC") and not ec.holds("SEC")
    assert ec.r[-1] < geo.horizons(sds, Lambda=0.01).cosmological_horizon
    # Hayward: p_t / rho = 2 (r^3 - l^2) / (r^3 + 2 l^2) > 1 for r^3 > 4 l^2: DEC fails there.
    ec = geo.energy_conditions(hayward, l=0.5)
    assert ec.holds("WEC") and not ec.holds("DEC")
    assert np.all(ec.violated("DEC") ** 3 > 4 * 0.25 * (1 - 1e-9))
    assert "VIOLATED" in ec.summary() and len(ec.violation_intervals("DEC")) == 1


def test_phantom_like_metric_violates_nec():
    """f = 1 - 2/r - a/r^2 with a > 0 is RN with Q^2 -> -a: negative energy density."""
    m = StaticSpherical(lambda r, a=0.5: 1 - 2 / r - a / r**2)
    ec = geo.energy_conditions(m)
    assert not ec.holds("WEC") and not ec.holds("DEC")
    assert ec.violation_intervals("WEC")[0][0] == ec.r[0]


def test_report_runs_for_symbolic_and_numeric(rn):
    text = geo.report(rn, Q=0.5)
    assert "event horizon" in text and "rho = Q**2/(8*pi*r**4)" in text
    numeric = StaticSpherical(lambda r: 1 - 2 / r)
    assert "Symbolic checks skipped" in geo.report(numeric)


# ----------------------------------------------------------------------------- extremal values


def test_extremal_parameter_reissner_nordstrom(rn):
    res = geo.extremal_parameter(rn, "Q", bracket=(0.0, 2.0))
    assert float(res.value) == pytest.approx(1.0, abs=1e-13)
    assert float(res.radius) == pytest.approx(1.0, abs=1e-7)
    assert int(res.n_found) == 1 and res.theta_independent is None
    # General (rotating) path against the static one.
    general = geo.extremal_parameter(rn.as_axisymmetric(), "Q", bracket=(0.0, 2.0))
    assert float(general.value) == pytest.approx(float(res.value), abs=1e-13)
    assert bool(general.theta_independent)
    # No extremal configuration in the bracket: NaN, not an error.
    none = geo.extremal_parameter(rn, "Q", bracket=(1.2, 2.0))
    assert np.isnan(float(none.value)) and int(none.n_found) == 0


def test_extremal_parameter_regular_black_holes(bardeen, hayward):
    # Closed forms of theory section 2: q_c = l_c = 4/(3 sqrt 3).
    q_c = 4.0 / (3.0 * math.sqrt(3.0))
    b = geo.extremal_parameter(bardeen, "q", bracket=(0.0, 1.5))
    h = geo.extremal_parameter(hayward, "l", bracket=(0.0, 1.5))
    assert float(b.value) == pytest.approx(q_c, abs=1e-12)
    assert float(b.radius) == pytest.approx(4.0 * math.sqrt(6.0) / 9.0, abs=1e-7)
    assert float(h.value) == pytest.approx(q_c, abs=1e-12)
    assert float(h.radius) == pytest.approx(4.0 / 3.0, abs=1e-7)


def test_extremal_parameter_nariai_limit(sds):
    # g = g' = 0 for g = 1 - 2/r - Lambda r^2/3 gives Lambda = 1/9, r = 3 (theory 2.1).
    res = geo.extremal_parameter(sds, "Lambda", bracket=(0.0, 0.5), kind="nariai")
    assert float(res.value) == pytest.approx(1.0 / 9.0, abs=1e-13)
    assert float(res.radius) == pytest.approx(3.0, abs=1e-7)
    # The double root is a maximum of g: there is no black hole extremality.
    bh = geo.extremal_parameter(sds, "Lambda", bracket=(0.0, 0.5), kind="black_hole")
    assert np.isnan(float(bh.value)) and int(bh.n_found) == 0


def test_extremal_parameter_refusals(rn):
    with pytest.raises(ValueError, match="no parameter 'q'"):
        geo.extremal_parameter(rn, "q", bracket=(0.0, 2.0))
    with pytest.raises(ValueError, match="do not pass it"):
        geo.extremal_parameter(rn, "Q", bracket=(0.0, 2.0), Q=0.5)
    with pytest.raises(ValueError, match="kind must be"):
        geo.extremal_parameter(rn, "Q", bracket=(0.0, 2.0), kind="extremal")
    with pytest.raises(ValueError, match="low < high"):
        geo.extremal_parameter(rn, "Q", bracket=(2.0, 0.0))
    with pytest.raises(ValueError, match="leaves the bounds"):
        geo.extremal_parameter(rn, "Q", bracket=(-1.0, 2.0))


def test_symbolic_source_with_special_functions_is_short_and_exact():
    """f contains erfc, whose contributions cancel in the source (minutes before 1.0.0)."""
    r, v2, vc = sp.symbols("r v2 vc", real=True)
    f = (
        1
        - 2 / r
        + v2
        * (
            sp.exp(-vc * r**2 / 2) / r**2
            - sp.sqrt(sp.pi * vc / 2) * sp.erfc(r * sp.sqrt(vc / 2)) / r
        )
    )
    metric = bp.StaticSpherical.from_sympy(f, parameters={"v2": 0.0, "vc": 0.0})
    source = geo.stress_energy_symbolic(metric)
    rho = v2 * sp.exp(-vc * r**2 / 2) / (8 * sp.pi * r**4)
    assert sp.simplify(source["rho"] - rho) == 0 and source["rho"].count_ops() < 20
    assert sp.simplify(source["p_r"] + rho) == 0
    assert sp.simplify(source["p_t"] - rho * (1 + vc * r**2 / 2)) == 0
    numeric = geo.stress_energy(metric, 3.0, v2=0.5, vc=0.1)
    values = {metric.symbolic.r: 3.0, v2: 0.5, vc: 0.1}
    for key, value in zip(("rho", "p_r", "p_t"), numeric, strict=True):
        assert float(source[key].subs(values)) == pytest.approx(float(value), rel=1e-10)
    # DEC is violated at every radius (p_t > rho), but the source falls off as exp(-r^2):
    # the report must say where round-off hides it instead of implying that DEC holds.
    ec = geo.energy_conditions(metric, v2=0.5, vc=0.1)
    outer = ec.r > 25.0
    assert ec.below_tolerance[outer].all() and not ec.below_tolerance[ec.r < 15.0].any()
    assert not ec.holds("DEC") and "NOT TESTED for r in" in ec.summary()
    rotating = geo.effective_source(
        bp.metric.rotating_from_static(metric), theta=[1.0], a=0.3, v2=0.5, vc=0.1
    )
    assert rotating.fraction("vacuum") > 0.0 and "NOT TESTED at" in rotating.summary()


def test_static_symbolic_tensors_agree_with_the_direct_computation(rn, bardeen):
    for metric in (rn, bardeen):
        s = metric.symbolic
        direct = line_element_tensors(s.f, s.g, s.h, s.r)
        assert sp.simplify(geo.kretschmann_symbolic(metric) - direct["kretschmann"]) == 0
        assert sp.simplify(geo.ricci_scalar_symbolic(metric) - direct["ricci_scalar"]) == 0
        difference = geo.einstein_tensor_symbolic(metric) - direct["einstein_mixed"]
        assert difference.applyfunc(sp.simplify) == sp.zeros(4, 4)
