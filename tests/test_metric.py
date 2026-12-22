"""Metric construction, parameters, and autodiff vs symbolic derivatives (items 3, 4)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

import blackpy as bp
from blackpy._numerics import derivative
from blackpy.errors import SymbolicUnavailableError
from blackpy.metric import CATALOGUE, Parameter, StaticSpherical

EXTRA = {
    "ReissnerNordstrom": {"Q": 0.7},
    "SchwarzschildDeSitter": {"Lambda": 3e-4},
    "Bardeen": {"q": 0.5},
    "Hayward": {"l": 0.6},
    "Schwarzschild": {},
    "GMGHS": {"Q": 0.8},  # added in v0.3
    "SimpsonVisser": {"ell": 1.2},  # added in v0.3
}


def test_callable_constructor_infers_parameters():
    m = StaticSpherical(lambda r, alpha, beta=0.5: 1 - 2 / r + alpha / r**2 + beta / r**3)
    assert m.param_names == ("alpha", "beta")
    assert m.parameters[0].default is None and m.parameters[1].default == 0.5
    assert not m.is_symbolic and m.g_equals_f and m.h_is_r_squared
    assert np.isclose(m.f(2.0, alpha=1.0), 1 - 1 + 0.25 + 0.5 / 8)
    with pytest.raises(TypeError, match="no default"):
        m.f(2.0)
    with pytest.raises(TypeError, match="no parameter"):
        m.f(2.0, alpha=1.0, gamma=3.0)


def test_parameter_bounds_are_enforced():
    m = StaticSpherical(
        lambda r, a: 1 - 2 / r + a / r**2, parameters=[Parameter("a", 0.0, (0.0, 1.0))]
    )
    with pytest.raises(ValueError, match="must lie in"):
        m.f(3.0, a=1.5)
    with pytest.raises(ValueError):
        Parameter("a", 2.0, (0.0, 1.0))
    with pytest.raises(ValueError):
        StaticSpherical(lambda r, a: 1 - 2 / r, r_range=(0.0, 10.0))


def test_from_sympy_general_f_g_h():
    r, a = sp.symbols("r a", positive=True)
    m = StaticSpherical.from_sympy(
        1 - 2 / r, g=(1 - 2 / r) * (1 - a / r), h=r**2 + a**2, parameters={"a": 0.1}
    )
    assert m.is_symbolic and not m.g_equals_f and not m.h_is_r_squared
    assert np.isclose(m.g(4.0), 0.5 * (1 - 0.1 / 4))
    assert np.isclose(m.h(4.0, a=0.3), 16.09)
    assert "dt^2" in m.latex()
    with pytest.raises(ValueError, match="not listed"):
        StaticSpherical.from_sympy(1 - 2 / r + a / r**2, parameters=())


def _smeared_mass_callable(r, ell=0.5):
    return 1 - 2 * jax.scipy.special.erf(r / ell) / r


def test_from_sympy_erf_and_erfc_match_jax_callables():
    """sympy 1.14 binds erf/erfc to math.erf under modules="jax"; from_sympy maps them."""
    r, ell = sp.symbols("r ell", positive=True)
    for expr in (1 - 2 * sp.erf(r / ell) / r, 1 - 2 / r + 2 * sp.erfc(r / ell) / r):
        symbolic = StaticSpherical.from_sympy(expr, parameters={"ell": 0.5})
        numeric = StaticSpherical(_smeared_mass_callable)
        p = jnp.array([0.5])
        f_sym = functools.partial(symbolic.f_array, p=p)
        f_num = functools.partial(numeric.f_array, p=p)
        for x in (1.0, 2.5, 7.0):
            assert np.isclose(f_sym(x), f_num(x), rtol=1e-14)
            d_sym = jax.jit(derivative(f_sym))(x)
            assert np.isclose(d_sym, derivative(f_num)(x), rtol=1e-13)
        # Known limit: ell -> 0 is Schwarzschild (horizon at 2M, ISCO at 6M).
        assert np.isclose(bp.geometry.event_horizon(symbolic, ell=0.05), 2.0, rtol=1e-10)
        assert np.isclose(bp.orbits.isco(symbolic, ell=0.05), 6.0, rtol=1e-8)


@pytest.mark.parametrize(
    "expr",
    [
        lambda x: sp.erf(x),
        lambda x: sp.erfc(x),
        lambda x: sp.erfinv(x / 4),
        lambda x: sp.erfcinv(x / 4),
        lambda x: sp.erf2(x / 2, x),
        lambda x: sp.gamma(x),
        lambda x: sp.beta(x, 2),
        lambda x: sp.digamma(x),
        lambda x: sp.polygamma(1, x),
        lambda x: sp.Ei(x),
    ],
)
def test_from_sympy_special_functions_value_and_derivative(expr):
    r = sp.Symbol("r", positive=True)
    e = expr(r)
    m = StaticSpherical.from_sympy(1 - 2 / r + e / r**2)
    p = jnp.zeros(0)

    def exact(expression, x):
        # sympy cannot evalf these two; use their definitions (sympy docs).
        expression = expression.replace(sp.erfcinv, lambda z: sp.erfinv(1 - z))
        expression = expression.replace(sp.erf2, lambda a, b: sp.erf(b) - sp.erf(a))
        value = complex(expression.subs(r, x).evalf(30))
        assert abs(value.imag) < 1e-20  # mpmath may leave a zero imaginary part
        return value.real

    for x in (0.7, 1.3, 2.9):
        exact_f = exact(1 - 2 / r + e / r**2, x)
        exact_d = exact(sp.diff(1 - 2 / r + e / r**2, r), x)
        assert np.isclose(jax.jit(m.f_array)(x, p), exact_f, rtol=1e-12)
        assert np.isclose(derivative(lambda y: m.f_array(y, p))(x), exact_d, rtol=1e-11)


def test_erfcinv_fallback_without_jax_erfcinv(monkeypatch):
    """JAX releases without jax.scipy.special.erfcinv (e.g. 0.10.x) must still import."""
    import importlib

    import jax.scipy.special as jsp_special

    import blackpy.metric._sympy_jax as sympy_jax

    if hasattr(jsp_special, "erfcinv"):
        monkeypatch.delattr(jsp_special, "erfcinv")
    try:
        reloaded = importlib.reload(sympy_jax)
        assert reloaded._erfcinv is reloaded._erfcinv_from_ndtri
        assert reloaded.JAX_SPECIAL_FUNCTIONS["erfcinv"] is reloaded._erfcinv_from_ndtri
        r = sp.Symbol("r", positive=True)
        fn = reloaded.lambdify_jax([r], sp.erfcinv(r / 4), label="f")
        # sympy cannot evalf erfcinv: use erfcinv(z) = erfinv(1 - z) (sympy docs).
        exact_expr = sp.erfinv(1 - r / 4)
        for x in (1e-6, 0.7, 1.3, 2.9, 7.9):
            exact = float(exact_expr.subs(r, sp.Rational(x)).evalf(30))
            assert np.isclose(jax.jit(fn)(x), exact, rtol=1e-12)
            d_exact = float(sp.diff(exact_expr, r).subs(r, sp.Rational(x)).evalf(30))
            assert np.isclose(derivative(fn)(x), d_exact, rtol=1e-11)
    finally:
        monkeypatch.undo()
        importlib.reload(sympy_jax)


def test_exponential_integral_fallback_for_broken_jax_expi(monkeypatch):
    """expi of JAX 0.4.30 and 0.6.2 raises AttributeError for every argument."""
    import jax.scipy.special as jsp_special

    from blackpy.metric._sympy_jax import _ei, _ei_fallback

    x = np.array([-600.0, -30.0, -3.0, -1.001, -0.999, -0.2, 1e-8, 0.7, 2.9, 39.9, 40.1, 600.0])
    # Reference: sympy's 30-digit evaluation (scipy's expi is off by 3e-14 near x = 40).
    exact = np.array([float(sp.Ei(sp.Float(float(v), 30)).evalf(30)) for v in x])
    np.testing.assert_allclose(jax.jit(_ei_fallback)(x), exact, rtol=5e-15)
    np.testing.assert_allclose(jax.vmap(derivative(_ei_fallback))(x), np.exp(x) / x, rtol=1e-14)
    second = np.exp(x) / x * (1 - 1 / x)
    np.testing.assert_allclose(jax.vmap(derivative(_ei_fallback, 2))(x), second, rtol=1e-13)

    def broken(x):
        raise AttributeError("'float' object has no attribute 'dtype'")

    monkeypatch.setattr(jsp_special, "expi", broken)
    assert float(jax.jit(_ei)(0.7)) == pytest.approx(exact[7], rel=1e-14)


def test_from_sympy_refuses_functions_without_jax_implementation():
    r = sp.Symbol("r", positive=True)
    for bad in (sp.besselj(0, r), sp.loggamma(r)):
        with pytest.raises(ValueError, match="cannot convert"):
            StaticSpherical.from_sympy(1 - 2 / r + bad / r**3)


def test_symbolic_unavailable_for_callable_metric():
    m = StaticSpherical(lambda r: 1 - 2 / r)
    with pytest.raises(SymbolicUnavailableError, match="from_sympy"):
        _ = m.symbolic
    with pytest.raises(SymbolicUnavailableError):
        bp.geometry.stress_energy_symbolic(m)


def test_broadcasting_over_r_and_parameters(rn):
    r = jnp.linspace(3.0, 10.0, 5)
    q = jnp.array([[0.1], [0.5]])
    out = rn.f(r, Q=q)
    assert out.shape == (2, 5)
    np.testing.assert_allclose(out, 1 - 2 / r + q**2 / r**2, rtol=1e-15)


@pytest.mark.parametrize("name", list(CATALOGUE))
def test_autodiff_matches_symbolic_derivatives(name):
    """Validation item 4: autodiff vs sympy derivatives agree to 1e-12 on a grid."""
    metric = CATALOGUE[name]()
    sym = metric.symbolic
    values = EXTRA[name]
    p = metric.pack(**values)
    subs = {s: values[s.name] for s in sym.params}
    grid = np.geomspace(2.5, 60.0, 40)
    f_num = lambda x: metric.f_array(x, p)
    for order in (1, 2, 3):
        exact = sp.lambdify(sym.r, sp.diff(sym.f, sym.r, order).subs(subs), "mpmath")
        expected = np.array([float(exact(sp.Float(x, 30))) for x in grid])
        got = np.array([float(derivative(f_num, order)(x)) for x in grid])
        scale = np.maximum(np.abs(expected), 1e-300)
        assert np.max(np.abs(got - expected) / scale) < 1e-12, (name, order)


@pytest.mark.parametrize("name", list(CATALOGUE))
def test_catalogue_entries_have_reference_and_flat_limit(name):
    metric = CATALOGUE[name]()
    assert metric.reference and metric.is_symbolic
    zero = {p.name: 0.0 for p in metric.parameters}
    np.testing.assert_allclose(metric.f(jnp.array([3.0, 10.0]), **zero), [1 / 3, 0.8], rtol=1e-15)


def test_asymptotic_flatness(schwarzschild, sds):
    assert schwarzschild.is_asymptotically_flat()
    assert sds.is_asymptotically_flat(Lambda=0.0)
    assert not sds.is_asymptotically_flat(Lambda=1e-4)
    deficit = StaticSpherical(lambda r, a=0.1: 1 - a - 2 / r)
    assert not deficit.is_asymptotically_flat()


def test_interpolated_metric_matches_closed_form():
    """Numeric path: a metric given only on a grid (no closed form)."""
    grid = np.geomspace(1.5, 400.0, 4000)
    fn = bp.metric.interpolated.spline(grid, 1 - 2 / grid)
    m = StaticSpherical(
        lambda r: fn(r), name="tabulated", r_range=(1.5, 400.0), asymptotically_flat=True
    )
    assert np.isclose(bp.geometry.event_horizon(m), 2.0, rtol=1e-9)
    assert np.isclose(bp.light.photon_sphere(m), 3.0, rtol=1e-8)
    assert np.isclose(bp.orbits.isco(m), 6.0, rtol=1e-6)
    assert np.isclose(bp.light.shadow_radius(m), 3 * np.sqrt(3), rtol=1e-8)


def test_future_metric_stubs_raise():
    """v0.1 checked that rotating metrics were stubs; since v0.2 they are implemented
    (tests/test_metric_rotating.py). The original Newman-Janis stub remains."""
    assert bp.metric.StationaryAxisymmetric is bp.StationaryAxisymmetric
    with pytest.raises(NotImplementedError):
        bp.metric.future.newman_janis(None)
