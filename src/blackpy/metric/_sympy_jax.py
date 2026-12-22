"""Conversion of sympy expressions to JAX functions (private).

``sympy.lambdify(..., modules="jax")`` binds several special functions to the
``math`` module (``erf``, ``erfc``, ``gamma``, ``beta``: these raise
``ConcretizationTypeError`` under ``jit``) or leaves them undefined (``Ei``,
``polygamma``, ``erfinv``: ``NameError`` at the first call). This module adds
the ``jax.scipy.special`` equivalents and refuses, when the metric is built,
any expression that would still call a function JAX cannot trace.
"""

from __future__ import annotations

import builtins
import dis
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import jax.scipy.special as jsp_special


def _erfcinv_from_ndtri(x):
    """Inverse complementary error function for JAX versions without ``erfcinv``.

    ``erfc(y) = 2 Phi(-sqrt(2) y)`` with ``Phi`` the standard normal CDF, so
    ``erfcinv(x) = -ndtri(x / 2) / sqrt(2)``. Using ``ndtri`` (rather than
    ``erfinv(1 - x)``) keeps full relative precision for small ``x``.
    """
    return -jsp_special.ndtri(0.5 * x) / jnp.sqrt(2.0)


#: ``jax.scipy.special.erfcinv`` exists only in recent JAX releases (it is
#: missing, e.g., in 0.10.x); older releases get the ``ndtri`` form above.
_erfcinv = getattr(jsp_special, "erfcinv", _erfcinv_from_ndtri)


@jax.custom_jvp
def _ei_fallback(x):
    """Exponential integral ``Ei(x)`` for real ``x``, without ``jax.scipy.special.expi``.

    NIST DLMF (dlmf.nist.gov): the power series 6.6.1,
    ``Ei(x) = gamma + ln|x| + sum_k x^k / (k k!)``, for ``-1 <= x <= 40``; its
    large-``x`` expansion 6.12.2, ``Ei(x) ~ (e^x / x) sum_k k! / x^k``, for
    ``x > 40``; and ``Ei(x) = -E_1(-x)`` with the continued fraction 6.9.1 (its
    even part) for ``x < -1``. The numbers of terms are fixed and sufficient for
    double precision on these ranges.
    """
    x = jnp.asarray(x, dtype=float)
    s = jnp.where((x >= -1.0) & (x <= 40.0), x, 1.0)
    series = jax.lax.fori_loop(
        1, 160, lambda i, acc: 1.0 / (160 - i) + s / (161 - i) * acc, jnp.zeros_like(s)
    )
    series = jnp.euler_gamma + jnp.log(jnp.abs(s)) + s * series

    u = jnp.where(x > 40.0, x, 50.0)
    large = jax.lax.fori_loop(0, 38, lambda i, acc: 1.0 + (38 - i) / u * acc, jnp.ones_like(u))
    large = jnp.exp(u) / u * large

    z = jnp.where(x < -1.0, -x, 2.0)
    n_cf = 120
    fraction = jax.lax.fori_loop(
        0,
        n_cf,
        lambda i, acc: z + 2.0 * (n_cf - i) - 1.0 - (n_cf - i) ** 2 / acc,
        z + 2.0 * n_cf + 1.0,
    )
    negative = -jnp.exp(-z) / fraction
    return jnp.where(x < -1.0, negative, jnp.where(x > 40.0, large, series))


@_ei_fallback.defjvp
def _ei_fallback_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    return _ei_fallback(x), jnp.exp(x) / x * dx


def _ei(x):
    """``Ei(x)``: ``jax.scipy.special.expi``, or :func:`_ei_fallback` where it is broken.

    In several JAX releases (at least 0.4.30 and 0.6.2) ``expi`` fails for every
    argument with ``AttributeError: 'float' object has no attribute 'dtype'``.
    """
    try:
        return jsp_special.expi(x)
    except AttributeError:
        return _ei_fallback(x)


def _erf2(x, y):
    """sympy's ``erf2(x, y) = erf(y) - erf(x)``."""
    return jsp_special.erf(y) - jsp_special.erf(x)


#: Names printed by sympy's JAX printer -> JAX implementations. Each one has the
#: same definition and argument order as the sympy function on the real axis
#: (values and derivatives are checked against sympy's 30-digit evaluation in
#: ``tests/test_metric.py``). ``loggamma`` is deliberately absent: sympy's is
#: complex for negative arguments, ``jax.scipy.special.gammaln`` is not.
JAX_SPECIAL_FUNCTIONS: dict[str, Callable] = {
    "erf": jsp_special.erf,
    "erfc": jsp_special.erfc,
    "erfinv": jsp_special.erfinv,
    "erfcinv": _erfcinv,
    "erf2": _erf2,
    "gamma": jsp_special.gamma,
    "beta": jsp_special.beta,
    "polygamma": jsp_special.polygamma,  # also digamma, printed as polygamma(0, x)
    "Ei": _ei,
}

# Functions from these modules work on Python floats only, not on JAX tracers.
_NON_TRACEABLE_MODULES = ("math", "cmath", "mpmath", "numpy", "scipy")


def _is_traceable(obj) -> bool:
    if not callable(obj):
        return True
    module = getattr(obj, "__module__", None) or ""
    return not any(module == m or module.startswith(m + ".") for m in _NON_TRACEABLE_MODULES)


def _offending_names(fn: Callable) -> list[str]:
    """Global names called by a lambdified function that JAX cannot trace."""
    namespace = fn.__globals__
    bad = []
    for ins in dis.get_instructions(fn):
        if ins.opname not in ("LOAD_GLOBAL", "LOAD_NAME"):
            continue
        name = ins.argval
        if name in namespace:
            obj = namespace[name]
        elif hasattr(builtins, name):
            obj = getattr(builtins, name)
        else:
            bad.append(name)
            continue
        if not _is_traceable(obj):
            bad.append(name)
    return sorted(set(bad))


def lambdify_jax(args: Sequence, expr, *, label: str) -> Callable:
    """Convert ``expr`` to a JAX-traceable function of ``args``.

    Parameters
    ----------
    args : sequence of sympy.Symbol
        Positional arguments of the returned function.
    expr : sympy.Expr
        Expression to convert.
    label : str
        Name of the metric function, used in error messages (e.g. ``"f"``).

    Raises
    ------
    ValueError
        If the expression contains a function that has no JAX implementation.
    """
    import sympy as sp

    fn = sp.lambdify(list(args), expr, modules=[JAX_SPECIAL_FUNCTIONS, "jax"])
    bad = _offending_names(fn)
    if bad:
        raise ValueError(
            f"The sympy expression for {label} contains {bad}, which BlackPy cannot convert "
            "to a JAX function (autodiff and jit need one). Special functions converted "
            f"automatically: {sorted(JAX_SPECIAL_FUNCTIONS)}. Rewrite the expression with "
            "these (sympy's .rewrite() may help), or define the metric with JAX callables, "
            "e.g. using jax.scipy.special, instead of from_sympy."
        )
    return fn
