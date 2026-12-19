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
    "Ei": jsp_special.expi,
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
