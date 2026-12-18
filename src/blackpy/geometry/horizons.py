"""Horizons of static, spherically symmetric metrics.

A Killing horizon of ``ds^2 = -f dt^2 + dr^2/g + h dOmega^2`` sits where
``g(r) = 0`` and ``f(r) = 0`` simultaneously. All roots of ``g`` on the scan
range are located by sign-change scanning plus extremum detection (see
:func:`blackpy._numerics.find_roots`), then classified:

``event``
    ``g`` changes sign from negative to positive with increasing ``r``
    (static region outside). The outermost such root is *the* event horizon:
    event horizon = outermost black hole horizon, not the cosmological
    horizon.
``extremal``
    Degenerate (double) root with ``g >= 0`` on both sides, e.g. extremal
    Reissner-Nordstrom. Counts as an event horizon.
``inner``
    ``g`` goes from positive to negative, located inside the event horizon
    (Cauchy horizon).
``cosmological``
    ``g`` goes from positive to negative, located outside the event horizon
    (or with no event horizon at all, as in pure de Sitter space).
``degenerate``
    Double root with ``g <= 0`` on both sides (e.g. the Nariai limit); there
    is no static region next to it.
``not a horizon``
    ``g = 0`` but ``f != 0`` (e.g. a wormhole throat in these coordinates).

Note that "outermost root of g" is *not* a safe definition of the event
horizon: in Schwarzschild-de Sitter the outermost root is the cosmological
horizon.

Rotating metrics
----------------
For a :class:`blackpy.metric.StationaryAxisymmetric` metric the same code is
used with ``g -> g^rr = 1 / g_rr`` and ``f -> N^2 = rho2 / g_phiphi`` (the
squared lapse, which vanishes on a Killing horizon), evaluated at a polar
angle ``theta`` (default: the equator). For Kerr-like metrics
``g^rr = Delta / Sigma``, so the roots are those of ``Delta``.

The surface ``g^rr = 0`` is the event horizon only if its radius does not
depend on ``theta``. In general the horizon ``r = H(theta)`` of a stationary,
axisymmetric metric solves ``g^rr + g^thth (dH/dtheta)^2 = 0`` (Johannsen
2013, Phys. Rev. D 88, 044002, Eq. (58)); :func:`horizon_profile` reports
whether the roots are theta-independent, and BlackPy does not solve the
general equation.

The ergosurface (static limit) is the outermost root of ``g_tt = 0``
(:func:`ergosurface`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from blackpy._numerics import (
    derivative,
    find_roots,
    nanmax_or_nan,
    nanmin_or_nan,
    value_and_derivative,
)

HALF_PI = 0.5 * math.pi

#: |f| below this value at a root of g counts as "f vanishes too".
F_ZERO_ATOL = 1e-8

#: Default tolerance on |g| at a minimum of g for an extremal (double) horizon.
DEGENERATE_ATOL = 1e-10

#: Relative spread of the roots of g^rr over theta below which they count as equal.
THETA_INDEPENDENCE_RTOL = 1e-6

#: Relative offset of the points used to read the direction of a sign change of g^rr.
_SIDE = 1e-7

# Integer codes used inside jit-compiled code.
_EVENT, _EXTREMAL, _OUTGOING, _DEGENERATE, _NOT_HORIZON = 1, 2, -1, -2, 0


def _horizon_functions(metric, p, theta):
    """``(g, f)`` as functions of r: the horizon function and the lapse-like function."""
    if metric.is_rotating_class:
        return (
            lambda r: metric.grr_inverse_array(r, theta, p),
            lambda r: metric.lapse2_array(r, theta, p),
        )
    return (lambda r: metric.g_array(r, p)), (lambda r: metric.f_array(r, p))


def horizon_roots_core(
    metric, p, n_scan=256, max_roots=6, degenerate_atol=DEGENERATE_ATOL, theta=HALF_PI
):
    """Roots of ``g`` (static) or ``g^rr`` (rotating) with classification codes.

    Returns
    -------
    roots : array (max_roots,)
        Ascending, NaN padded.
    codes : array of int (max_roots,)
        ``1`` event-type, ``2`` extremal, ``-1`` inner/cosmological-type,
        ``-2`` degenerate without static side, ``0`` not a horizon / padding.
    """
    r_min, r_max = metric.r_range
    g, f = _horizon_functions(metric, p, theta)
    roots, degenerate = find_roots(
        g, r_min, r_max, n_scan=n_scan, max_roots=max_roots, degenerate_atol=degenerate_atol
    )
    safe = jnp.where(jnp.isfinite(roots), roots, 1.0)
    if metric.is_rotating_class:
        # g^rr = 1 / g_rr: at an exact root g_rr is infinite and its autodiff derivative
        # is undefined, so the direction of the sign change is read from the sign of
        # g^rr just outside and just inside the root (a sign test, not a derivative).
        outside = jax.vmap(g)(safe * (1.0 + _SIDE))
        inside = jax.vmap(g)(safe * (1.0 - _SIDE))
        slope = jnp.where(outside > inside, 1.0, -1.0)
        curvature = jnp.where((outside > 0.0) & (inside > 0.0), 1.0, -1.0)
    else:
        slope = jax.vmap(derivative(g))(safe)
        curvature = jax.vmap(derivative(g, 2))(safe)
    f_at_root = jax.vmap(f)(safe)
    f_vanishes = jnp.abs(f_at_root) <= F_ZERO_ATOL
    valid = jnp.isfinite(roots)
    codes = jnp.where(
        degenerate,
        jnp.where(curvature > 0.0, _EXTREMAL, _DEGENERATE),
        jnp.where(slope > 0.0, _EVENT, _OUTGOING),
    )
    codes = jnp.where(valid & f_vanishes, codes, _NOT_HORIZON)
    return roots, codes


def static_domain_core(
    metric, p, n_scan=256, max_roots=3, degenerate_atol=DEGENERATE_ATOL, theta=HALF_PI
):
    """Event horizon, cosmological horizon and the static domain between them.

    For rotating metrics this is the domain of outer communication at polar
    angle ``theta`` (default: the equator).

    Only the ``max_roots`` outermost roots of ``g`` are examined (default 3:
    inner, event and cosmological horizon), which keeps the vectorised fast
    path cheap. Pass a larger value for metrics with more horizons.

    Returns
    -------
    r_event : float
        Event horizon radius (outermost black hole horizon, not the
        cosmological horizon); NaN if the configuration is horizonless.
    r_cosmo : float
        Cosmological horizon radius, NaN if there is none.
    r_in, r_out : float
        Inner and outer edge of the domain searched for orbits and photon
        spheres: ``r_in`` is the event horizon (or the lower end of the scan
        range if horizonless), ``r_out`` the cosmological horizon (or the
        upper end of the scan range).
    """
    r_min, r_max = metric.r_range
    roots, codes = horizon_roots_core(
        metric,
        p,
        n_scan=n_scan,
        max_roots=max_roots,
        degenerate_atol=degenerate_atol,
        theta=theta,
    )
    r_event = nanmax_or_nan(roots, (codes == _EVENT) | (codes == _EXTREMAL))
    has_event = jnp.isfinite(r_event)
    outside = jnp.where(has_event, roots > r_event, True)
    r_cosmo = nanmin_or_nan(roots, (codes == _OUTGOING) & outside)
    r_in = jnp.where(has_event, r_event, r_min)
    r_out = jnp.where(jnp.isfinite(r_cosmo), r_cosmo, r_max)
    return r_event, r_cosmo, r_in, r_out


def _event_horizon_core(metric, p, n_scan=256, degenerate_atol=DEGENERATE_ATOL):
    return static_domain_core(metric, p, n_scan=n_scan, degenerate_atol=degenerate_atol)[0]


def _event_horizon_at_core(metric, p, theta, n_scan=256, degenerate_atol=DEGENERATE_ATOL):
    return static_domain_core(
        metric, p, n_scan=n_scan, degenerate_atol=degenerate_atol, theta=theta
    )[0]


def _cosmological_horizon_core(metric, p, n_scan=256):
    return static_domain_core(metric, p, n_scan=n_scan)[1]


def _ergosurface_core(metric, p, theta, n_scan=256):
    """Outermost root of ``g_tt(r, theta) = 0`` with ``-g_tt`` increasing outward."""
    r_min, r_max = metric.r_range
    minus_gtt = lambda r: -metric.gtt_array(r, theta, p)
    roots, degenerate = find_roots(minus_gtt, r_min, r_max, n_scan=n_scan, max_roots=3)
    safe = jnp.where(jnp.isfinite(roots), roots, 1.0)
    slope = jax.vmap(derivative(minus_gtt))(safe)
    return nanmax_or_nan(roots, (slope > 0.0) | degenerate)


def event_horizon(
    metric,
    theta=None,
    *,
    n_scan: int = 256,
    degenerate_atol: float = DEGENERATE_ATOL,
    **params,
):
    """Event horizon radius (vectorised over parameters).

    The event horizon is the outermost *black hole* horizon: the outermost
    root of ``g`` across which ``g`` goes from negative to positive (or an
    extremal double root). It is not simply the outermost root of ``g``,
    which in de Sitter-like spacetimes is the cosmological horizon.

    Parameters
    ----------
    metric : StaticSpherical or StationaryAxisymmetric
    theta : float or array, optional
        Rotating metrics only: polar angle at which ``g^rr = 0`` is solved
        (default: the equator). The result is the event horizon only if it
        does not depend on ``theta``; see :func:`horizon_profile`.
    n_scan : int
        Number of scan points on the metric's ``r_range``.
    degenerate_atol : float
        A minimum of ``g`` with ``|g| <= degenerate_atol`` counts as an
        extremal (double) horizon. Lower it to resolve configurations closer
        than about 1e-10 to extremality.
    **params
        Metric parameters (scalars or arrays).

    Returns
    -------
    jax.Array
        Radius in units of M; NaN where the configuration is horizonless
        (e.g. Reissner-Nordstrom with ``Q > 1``).
    """
    options = {"n_scan": n_scan, "degenerate_atol": float(degenerate_atol)}
    if theta is not None and metric.is_rotating_class:
        return metric.evaluate(_event_horizon_at_core, params, theta, **options)
    return metric.evaluate(_event_horizon_core, params, **options)


def ergosurface(metric, theta=HALF_PI, *, n_scan: int = 256, **params):
    r"""Radius of the ergosurface (static limit), the outermost root of ``g_tt = 0``.

    Parameters
    ----------
    metric : StationaryAxisymmetric
    theta : float or array
        Polar angle (default: the equator).
    **params
        Metric parameters (scalars or arrays).

    Returns
    -------
    jax.Array
        :math:`r_E(\theta)` in units of M; NaN if ``g_tt`` has no root. For
        Kerr :math:`r_E = 1 + \sqrt{1 - a^2\cos^2\theta}`. For a
        non-rotating metric the ergosurface coincides with the horizon.
    """
    if not metric.is_rotating_class:
        metric = metric.as_axisymmetric()
    return metric.evaluate(_ergosurface_core, params, theta, n_scan=n_scan)


@dataclass(frozen=True)
class HorizonProfile:
    """Roots of ``g^rr = 0`` as a function of the polar angle.

    Attributes
    ----------
    theta : numpy.ndarray
        Polar angles.
    radius : numpy.ndarray
        Outermost event-type root of ``g^rr`` at each angle (NaN if none).
    theta_independent : bool
        True if the radius is the same at all angles (relative spread below
        1e-6; an extremal double root is located to about 1e-8). Only then is
        the surface ``g^rr = 0`` the event horizon.
    message : str
        Plain-language statement of the result.
    """

    theta: np.ndarray
    radius: np.ndarray
    theta_independent: bool
    message: str

    def __str__(self) -> str:
        return self.message


def horizon_profile(metric, theta=None, *, n_scan: int = 256, **params) -> HorizonProfile:
    """Horizon radius as a function of ``theta`` and whether it is theta-independent.

    Parameters
    ----------
    metric : StationaryAxisymmetric
    theta : array, optional
        Polar angles strictly between 0 and pi. Default: 17 angles from
        0.05 to pi - 0.05.
    **params
        Scalar metric parameters.

    Returns
    -------
    HorizonProfile
    """
    if not metric.is_rotating_class:
        metric = metric.as_axisymmetric()
    theta = np.linspace(0.05, math.pi - 0.05, 17) if theta is None else np.atleast_1d(theta)
    if np.any(theta <= 0.0) or np.any(theta >= math.pi):
        raise ValueError(
            "horizon_profile: theta (radians) must lie strictly between 0 and pi; to probe the "
            "poles use values such as 1e-6 and pi - 1e-6."
        )
    radius = np.asarray(metric.evaluate(_event_horizon_at_core, params, theta, n_scan=n_scan))
    finite = np.isfinite(radius)
    if not finite.any():
        independent = True
        message = f"{metric.name}: g^rr has no event-type root at any polar angle (horizonless)."
    elif not finite.all():
        independent = False
        message = (
            f"{metric.name}: g^rr = 0 has a root only at some polar angles; there is no "
            "closed surface g^rr = 0."
        )
    else:
        spread = float(np.max(radius) - np.min(radius))
        independent = spread <= THETA_INDEPENDENCE_RTOL * float(np.mean(radius))
        if independent:
            message = (
                f"{metric.name}: the horizon radius r = {float(np.mean(radius)):.12g} is "
                "independent of theta."
            )
        else:
            message = (
                f"{metric.name}: the root of g^rr depends on theta (from "
                f"{float(np.min(radius)):.8g} to {float(np.max(radius)):.8g}). The surface "
                "g^rr = 0 is then not the event horizon, which solves "
                "g^rr + g^thth (dH/dtheta)^2 = 0; BlackPy does not solve that equation."
            )
    return HorizonProfile(
        theta=theta, radius=radius, theta_independent=independent, message=message
    )


def cosmological_horizon(metric, *, n_scan: int = 256, **params):
    """Cosmological horizon radius (vectorised); NaN if there is none."""
    return metric.evaluate(_cosmological_horizon_core, params, n_scan=n_scan)


@dataclass(frozen=True)
class Horizon:
    """One root of ``g(r) = 0``.

    Attributes
    ----------
    radius : float
        Radius in units of M.
    kind : str
        One of ``"event"``, ``"extremal"``, ``"inner"``, ``"cosmological"``,
        ``"degenerate"``, ``"not a horizon"``.
    degenerate : bool
        True for a double root.
    f_vanishes : bool
        Whether ``f`` also vanishes there (required for a Killing horizon).
    """

    radius: float
    kind: str
    degenerate: bool
    f_vanishes: bool


@dataclass(frozen=True)
class HorizonResult:
    """All horizons of a metric for one set of parameters.

    Attributes
    ----------
    horizons : tuple of Horizon
        Every root of ``g`` on the scan range, in ascending order.
    event_horizon : float or None
        Radius of the event horizon, i.e. of the outermost black hole
        horizon (not the cosmological horizon); ``None`` if horizonless.
    cosmological_horizon : float or None
    horizonless : bool
        True if there is no event horizon on the scan range.
    r_range : tuple of float
        Radial range that was scanned.
    theta_independent : bool or None
        Rotating metrics: whether the roots of ``g^rr`` are the same at all
        polar angles (see :func:`horizon_profile`). ``None`` for static
        metrics.
    """

    horizons: tuple[Horizon, ...]
    event_horizon: float | None
    cosmological_horizon: float | None
    horizonless: bool
    r_range: tuple[float, float]
    message: str = field(default="")
    theta_independent: bool | None = None

    @property
    def radii(self) -> tuple[float, ...]:
        """Radii of all genuine horizons, ascending."""
        return tuple(hz.radius for hz in self.horizons if hz.kind != "not a horizon")

    def __str__(self) -> str:
        lines = [self.message]
        lines += [f"  r = {hz.radius:.12g}  ({hz.kind})" for hz in self.horizons]
        return "\n".join(lines)


def horizons(
    metric,
    *,
    n_scan: int = 256,
    max_roots: int = 6,
    degenerate_atol: float = DEGENERATE_ATOL,
    **params,
) -> HorizonResult:
    """Find and classify all horizons for one set of (scalar) parameters.

    Parameters
    ----------
    metric : StaticSpherical or StationaryAxisymmetric
        For a rotating metric the roots of ``g^rr`` on the equatorial plane
        are classified, and the result records whether they are
        theta-independent.
    n_scan : int
        Number of scan points on ``metric.r_range``.
    max_roots : int
        Maximum number of roots reported.
    degenerate_atol : float
        Tolerance on ``|g|`` at a minimum for an extremal (double) horizon.
    **params
        Scalar metric parameters.

    Returns
    -------
    HorizonResult
        A horizonless configuration (e.g. a naked singularity) is reported
        through ``horizonless=True`` and ``event_horizon=None``; it is not an
        error.
    """
    options = {"n_scan": n_scan, "max_roots": max_roots, "degenerate_atol": float(degenerate_atol)}
    roots, codes = metric.evaluate(horizon_roots_core, params, **options)
    roots, codes = np.asarray(roots), np.asarray(codes)
    if roots.ndim != 1:
        raise ValueError(
            "horizons() classifies one configuration at a time; pass scalar parameters, or use "
            "event_horizon() for arrays."
        )
    r_event, r_cosmo, _, _ = (
        float(v) for v in metric.evaluate(static_domain_core, params, **options)
    )
    found = []
    for radius, code in zip(roots, codes, strict=True):
        if not np.isfinite(radius):
            continue
        if code == _NOT_HORIZON:
            kind = "not a horizon"
        elif code == _EXTREMAL:
            kind = "extremal"
        elif code == _DEGENERATE:
            kind = "degenerate"
        elif code == _EVENT:
            kind = "event" if radius == r_event else "inner"
        elif np.isfinite(r_event) and radius < r_event:
            kind = "inner"
        else:
            kind = "cosmological"
        found.append(
            Horizon(float(radius), kind, code in (_EXTREMAL, _DEGENERATE), code != _NOT_HORIZON)
        )
    horizonless = not np.isfinite(r_event)
    independent, profile_note = None, ""
    if metric.is_rotating_class:
        profile = horizon_profile(metric, n_scan=n_scan, **params)
        independent = profile.theta_independent
        profile_note = "\n" + profile.message + " (Radii below: equatorial plane.)"
    if horizonless:
        message = (
            f"{metric.name}: no event horizon found for r in [{metric.r_range[0]:g}, "
            f"{metric.r_range[1]:g}] (horizonless configuration)."
        )
    else:
        message = f"{metric.name}: event horizon at r = {r_event:.12g}."
    return HorizonResult(
        horizons=tuple(found),
        event_horizon=None if horizonless else r_event,
        cosmological_horizon=r_cosmo if np.isfinite(r_cosmo) else None,
        horizonless=horizonless,
        r_range=metric.r_range,
        message=message + profile_note,
        theta_independent=independent,
    )


# ----------------------------------------------------------------------------- extremal values

#: ``kind`` -> sign of ``d^2 g/dr^2`` at the double root.
_EXTREMAL_KINDS = {"black_hole": 1.0, "nariai": -1.0}

#: Polar angles at which the equatorial solution of a rotating metric is re-checked.
_THETA_CHECKS = (0.3, 0.8, 1.2, 2.0, 2.6)

#: Residual tolerance accepted for ``g = 0`` and ``r g' = 0`` at an extremal point.
EXTREMAL_ATOL = 1e-8

#: Relative offset of the points that replace an evaluation exactly on a root of g^rr.
_REGULAR_OFFSET = 1e-5


def _symmetric_mean(fn, r):
    """Mean of ``fn`` at ``r (1 +- 1e-5)``; see :func:`_regular` for the accuracy."""
    return 0.5 * (fn(r * (1.0 + _REGULAR_OFFSET)) + fn(r * (1.0 - _REGULAR_OFFSET)))


def _regular(fn, r):
    """``fn(r)``, or, where that is not finite, the mean of ``fn`` at ``r (1 +- 1e-5)``.

    ``g^rr = 1 / g_rr`` of a rotating metric and its autodiff derivatives are
    not finite exactly on a root, where ``g_rr`` is infinite. Close to a double
    root ``g_rr`` is the ratio of two numbers near the rounding level (for
    Kerr-Newman ``Delta = r^2 - 2r + a^2 + Q^2`` near ``r = 1``), so which points
    hit the root exactly depends on rounding, and therefore on ``jit`` and
    ``vmap``. At the offset ``1e-5``, ``Delta`` is about ``1e-10``, far above the
    rounding level, so the rounding noise in ``r dg/dr`` is about ``1e-11``; the
    symmetric mean differs from the smooth value by about ``0.5e-10 r^2 fn''``.
    Both are below :data:`EXTREMAL_ATOL`. Under forward-mode autodiff
    ``jnp.where`` selects the tangent of the chosen branch, so the discarded
    branch does not poison the Jacobian.
    """
    centre = fn(r)
    plus = fn(r * (1.0 + _REGULAR_OFFSET))
    minus = fn(r * (1.0 - _REGULAR_OFFSET))
    mean = 0.5 * (plus + minus)
    ok_centre = jnp.isfinite(centre)
    ok_mean = jnp.isfinite(mean)
    # Only the selected branch matters; plus/minus are the last resort.
    return jnp.where(
        ok_centre, centre, jnp.where(ok_mean, mean, jnp.where(jnp.isfinite(plus), plus, minus))
    )


def _newton_2d(fn, x0, max_iter=80):
    """Newton iteration for ``fn(x) = 0``, ``x = (r, lam)``, Jacobian by forward autodiff.

    For a rotating metric ``g^rr = 1 / g_rr`` and its autodiff derivative are not
    finite exactly on a root (``g_rr`` is infinite there), and Newton can land on
    it exactly (e.g. ``r = 1`` for Kerr-Newman with ``a^2 + Q^2 = 1``). A step
    whose end point is not finite is then halved; the iteration keeps going and
    the error at least halves at every such step. If the half step is not finite
    either, the iteration stops at the last finite iterate.
    """
    jac = jax.jacfwd(fn)

    def finite(x):
        return jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(fn(x)))

    def cond(state):
        i, _x, done = state
        return (i < max_iter) & (~done)

    def body(state):
        i, x, _done = state
        step = jnp.linalg.solve(jac(x), fn(x))
        full, half = x - step, x - 0.5 * step
        ok_full = finite(full)
        x_new = jnp.where(ok_full, full, half)
        ok = ok_full | finite(half)
        small = jnp.all(jnp.abs(step) <= 1e-14 * (1.0 + jnp.abs(x)))
        return i + 1, jnp.where(ok, x_new, x), (~ok) | small

    x0 = jnp.asarray(x0, dtype=jnp.float64)
    start_ok = jnp.all(jnp.isfinite(x0))
    _, x, _ = jax.lax.while_loop(cond, body, (0, jnp.where(start_ok, x0, 1.0), ~start_ok))
    return jnp.where(start_ok, x, jnp.nan)


def extremal_core(
    metric,
    p,
    index,
    lo,
    hi,
    curvature_sign=1.0,
    n_param_scan=64,
    n_scan=256,
    theta=HALF_PI,
):
    """Value of parameter ``p[index]`` in ``[lo, hi]`` at which ``g`` has a double root.

    Solves ``g(r, lam) = 0``, ``dg/dr(r, lam) = 0`` (``g^rr`` at polar angle
    ``theta`` for rotating metrics) for ``(r, lam)``, the other parameters fixed.

    Algorithm: on a grid of ``n_param_scan`` cell centres in ``[lo, hi]`` plus
    the two ends, the outermost local minimum (``curvature_sign = 1``, black
    hole extremality) or maximum (``curvature_sign = -1``, Nariai limit) of
    ``g`` in ``r`` is located with
    :func:`blackpy._numerics.find_roots` applied to ``dg/dr``; the value of
    ``g`` there changes sign where the double root appears. The first sign
    change in ``lam`` starts a two-dimensional Newton iteration on
    ``(g, dg/dr) = 0`` with the Jacobian from forward autodiff. The solution
    is accepted only if both residuals are below :data:`EXTREMAL_ATOL`, the
    curvature has the requested sign, ``lam`` lies in the bracket, ``r`` in
    the metric's ``r_range`` and ``f`` (rotating: the squared lapse) also
    vanishes there.

    Returns
    -------
    value, radius : float
        Extremal parameter value and radius of the double root; NaN if none.
    n_found : int
        Number of sign changes found on the grid (more than one: the bracket
        contains several extremal values and the one at the smallest ``lam``
        is returned).
    theta_independent : bool
        Rotating metrics: whether ``g^rr`` and its radial derivative vanish
        at the solution at every checked polar angle. Always true for static
        metrics.
    """
    r_min, r_max = metric.r_range

    def with_value(lam):
        return p.at[index].set(lam)

    def g_of(lam, th=theta):
        return _horizon_functions(metric, with_value(lam), th)[0]

    def outer_extremum(lam):
        g = g_of(lam)
        crit, _ = find_roots(derivative(g), r_min, r_max, n_scan=n_scan, max_roots=4)
        safe = jnp.where(jnp.isfinite(crit), crit, 1.0)
        curvature = jax.vmap(derivative(g, 2))(safe)
        r_c = nanmax_or_nan(crit, curvature_sign * curvature > 0.0)
        return jnp.where(jnp.isfinite(r_c), g(jnp.where(jnp.isfinite(r_c), r_c, 1.0)), jnp.nan), r_c

    # Bracket ends plus cell centres: the centres avoid round values such as a = 1,
    # where g^rr of a rotating metric is not differentiable at its double root.
    centres = lo + (hi - lo) * (jnp.arange(n_param_scan) + 0.5) / n_param_scan
    grid = jnp.concatenate([jnp.array([lo]), centres, jnp.array([hi])])
    phi, r_c = jax.vmap(outer_extremum)(grid)
    nonneg = phi >= 0.0
    valid = jnp.isfinite(phi[:-1]) & jnp.isfinite(phi[1:])
    crossing = valid & (nonneg[:-1] != nonneg[1:])
    n_found = jnp.sum(crossing)
    i = jnp.argmax(crossing)
    t = phi[i] / (phi[i] - phi[i + 1])
    lam0 = grid[i] + t * (grid[i + 1] - grid[i])
    r0 = r_c[i] + t * (r_c[i + 1] - r_c[i])

    def raw_system(r, lam, th):
        value, slope = value_and_derivative(g_of(lam, th), r)
        return jnp.stack([value, r * slope])

    def system(x, th=theta):
        return _regular(lambda r: raw_system(r, x[1], th), x[0])

    x = _newton_2d(system, jnp.where(n_found > 0, jnp.stack([r0, lam0]), jnp.nan))
    r_star, lam_star = x[0], x[1]
    safe_r = jnp.where(jnp.isfinite(r_star), r_star, 1.0)
    safe_lam = jnp.where(jnp.isfinite(lam_star), lam_star, lo)
    # Checks. For a rotating metric the values exactly at the double root may be
    # rounding artefacts (g_rr infinite or 0/0), so they are read from the symmetric
    # mean at r (1 +- 1e-5) (see _symmetric_mean).
    check = _symmetric_mean if metric.is_rotating_class else (lambda fn, r: fn(r))

    def residual_at(th):
        return jnp.abs(check(lambda r: raw_system(r, safe_lam, th), safe_r))

    residual = residual_at(theta)
    curvature = check(derivative(g_of(safe_lam), 2), safe_r)
    if metric.is_rotating_class:
        lapse = metric.lapse2_array(safe_r, theta, with_value(safe_lam))
    else:
        lapse = metric.f_array(safe_r, with_value(safe_lam))
    accept = (
        jnp.isfinite(r_star)
        & jnp.isfinite(lam_star)
        & jnp.all(residual <= EXTREMAL_ATOL)
        & (curvature_sign * curvature > 0.0)
        & (lam_star >= lo)
        & (lam_star <= hi)
        & (r_star >= r_min)
        & (r_star <= r_max)
        & (jnp.abs(lapse) <= F_ZERO_ATOL)
    )
    if metric.is_rotating_class:
        off_equator = jnp.stack([residual_at(th) for th in _THETA_CHECKS])
        independent = jnp.all(off_equator <= EXTREMAL_ATOL)
    else:
        independent = jnp.array(True)
    return (
        jnp.where(accept, lam_star, jnp.nan),
        jnp.where(accept, r_star, jnp.nan),
        n_found,
        independent & accept,
    )


class ExtremalResult(NamedTuple):
    """Result of :func:`extremal_parameter` (arrays with the broadcast shape).

    Attributes
    ----------
    value : jax.Array
        Value of the solved parameter at which the horizon is degenerate;
        NaN where none was found in the bracket.
    radius : jax.Array
        Radius of the degenerate (double) horizon in units of M.
    n_found : jax.Array of int
        Number of extremal values detected in the bracket. If it exceeds 1,
        ``value`` is the smallest one; narrow the bracket to select another.
    theta_independent : jax.Array of bool or None
        Rotating metrics: True if ``g^rr`` and its radial derivative vanish
        at the solution at all checked polar angles (only then is the double
        root of ``g^rr`` a degenerate event horizon; see
        :func:`horizon_profile`). ``None`` for static metrics.
    """

    value: jax.Array
    radius: jax.Array
    n_found: jax.Array
    theta_independent: jax.Array | None


def extremal_parameter(
    metric,
    parameter: str,
    *,
    bracket: tuple[float, float],
    kind: str = "black_hole",
    theta: float = HALF_PI,
    n_param_scan: int = 64,
    n_scan: int = 256,
    **params,
) -> ExtremalResult:
    r"""Parameter value at which a horizon becomes degenerate (vectorised).

    Solves :math:`g(r) = 0`, :math:`g'(r) = 0` for the radius and for one
    metric parameter, the others held fixed (``g`` is :math:`g^{rr}` at
    polar angle ``theta`` for rotating metrics). Derivatives come from
    automatic differentiation; see theory section 2.1.

    Parameters
    ----------
    metric : StaticSpherical or StationaryAxisymmetric
    parameter : str
        Name of the parameter to solve for.
    bracket : (float, float)
        Search interval for that parameter; it must lie within the
        parameter's bounds.
    kind : {"black_hole", "nariai"}
        ``"black_hole"``: the event horizon merges with the horizon inside it
        (a double root at a local minimum of ``g``; extremal
        Reissner-Nordström, Kerr, Kerr-Newman). ``"nariai"``: the event horizon
        merges with the horizon outside it, usually the cosmological horizon
        (a double root at a local maximum of ``g``; Nariai limit of
        Schwarzschild-de Sitter).
    theta : float
        Rotating metrics only: polar angle in radians (default: the equator).
    n_param_scan : int
        Number of grid points in ``bracket`` used to locate the solution.
    n_scan : int
        Number of radial scan points on the metric's ``r_range``.
    **params
        The other metric parameters (scalars or arrays).

    Returns
    -------
    ExtremalResult
        ``value`` and ``radius`` are NaN where no extremal configuration of
        the requested kind lies in the bracket. Kerr: ``a = 1``, ``r = 1``;
        Reissner-Nordström: ``Q = 1``, ``r = 1``; Kerr-Newman:
        :math:`a^2 + Q^2 = 1`; Schwarzschild-de Sitter (``kind="nariai"``):
        :math:`\Lambda = 1/9`, ``r = 3``.

    Raises
    ------
    ValueError
        For an unknown parameter or kind, an invalid bracket, or if the
        solved parameter is also passed as a keyword.
    """
    if parameter not in metric.param_names:
        raise ValueError(
            f"Metric '{metric.name}' has no parameter '{parameter}'. Available parameters: "
            f"{list(metric.param_names) or 'none'}."
        )
    if parameter in params:
        raise ValueError(
            f"'{parameter}' is the parameter being solved for; do not pass it as a keyword. "
            "Set its search interval with bracket=(low, high)."
        )
    if kind not in _EXTREMAL_KINDS:
        raise ValueError(f"kind must be one of {sorted(_EXTREMAL_KINDS)}, got {kind!r}.")
    lo, hi = (float(b) for b in bracket)
    index = metric.param_names.index(parameter)
    low, high = metric.parameters[index].bounds
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(f"bracket must be two finite numbers low < high, got {bracket}.")
    if lo < low or hi > high:
        raise ValueError(
            f"bracket {bracket} leaves the bounds {(low, high)} of '{parameter}'; choose a "
            "bracket inside them."
        )
    rotating = metric.is_rotating_class
    options = {
        "index": index,
        "lo": lo,
        "hi": hi,
        "curvature_sign": _EXTREMAL_KINDS[kind],
        "n_param_scan": int(n_param_scan),
        "n_scan": int(n_scan),
        "theta": float(theta) if rotating else HALF_PI,
    }
    value, radius, n_found, independent = metric.evaluate(
        extremal_core, {**params, parameter: lo}, **options
    )
    return ExtremalResult(value, radius, n_found, independent if rotating else None)
