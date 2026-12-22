"""Profile plots: an observable against a metric parameter or against the radius."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from blackpy import geometry, light, orbits
from blackpy.metric.base import Metric


def _isco_frequency(kind: str):
    def quantity(metric, mass=None, **params):
        r_isco = orbits.isco(metric, **params)
        if mass is None:
            omega = {"phi": orbits.angular_velocity, "r": orbits.radial_epicyclic_frequency}[kind]
            return omega(metric, r_isco, **params)
        return getattr(orbits.frequencies_hz(metric, r_isco, mass, **params), f"nu_{kind}")

    return quantity


def _frequency(kind: str):
    def quantity(metric, r=None, mass=None, **params):
        if r is None:
            raise ValueError(f"Quantity 'nu_{kind}' needs the orbit radius: pass r=<radius in M>.")
        if mass is None:
            fn = {
                "phi": orbits.angular_velocity,
                "r": orbits.radial_epicyclic_frequency,
                "theta": orbits.vertical_epicyclic_frequency,
            }[kind]
            return fn(metric, r, **params)
        return getattr(orbits.frequencies_hz(metric, r, mass, **params), f"nu_{kind}")

    return quantity


def _nodal(metric, r=None, mass=None, **params):
    if r is None:
        raise ValueError("Quantity 'nu_nodal' needs the orbit radius: pass r=<radius in M>.")
    if mass is not None or not metric.is_rotating_class:  # a static metric is refused there
        return orbits.nodal_precession_frequency(metric, r, 1.0 if mass is None else mass, **params)
    omega = np.abs(np.asarray(orbits.angular_velocity(metric, r, **params)))
    return omega - np.asarray(orbits.vertical_epicyclic_frequency(metric, r, **params))


def _at_isco(fn):
    return lambda metric, r=None, mass=None, **params: fn(
        metric, orbits.isco(metric, **params), **params
    )


def _simple(fn):
    return lambda metric, r=None, mass=None, **params: fn(metric, **params)


#: Built-in quantities: name -> (function, axis label in geometric units).
QUANTITIES: dict[str, tuple[Callable, str]] = {
    "event_horizon": (_simple(geometry.event_horizon), r"$r_{\rm h}/M$"),
    "isco": (_simple(orbits.isco), r"$r_{\rm ISCO}/M$"),
    "marginally_bound": (_simple(orbits.marginally_bound_orbit), r"$r_{\rm mb}/M$"),
    "photon_sphere": (_simple(light.photon_sphere), r"$r_{\rm ph}/M$"),
    "b_c": (_simple(light.critical_impact_parameter), r"$b_{\rm c}/M$"),
    "shadow_radius": (_simple(light.shadow_radius), r"$r_{\rm sh}/M$"),
    "nu_phi": (_frequency("phi"), r"$\Omega_\phi M$"),
    "nu_r": (_frequency("r"), r"$\Omega_r M$"),
    "nu_theta": (_frequency("theta"), r"$\Omega_\theta M$"),
    "nu_phi_isco": (
        lambda metric, r=None, mass=None, **p: _isco_frequency("phi")(metric, mass, **p),
        r"$\Omega_\phi(r_{\rm ISCO})\,M$",
    ),
    "nu_nodal": (_nodal, r"$(\Omega_\phi - \Omega_\theta) M$"),
    "energy_isco": (_at_isco(orbits.specific_energy), r"$E_{\rm ISCO}$"),
    "angular_momentum_isco": (
        _at_isco(orbits.specific_angular_momentum),
        r"$L_{\rm ISCO}/M$",
    ),
}
#: Quantities of :func:`radial_profile`: name -> (function of ``r``, axis label).
_RADIAL_QUANTITIES: dict[str, tuple[Callable, str]] = {
    **{name: QUANTITIES[name] for name in ("nu_phi", "nu_r", "nu_theta", "nu_nodal")},
    "energy": (
        lambda metric, r=None, mass=None, **p: orbits.specific_energy(metric, r, **p),
        r"$E$",
    ),
    "angular_momentum": (
        lambda metric, r=None, mass=None, **p: orbits.specific_angular_momentum(metric, r, **p),
        r"$L/M$",
    ),
}
_ALIASES = {
    "r_isco": "isco",
    "r_ph": "photon_sphere",
    "r_h": "event_horizon",
    "critical_impact_parameter": "b_c",
    "r_sh": "shadow_radius",
    "r_mb": "marginally_bound",
}
_HZ_LABELS = {
    "nu_phi": r"$\nu_\phi$ [Hz]",
    "nu_r": r"$\nu_r$ [Hz]",
    "nu_theta": r"$\nu_\theta$ [Hz]",
    "nu_phi_isco": r"$\nu_\phi(r_{\rm ISCO})$ [Hz]",
    "nu_nodal": r"$\nu_\phi - \nu_\theta$ [Hz]",
}
#: matplotlib line options that are easily passed by mistake as keyword arguments, where
#: they would be read as metric parameters.
_LINE_OPTIONS = frozenset(
    ("color", "c", "linestyle", "ls", "linewidth", "lw", "marker", "markersize", "label", "zorder")
)


def _check_line_options(params: Mapping, metric) -> None:
    misplaced = sorted(set(params) & _LINE_OPTIONS - set(metric.param_names))
    if misplaced:
        example = ", ".join(f"'{k}': {params[k]!r}" for k in misplaced)
        raise ValueError(
            f"{misplaced} are not parameters of metric '{metric.name}'. Keyword arguments are "
            f"metric parameters here; pass line styles as line_kwargs={{{example}}}."
        )


def _styles(line_kwargs, n: int) -> list[dict]:
    """One dict of ``Axes.plot`` options per curve."""
    if line_kwargs is None:
        return [{} for _ in range(n)]
    if isinstance(line_kwargs, Mapping):
        return [dict(line_kwargs) for _ in range(n)]
    styles = [dict(style or {}) for style in line_kwargs]
    if len(styles) != n:
        raise ValueError(
            f"line_kwargs has {len(styles)} entries for {n} curves: give one dict per curve, "
            "or a single dict for all of them."
        )
    return styles


def _split_grid(metric, param_grid: Mapping) -> tuple[str, np.ndarray, dict]:
    _check_line_options(param_grid, metric)
    sweeps = {k: np.asarray(v, dtype=float) for k, v in param_grid.items() if np.ndim(v) > 0}
    if len(sweeps) != 1:
        raise ValueError(
            f"profile() needs exactly one array-valued parameter to sweep for metric "
            f"'{metric.name}', got {sorted(sweeps) or 'none'}. Example: profile(metric, 'isco', "
            f"{(metric.param_names or ('param',))[0]}=np.linspace(0, 1, 100))."
        )
    ((name, values),) = sweeps.items()
    if name not in metric.param_names:
        raise ValueError(
            f"Metric '{metric.name}' has no parameter '{name}'. Its parameters: "
            f"{list(metric.param_names)}."
        )
    scalars = {k: v for k, v in param_grid.items() if k != name}
    return name, values, scalars


def profile(
    model,
    quantity: str | Callable,
    *,
    ax=None,
    r: float | None = None,
    mass: float | None = None,
    labels: Sequence[str] | None = None,
    line_kwargs: Mapping | Sequence[Mapping | None] | None = None,
    black_holes_only: bool = False,
    **param_grid,
):
    """Plot an observable against a metric parameter.

    Parameters
    ----------
    model : StaticSpherical, or sequence of ``(metric, param_grid)`` pairs
        A single metric (swept with ``**param_grid``), or several metrics on
        one figure, each with its own grid, e.g.
        ``[(rn, {"Q": q}), (bardeen, {"q": q})]``.
    quantity : str or callable
        One of ``"event_horizon"``, ``"isco"``, ``"marginally_bound"``,
        ``"photon_sphere"``, ``"b_c"``, ``"shadow_radius"``, ``"nu_phi"``,
        ``"nu_r"``, ``"nu_theta"``, ``"nu_nodal"`` (these four need ``r``;
        the last one a rotating metric), ``"nu_phi_isco"``,
        ``"energy_isco"``, ``"angular_momentum_isco"``; or a callable
        ``fn(metric, **params) -> array``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on (default: a new figure).
    r : float, optional
        Orbit radius in units of M for the frequency quantities.
    mass : float, optional
        Black hole mass in solar masses. If given, frequencies are in Hz;
        otherwise dimensionless angular frequencies are plotted.
    labels : sequence of str, optional
        Legend labels (default: metric names).
    line_kwargs : mapping, or sequence of mappings, optional
        Options of ``Axes.plot`` (``color``, ``linestyle``, ``label``, ...)
        for all curves, or one mapping (or None) per curve. They cannot be
        given as plain keywords, which are metric parameters.
    black_holes_only : bool
        Leave a gap where the metric has no event horizon. Default False:
        an ISCO or a frequency also exists for a horizonless configuration
        and is then drawn on the same curve without a mark.
    **param_grid
        Exactly one array-valued metric parameter (the abscissa); further
        scalar parameters are held fixed. For the orbital quantities of a
        rotating metric ``direction="retrograde"`` can be added.

    Returns
    -------
    matplotlib.axes.Axes

    Notes
    -----
    Each quantity is compiled once per metric, orbit direction and grid
    *length*: use grids of the same length to avoid recompilation.
    """
    import matplotlib.pyplot as plt

    if isinstance(model, Metric):
        entries = [(model, param_grid)]
    else:
        if param_grid:
            raise ValueError(
                f"The keyword(s) {sorted(param_grid)} cannot be combined with a list of (metric, "
                "grid) pairs, even with one entry: put metric parameters into each grid, "
                "profile([(metric1, {'a': grid}), (metric2, {'b': grid})], quantity), and line "
                "styles into line_kwargs=."
            )
        entries = [(m, dict(g)) for m, g in model]
    if callable(quantity):
        fn = lambda metric, r=None, mass=None, **p: quantity(metric, **p)
        ylabel = getattr(quantity, "__name__", "quantity")
        key = None
    else:
        key = _ALIASES.get(quantity, quantity)
        if key not in QUANTITIES:
            raise ValueError(f"Unknown quantity '{quantity}'. Available: {sorted(QUANTITIES)}.")
        fn, ylabel = QUANTITIES[key]
        if mass is not None and key in _HZ_LABELS:
            ylabel = _HZ_LABELS[key]
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.0))
    symbols = []
    styles = _styles(line_kwargs, len(entries))
    for i, (metric, grid) in enumerate(entries):
        name, values, scalars = _split_grid(metric, grid)
        y = np.asarray(fn(metric, r=r, mass=mass, **{name: values}, **scalars))
        if black_holes_only:
            parameters = {k: v for k, v in scalars.items() if k in metric.param_names}
            horizon = geometry.event_horizon(metric, **{name: values}, **parameters)
            y = np.where(np.isfinite(np.asarray(horizon)), y, np.nan)
        label = labels[i] if labels is not None else metric.name
        ax.plot(values, y, **{"label": label, **styles[i]})
        symbols.append(metric.parameters[metric.param_names.index(name)].symbol)
    xlabel = f"${symbols[0]}$" if len(set(symbols)) == 1 else "metric parameter"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if len(entries) > 1 or labels is not None or any("label" in style for style in styles):
        ax.legend()
    return ax


def radial_profile(
    model,
    quantity: str | Callable,
    r,
    *,
    ax=None,
    mass: float | None = None,
    direction: str = "prograde",
    labels: Sequence[str] | None = None,
    line_kwargs: Mapping | Sequence[Mapping | None] | None = None,
    **params,
):
    """Plot an orbital quantity against the radius.

    Parameters
    ----------
    model : StaticSpherical or StationaryAxisymmetric, or sequence
        A metric, with at most one parameter in ``**params`` given as a
        sequence (one curve per value), or a sequence of ``(metric, params)``
        or ``(metric, params, label)`` tuples.
    quantity : str or callable
        ``"nu_phi"``, ``"nu_r"``, ``"nu_theta"``, ``"nu_nodal"`` (rotating
        metrics), ``"energy"``, ``"angular_momentum"``; or a callable
        ``fn(metric, r, **params) -> array`` for anything else, e.g.
        ``lambda m, r, **p: m.f(r, **p)``.
    r : array
        Radii in units of M.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on (default: a new figure).
    mass : float, optional
        Black hole mass in solar masses. If given, frequencies are in Hz;
        otherwise dimensionless angular frequencies are plotted.
    direction : {"prograde", "retrograde"}
        Rotating metrics: orbit direction (named quantities only).
    labels : sequence of str, optional
        Legend labels, one per curve.
    line_kwargs : mapping, or sequence of mappings, optional
        Options of ``Axes.plot``, for all curves or one mapping per curve.
    **params
        Metric parameters (one of them may be a sequence).

    Returns
    -------
    matplotlib.axes.Axes
        Values are not drawn where the quantity does not exist (no circular
        orbit; inside the ISCO for ``"nu_r"``).
    """
    from blackpy.plot.predictions import _cases, _new_axes

    if isinstance(model, Metric):
        _check_line_options(params, model)
    elif params:
        raise ValueError(
            f"The keyword(s) {sorted(params)} cannot be combined with a list of (metric, params) "
            "pairs: put metric parameters into each pair and line styles into line_kwargs=."
        )
    cases = _cases(model, params)
    if labels is not None and len(labels) != len(cases):
        raise ValueError(f"labels has {len(labels)} entries for {len(cases)} curves.")
    styles = _styles(line_kwargs, len(cases))
    if callable(quantity):
        ylabel = getattr(quantity, "__name__", "quantity")
        ylabel = "quantity" if ylabel == "<lambda>" else ylabel
    elif quantity in _RADIAL_QUANTITIES:
        fn, ylabel = _RADIAL_QUANTITIES[quantity]
        if mass is not None:
            ylabel = _HZ_LABELS.get(quantity, ylabel)
    else:
        raise ValueError(
            f"Unknown radial quantity '{quantity}'. Available: {sorted(_RADIAL_QUANTITIES)}, or "
            "a callable fn(metric, r, **params)."
        )
    radii = np.asarray(r, dtype=float)
    ax = _new_axes(ax, (5.5, 4.0))
    for i, (metric, item_params, default) in enumerate(cases):
        if callable(quantity):
            y = quantity(metric, radii, **item_params)
        else:
            y = fn(metric, r=radii, mass=mass, direction=direction, **item_params)
        label = labels[i] if labels is not None else default
        ax.plot(radii, np.asarray(y), **{"label": label, **styles[i]})
    ax.set_xlabel(r"$r/M$")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize="small")
    return ax
