"""Independent continuous checks of a returned reference, including t=0.

Bounds are conditional on the sensed set and the stated error/acceleration
bounds. No implication about tracking or unseen obstacles is made here unless
``tracking_error_bound`` explicitly bounds the closed-loop deviation.
"""
from functools import lru_cache
from math import comb

import numpy as np


@lru_cache(maxsize=None)
def _split(n):
    left = np.zeros((n + 1, n + 1))
    for k in range(n + 1):
        for i in range(k + 1):
            left[k, i] = comb(k, i) * 0.5 ** k
    return left, left[::-1, ::-1]


@lru_cache(maxsize=None)
def _weights(n):
    # Coefficients of a product of two degree-n Bernstein curves.
    w = np.zeros((2 * n + 1, n + 1, n + 1))
    for i in range(n + 1):
        for j in range(n + 1):
            w[i + j, i, j] = comb(n, i) * comb(n, j) / comb(2 * n, i + j)
    return w


def squared_norm(c):
    return np.einsum("kij,ij->k", _weights(len(c) - 1), c @ c.T)


def nonnegative(c, tol=1e-8, depth=14):
    """Reject unresolved subintervals. The hull test also includes endpoints."""
    if not np.isfinite(c).all() or min(c[0], c[-1]) < -tol:
        return False
    if c.min() >= -tol:
        return True
    if not depth:
        return False
    return all(nonnegative(m @ c, tol, depth - 1) for m in _split(len(c) - 1))


def _elevate(c):
    t = np.linspace(0., 1., len(c) + 1)
    return (1 - t) * np.r_[c, c[-1]] + t * np.r_[c[0], c]


def _outside_box(d, radius, low, high, depth=12):
    # Swept ball around an AABB or a vertical line segment (capsule).
    gap = np.maximum(np.maximum(d.min(0) - high, low - d.max(0)), 0.)
    if np.linalg.norm(gap) >= radius.max() + 1e-10:
        return True
    ends = d[[0, -1]]
    if (np.linalg.norm(ends - np.clip(ends, low, high), axis=1)
            < radius[[0, -1]]).any() or not depth:
        return False
    return all(_outside_box(m @ d, m @ radius, low, high, depth - 1)
               for m in _split(len(d) - 1))


@lru_cache(maxsize=None)
def _left_subdivision_matrix(n: int, alpha: float) -> np.ndarray:
    M = np.zeros((n + 1, n + 1), dtype=np.float64)
    for k in range(n + 1):
        for i in range(k + 1):
            M[k, i] = comb(k, i) * (alpha ** i) * ((1.0 - alpha) ** (k - i))
    return M


def subdivide_left(c: np.ndarray, alpha: float) -> np.ndarray:
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if alpha >= 1.0 - 1e-12:
        return np.asarray(c, dtype=np.float64).copy()
    c = np.asarray(c, dtype=np.float64)
    return _left_subdivision_matrix(len(c) - 1, float(round(alpha, 12))) @ c


def verify(projector, p0, v0, a0, z, obstacles, envelope, dynamic, margin, *,
           cert_horizon: float | None = None,
           arena_bounds: tuple[np.ndarray, np.ndarray] | None = None,
           hocbf_tube_mode: str | None = None,
           require_continuous_hocbf: bool | None = None):
    detailed = verify_detailed(projector, p0, v0, a0, z, obstacles, envelope,
                               dynamic, margin, cert_horizon=cert_horizon,
                               arena_bounds=arena_bounds,
                               hocbf_tube_mode=hocbf_tube_mode,
                               require_continuous_hocbf=require_continuous_hocbf)
    return detailed["errors"], detailed["continuous_hocbf"]


def _verify_single(projector, p0, v0, a0, z, obstacles, envelope, dynamic, margin,
                   cert_horizon: float | None,
                   arena_bounds: tuple[np.ndarray, np.ndarray] | None,
                   hocbf_tube_mode: str | None,
                   require_continuous_hocbf: bool | None) -> dict:
    bm, T = projector.manifold, projector.manifold.horizon
    if cert_horizon is not None:
        cert_horizon = float(cert_horizon)
        if not np.isfinite(cert_horizon) or not 0.0 < cert_horizon <= T + 1e-12:
            raise ValueError("cert_horizon must be finite and in (0, T]")
        if cert_horizon >= T - 1e-12:
            cert_horizon = None
    cert_T = T if cert_horizon is None else cert_horizon
    mode = hocbf_tube_mode or getattr(projector, "hocbf_tube_mode",
                                      "linear_hocbf_plus_tube_clearance")
    if mode not in ("tube_hocbf", "linear_hocbf_plus_tube_clearance", "geometry_only"):
        raise ValueError(f"unknown hocbf_tube_mode: {mode!r}")
    check_hocbf = bool(dynamic and mode != "geometry_only")
    req_hocbf = (bool(getattr(projector, "require_continuous_hocbf", False))
                 if require_continuous_hocbf is None else bool(require_continuous_hocbf))
    track_err = float(getattr(projector, "tracking_error_bound", 0.0))
    eff_buf = float(projector.buffer) + track_err

    c = np.vstack([bm.anchors(p0, v0, a0).reshape(3, 3), np.reshape(z, (5, 3))])
    envelope_errors: list[str] = []
    bounds_errors: list[str] = []
    geom_errors: list[str] = []
    hocbf_errors: list[str] = []
    full_linear_clearance = True

    if not np.isfinite(c).all():
        return {
            "errors": ["nonfinite"],
            "envelope_errors": ["nonfinite"],
            "bounds_errors": [],
            "geom_errors": ["nonfinite"],
            "hocbf_errors": ["nonfinite"] if check_hocbf else [],
            "continuous_envelope": False,
            "continuous_clearance": False,
            "continuous_hocbf": False,
            "exec_geom_certified": False,
            "exec_hocbf_certified": False,
            "exec_horizon_certified": False,
            "full_geom_certified": False,
            "full_hocbf_certified": False,
            "full_horizon_certified": False,
            "cert_horizon": float(cert_T),
            "full_linear_clearance": False,
            "has_non_spherical": False,
            "hocbf_tube_mode": mode,
        }

    c_cert = subdivide_left(c, cert_T / T) if cert_horizon is not None else c

    # Envelope check (speed, acceleration, altitude z_min/z_max) on full curve.
    if envelope:
        v = 7.0 * np.diff(c, axis=0) / T
        a = 6.0 * np.diff(v, axis=0) / T
        for name, poly in (
            ("speed", projector.v_max ** 2 - squared_norm(v)),
            ("acceleration", projector.a_max ** 2 - squared_norm(a)),
            ("altitude_min", c[:, 2] - (projector.z_min + track_err)),
            ("altitude_max", (projector.z_max - track_err) - c[:, 2]),
        ):
            if not nonnegative(poly, tol=1e-6):
                envelope_errors.append(name)

    # P0-2: 3D arena bounds (x, y, z) checked continuously on c_cert.
    if arena_bounds is not None:
        low_b = np.asarray(arena_bounds[0], dtype=np.float64) + projector.drone_radius + track_err
        high_b = np.asarray(arena_bounds[1], dtype=np.float64) - projector.drone_radius - track_err
        for axis, axis_name in enumerate(("x", "y", "z")):
            if not nonnegative(c_cert[:, axis] - low_b[axis], tol=1e-6):
                bounds_errors.append(f"arena_min_{axis_name}")
            if not nonnegative(high_b[axis] - c_cert[:, axis], tol=1e-6):
                bounds_errors.append(f"arena_max_{axis_name}")

    continuous_clearance = True
    continuous_hocbf = check_hocbf
    has_non_spherical = False
    pts, vel, acc = projector._collocation_values(p0, v0, a0, z)
    g1, g2 = projector.gamma1, projector.gamma2
    in_window = projector.times <= cert_T + 1e-12
    tube_in_qp = bool(getattr(projector, "use_accel_tube_in_qp", False))

    def continuous_check(controls, horizon, with_accel_tube):
        nonlocal continuous_clearance, continuous_hocbf, has_non_spherical
        i = np.arange(8, dtype=float)
        t = i * horizon / 7.0
        for k, o in enumerate(obstacles):
            d = controls - o.position(t)
            r_lin = o.inflated_radius(t, projector.drone_radius, eff_buf)
            r_tube = r_lin + (
                0.5 * o.max_accel * (
                    o.latency ** 2 + 2.0 * o.latency * t + i * (i - 1.0) * horizon * horizon / 42.0
                ) if with_accel_tube else 0.0
            )
            if not np.isfinite(r_tube).all() or not np.isfinite(d).all():
                geom_errors.append(f"invalid_observation[{k}]")
                continuous_clearance = continuous_hocbf = False
                continue
            if o.shape_offsets is not None:
                has_non_spherical = True
                if not _outside_box(d, r_tube, *o.shape_offsets):
                    geom_errors.append(f"solid[{k}]")
                    continuous_clearance = False
                continuous_hocbf = False
                continue
            poly_tube = squared_norm(d) - squared_norm(r_tube[:, None])
            if not nonnegative(poly_tube, tol=0.0):
                geom_errors.append(f"clearance[{k}]")
                continuous_clearance = False
            if check_hocbf:
                # Choose nominal constant-velocity barrier vs quadratic-tube barrier for psi1/psi2.
                if mode == "linear_hocbf_plus_tube_clearance":
                    poly_h = squared_norm(d) - squared_norm(r_lin[:, None])
                else:
                    poly_h = poly_tube
                dh = 14.0 * np.diff(poly_h) / horizon
                ddh = 13.0 * np.diff(dh) / horizon
                psi_poly = _elevate(_elevate(ddh)) + (g1 + g2) * _elevate(dh) + g1 * g2 * poly_h
                psi1_0 = float(dh[0] + g1 * poly_h[0])
                if psi1_0 < -1e-8:
                    hocbf_errors.append(f"psi1_init[{k}]")
                    continuous_hocbf = False
                if not nonnegative(psi_poly - projector.eps_psi, tol=1e-8):
                    hocbf_errors.append(f"psi2_continuous[{k}]")
                    continuous_hocbf = False

    # Node-level checks consistent with projector window & mode.
    for k, o in enumerate(obstacles):
        r_lin = o.inflated_radius(projector.times, projector.drone_radius, eff_buf)
        r_eff = r_lin.copy()
        if tube_in_qp:
            masked_t = np.where(in_window, projector.times, 0.0)
            r_eff = r_eff + np.where(in_window, 0.5 * o.max_accel * (masked_t + o.latency) ** 2, 0.0)
        delta = pts - o.position(projector.times)
        dv = vel - o.vel
        h_eff = (delta ** 2).sum(1) - r_eff * r_eff
        h_lin = (delta ** 2).sum(1) - r_lin * r_lin

        if tube_in_qp and mode == "tube_hocbf":
            R_dot_h = np.where(in_window, o.uncertainty_v + o.max_accel * (projector.times + o.latency), o.uncertainty_v)
            R_ddot_h = np.where(in_window, o.max_accel, 0.0)
            R_for_h = r_eff
            h_for_psi = h_eff
        else:
            R_dot_h = np.full_like(projector.times, o.uncertainty_v)
            R_ddot_h = np.zeros_like(projector.times)
            R_for_h = r_lin
            h_for_psi = h_lin

        hd = 2.0 * (delta * dv).sum(1) - 2.0 * R_for_h * R_dot_h
        hdd = 2.0 * ((dv * dv).sum(1) + (delta * acc).sum(1)) - 2.0 * R_dot_h ** 2 - 2.0 * R_for_h * R_ddot_h
        psi = hdd + (g1 + g2) * hd + g1 * g2 * h_for_psi

        if check_hocbf and o.shape_offsets is None:
            psi_window = psi[1:][in_window[1:]]
            if (not np.isfinite(psi).all()
                    or (len(psi_window) and float(psi_window.min()) < projector.eps_psi - 1e-6)):
                hocbf_errors.append(f"psi2_nodes[{k}]")
                continuous_hocbf = False

        if not np.isfinite(h_eff).all() or (
                float(h_eff[in_window].min()) < -1e-9 if cert_horizon is not None else float(h_eff.min()) < -1e-9):
            geom_errors.append(f"h_nodes[{k}]")

        if margin:
            from .dynamic_hocbf import inter_sample_margin
            eps_base = inter_sample_margin(projector.dt_col, projector.v_max, o,
                                           projector.a_max, projector.active_distance)
            if tube_in_qp:
                R_dot_t = np.where(in_window, o.uncertainty_v + o.max_accel * (projector.times + o.latency), o.uncertainty_v)
                R_ddot_t = np.where(in_window, o.max_accel, 0.0)
                extra_l2 = (2.0 * R_dot_t ** 2 + 2.0 * r_eff * R_ddot_t
                            - 2.0 * o.uncertainty_v ** 2)
                eps_arr = eps_base + (projector.dt_col ** 2 / 8.0) * np.maximum(extra_l2, 0.0)
                eps_window = eps_arr[1:][in_window[1:]]
            else:
                eps_window = eps_base
            h_window = h_eff[1:][in_window[1:]]
            if len(h_window) and float(np.min(h_window - (eps_window + projector.margin))) < -1e-6:
                geom_errors.append(f"margin[{k}]")

    if cert_horizon is not None:
        t_full = np.arange(8, dtype=float) * T / 7.0
        for o in obstacles:
            d = c - o.position(t_full)
            r = o.inflated_radius(t_full, projector.drone_radius, eff_buf)
            if (not np.isfinite(d).all() or not np.isfinite(r).all()
                    or (o.shape_offsets is not None
                        and not _outside_box(d, r, *o.shape_offsets))
                    or (o.shape_offsets is None
                        and not nonnegative(squared_norm(d) - squared_norm(r[:, None]), tol=0.0))):
                full_linear_clearance = False
        continuous_check(c_cert, cert_T, True)
    else:
        continuous_check(c, T, True)

    continuous_envelope = (not envelope_errors) and (not bounds_errors)
    continuous_hocbf_ok = bool(check_hocbf and (not has_non_spherical) and continuous_hocbf and (not hocbf_errors))
    exec_geom_ok = bool(continuous_envelope and continuous_clearance and (not geom_errors))
    exec_hocbf_ok = bool(exec_geom_ok and continuous_hocbf_ok)

    # P0-1: Strict semantic separation.
    # - ``exec_geom_certified`` / ``full_geom_certified`` certify continuous envelope,
    #   3D arena bounds, and continuous obstacle exterior clearance (including quadratic tube).
    # - ``exec_hocbf_certified`` / ``full_hocbf_certified`` additionally require
    #   initial psi1(0) >= 0 AND full-interval psi2(t) >= eps_psi with zero solids.
    # - ``exec_horizon_certified`` / ``full_horizon_certified`` require HOCBF iff
    #   ``require_continuous_hocbf=True`` (otherwise geometric reference safety, while
    #   ``continuous_hocbf`` and ``hocbf_errors`` are ALWAYS reported honestly!).
    if req_hocbf and check_hocbf and not has_non_spherical:
        all_errors = envelope_errors + bounds_errors + geom_errors + hocbf_errors
        exec_horizon_ok = exec_hocbf_ok
    else:
        all_errors = envelope_errors + bounds_errors + geom_errors
        exec_horizon_ok = exec_geom_ok

    return {
        "errors": all_errors,
        "envelope_errors": envelope_errors,
        "bounds_errors": bounds_errors,
        "geom_errors": geom_errors,
        "hocbf_errors": hocbf_errors,
        "continuous_envelope": bool(continuous_envelope),
        "continuous_clearance": bool(continuous_clearance),
        "continuous_hocbf": bool(continuous_hocbf_ok),
        "exec_geom_certified": bool(exec_geom_ok),
        "exec_hocbf_certified": bool(exec_hocbf_ok),
        "exec_horizon_certified": bool(exec_horizon_ok),
        "full_geom_certified": bool(exec_geom_ok),
        "full_hocbf_certified": bool(exec_hocbf_ok),
        "full_horizon_certified": bool(exec_horizon_ok),
        "cert_horizon": float(cert_T),
        "full_linear_clearance": bool(full_linear_clearance),
        "has_non_spherical": bool(has_non_spherical),
        "hocbf_tube_mode": mode,
    }


def verify_detailed(projector, p0, v0, a0, z, obstacles, envelope, dynamic, margin, *,
                    cert_horizon: float | None = None,
                    arena_bounds: tuple[np.ndarray, np.ndarray] | None = None,
                    hocbf_tube_mode: str | None = None,
                    require_continuous_hocbf: bool | None = None,
                    check_full_horizon: bool = True) -> dict:
    """Verify continuous safety properties with strict semantic separation (P0-1..P0-3)."""
    det = _verify_single(projector, p0, v0, a0, z, obstacles, envelope, dynamic, margin,
                         cert_horizon=cert_horizon, arena_bounds=arena_bounds,
                         hocbf_tube_mode=hocbf_tube_mode,
                         require_continuous_hocbf=require_continuous_hocbf)
    T = projector.manifold.horizon
    if cert_horizon is not None and float(cert_horizon) < T - 1e-12:
        if check_full_horizon:
            full_det = _verify_single(projector, p0, v0, a0, z, obstacles, envelope, dynamic, margin,
                                      cert_horizon=None, arena_bounds=arena_bounds,
                                      hocbf_tube_mode=hocbf_tube_mode,
                                      require_continuous_hocbf=require_continuous_hocbf)
            det["full_geom_certified"] = full_det["exec_geom_certified"]
            det["full_hocbf_certified"] = full_det["exec_hocbf_certified"]
            det["full_horizon_certified"] = full_det["exec_horizon_certified"]
        else:
            det["full_geom_certified"] = None
            det["full_hocbf_certified"] = None
            det["full_horizon_certified"] = None
    return det
