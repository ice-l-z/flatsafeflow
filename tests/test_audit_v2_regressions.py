"""Regression tests for FlatSafeFlow v2 audit fixes (P0-1..P0-5, P1, W_DB, baselines, evaluator)."""
from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from flatsafeflow.env.perception import CHI2_3D_95_SCALE, LocalNoisyDelayedPerception
from flatsafeflow.env.scenarios import DynamicSphereObs, generate_scenario
from flatsafeflow.math.bernstein import BernsteinManifold, SnapWhitener, _basis_derivative
from flatsafeflow.math.certificate import verify_detailed
from flatsafeflow.math.dynamic_hocbf import ObstacleSphere, SnapHOCBFProjector
from flatsafeflow.models.flow_policy import ConditionalFlowPolicy
from flatsafeflow.physics.quadrotor_6dof import QuadState
from flatsafeflow.planners.base import certified_fallback_plan
from flatsafeflow.planners.evaluator import summarize_results
from flatsafeflow.planners.flow_planners import SafeFlowMatcherPlanner
from flatsafeflow.planners.motion_primitives import MotionPrimitivesSnapHOCBFPlanner
from flatsafeflow.planners.nmpc import NMPCPlanner


def _controls_for_poly(manifold: BernsteinManifold, p0, v0, a0):
    i = np.arange(3, 8, dtype=np.float64)[:, None]
    T = manifold.horizon
    return (np.asarray(p0) + i * T * np.asarray(v0) / 7.0
            + i * (i - 1.0) * T * T * np.asarray(a0) / 84.0)


def test_p0_1_hocbf_and_geom_separation():
    """d(t) = 1.6 - t + 0.5*t^2, R = 0.46, g1=0.8, g2=1.0 -> psi1(0) = -1.32128 < 0."""
    bm = BernsteinManifold(horizon=1.6)
    proj = SnapHOCBFProjector(bm, gamma1=0.8, gamma2=1.0, eps_psi=0.005,
                              drone_radius=0.20, buffer=0.06, v_max=8.0, a_max=16.0,
                              z_min=0.55, z_max=5.9)
    p0 = np.array([1.6, 0.0, 2.2])
    v0 = np.array([-1.0, 0.0, 0.0])
    a0 = np.array([1.0, 0.0, 0.0])
    z = _controls_for_poly(bm, p0, v0, a0)
    obs = [ObstacleSphere([0.0, 0.0, 2.2], [0.0, 0.0, 0.0], 0.20, max_accel=0.0,
                          uncertainty_p=0.0, uncertainty_v=0.0, latency=0.0)]
    det = verify_detailed(proj, p0, v0, a0, z, obs, True, True, False,
                          require_continuous_hocbf=False)
    assert det["continuous_clearance"] is True
    assert det["exec_geom_certified"] is True
    assert det["continuous_hocbf"] is False
    assert det["exec_hocbf_certified"] is False
    assert det["full_hocbf_certified"] is False
    assert det["exec_horizon_certified"] is True
    assert any(e.startswith("psi1_init") for e in det["hocbf_errors"])

    det_strict = verify_detailed(proj, p0, v0, a0, z, obs, True, True, False,
                                 require_continuous_hocbf=True)
    assert det_strict["continuous_clearance"] is True
    assert det_strict["exec_geom_certified"] is True
    assert det_strict["continuous_hocbf"] is False
    assert det_strict["exec_horizon_certified"] is False
    assert det_strict["full_horizon_certified"] is False


def test_p0_2_arena_bounds_enforced():
    """y(0)=8.79, vy=1.0, arena y_max=9.0, drone_radius=0.20 exits bounds at t=0.01s."""
    bm = BernsteinManifold(horizon=1.6)
    proj = SnapHOCBFProjector(bm, drone_radius=0.20, buffer=0.06, z_min=0.55, z_max=5.9)
    p0 = np.array([5.0, 8.79, 2.2])
    v0 = np.array([0.0, 1.0, 0.0])
    a0 = np.zeros(3)
    z = _controls_for_poly(bm, p0, v0, a0)
    arena = (np.array([-2.5, -9.0, 0.25]), np.array([30.0, 9.0, 6.5]))
    det = verify_detailed(proj, p0, v0, a0, z, [], True, True, False, arena_bounds=arena)
    assert det["continuous_envelope"] is False
    assert det["exec_geom_certified"] is False
    assert "arena_max_y" in det["bounds_errors"]


def test_p0_3_tracking_error_bound():
    """1.02 m separation with r=0.60, drone=0.20 passes without bound, fails at track_err=0.23."""
    bm = BernsteinManifold(horizon=1.6)
    p0 = np.array([5.0, 0.0, 2.2])
    z = np.tile(p0, (5, 1))
    obs = [ObstacleSphere([6.02, 0.0, 2.2], np.zeros(3), 0.60, max_accel=0.0,
                          uncertainty_p=0.0, uncertainty_v=0.0, latency=0.0)]
    p_zero = SnapHOCBFProjector(bm, drone_radius=0.20, buffer=0.0, tracking_error_bound=0.0)
    p_rob = SnapHOCBFProjector(bm, drone_radius=0.20, buffer=0.0, tracking_error_bound=0.23)
    d0 = verify_detailed(p_zero, p0, np.zeros(3), np.zeros(3), z, obs, True, False, False)
    d1 = verify_detailed(p_rob, p0, np.zeros(3), np.zeros(3), z, obs, True, False, False)
    assert d0["continuous_clearance"] is True
    assert d1["continuous_clearance"] is False


def test_p0_4_certified_fallback_hierarchy():
    """v0=3 m/s facing obs at 0.81 m must flag braking as uncertified (feasible=False)."""
    bm = BernsteinManifold(horizon=1.6)
    proj = SnapHOCBFProjector(bm, drone_radius=0.20, buffer=0.0, cert_horizon=0.40,
                              use_accel_tube_in_qp=True)
    arena = (np.array([-2.5, -9.0, 0.25]), np.array([30.0, 9.0, 6.5]))
    p0 = np.array([5.0, 0.0, 2.2])
    v0 = np.array([3.0, 0.0, 0.0])
    obs_close = [ObstacleSphere([5.81, 0.0, 2.2], np.zeros(3), 0.50, max_accel=0.0,
                                uncertainty_p=0.0, uncertainty_v=0.0, latency=0.0)]
    _, ok, kind, _ = certified_fallback_plan(
        bm, proj, p0, v0, np.zeros(3), obs_close, arena, 0.0, prev_bernstein_state=None)
    assert ok is False
    assert kind == "uncertified_emergency_braking"

    # Valid previous plan reuse should succeed and report certified_reuse.
    p_safe = np.array([5.0, 0.0, 2.2])
    z_safe = np.tile(p_safe, (5, 1))
    _, ok2, kind2, _ = certified_fallback_plan(
        bm, proj, p_safe, np.zeros(3), np.zeros(3), [], arena, 0.05,
        prev_bernstein_state=(0.0, p_safe, np.zeros(3), np.zeros(3), z_safe))
    assert ok2 is True
    assert kind2 == "certified_reuse"


def test_p0_5_gaussian_3d_scale():
    assert math.isclose(CHI2_3D_95_SCALE, 2.795483482, rel_tol=1e-6)
    ob = DynamicSphereObs(0, [5.0, 0.0, 2.2], [0.0, 1.0, 0.0], 0.5, 1.0, 0.5, 2.0)
    sc = SimpleNamespace(static_pillars=[], static_boxes=[], dynamic_obstacles=[ob])
    st = QuadState(p=np.array([0.0, 0.0, 2.2]))
    p_2 = LocalNoisyDelayedPerception(latency_ms=0.0, add_noise=False, uncertainty_sigma_scale=2.0)
    p_95 = LocalNoisyDelayedPerception(latency_ms=0.0, add_noise=False, uncertainty_sigma_scale=CHI2_3D_95_SCALE)
    p_2.update(0.0, sc, st)
    p_95.update(0.0, sc, st)
    o2 = p_2.get_local_obstacles(st, 0.0)[0]
    o95 = p_95.get_local_obstacles(st, 0.0)[0]
    assert math.isclose(o2.uncertainty_p, 2.0 * 0.04, rel_tol=1e-12)
    assert math.isclose(o95.uncertainty_p, CHI2_3D_95_SCALE * 0.04, rel_tol=1e-12)


def test_p1_tube_hocbf_paradox_resolution():
    """Hover facing an accelerating obstacle at 7.0 m: tube_hocbf fails psi2, decoupled mode passes."""
    bm = BernsteinManifold(horizon=1.6)
    p0 = np.array([0.0, 0.0, 2.2])
    z_hover = np.tile(p0, (5, 1))
    obs = [ObstacleSphere([7.0, 0.0, 2.2], [0.0, 1.0, 0.0], 0.6, max_accel=7.0,
                          uncertainty_p=0.08, uncertainty_v=0.36, latency=0.03)]
    proj_old = SnapHOCBFProjector(bm, drone_radius=0.20, buffer=0.06, gamma1=0.8, gamma2=1.0,
                                  eps_psi=0.005, cert_horizon=0.40, use_accel_tube_in_qp=True,
                                  hocbf_tube_mode="tube_hocbf")
    proj_new = SnapHOCBFProjector(bm, drone_radius=0.20, buffer=0.06, gamma1=0.8, gamma2=1.0,
                                  eps_psi=0.005, cert_horizon=0.40, use_accel_tube_in_qp=True,
                                  hocbf_tube_mode="linear_hocbf_plus_tube_clearance")
    d_old = verify_detailed(proj_old, p0, np.zeros(3), np.zeros(3), z_hover, obs, True, True, True,
                            cert_horizon=0.40, require_continuous_hocbf=True)
    d_new = verify_detailed(proj_new, p0, np.zeros(3), np.zeros(3), z_hover, obs, True, True, True,
                            cert_horizon=0.40, require_continuous_hocbf=True)
    assert d_old["continuous_clearance"] is True
    assert d_old["continuous_hocbf"] is False
    assert d_old["exec_hocbf_certified"] is False
    assert d_new["continuous_clearance"] is True
    assert d_new["continuous_hocbf"] is True
    assert d_new["exec_hocbf_certified"] is True
    assert d_new["exec_horizon_certified"] is True


def test_drift_bounded_snap_metric():
    """W_DB eliminates cubic nullspace drift on dp_x(0.4)>=0.02 while cutting snap energy >7x."""
    bm = BernsteinManifold(horizon=1.6)
    B_04 = _basis_derivative(7, 0.4 / 1.6, 0)
    g = np.kron(B_04[3:][None, :], np.eye(3))[0]
    w_snap = SnapWhitener(bm, lambda_snap=1.0)
    w_db = SnapWhitener(bm, lambda_snap=0.01, lambda_terminal=100.0)
    dz_euclid = (0.02 / float(g @ g)) * g
    v_s = np.linalg.solve(w_snap.W, g)
    dz_snap = (0.02 / float(g @ v_s)) * v_s
    v_d = np.linalg.solve(w_db.W, g)
    dz_db = (0.02 / float(g @ v_d)) * v_d
    assert float(np.linalg.norm(dz_snap.reshape(5, 3)[-1])) > 1.0
    assert float(np.linalg.norm(dz_db.reshape(5, 3)[-1])) < 0.01
    assert float(dz_db @ bm._Q_zz_exact @ dz_db) < float(dz_euclid @ bm._Q_zz_exact @ dz_euclid) / 7.0
    assert w_db.condition_number < w_snap.condition_number / 300.0


def test_evaluator_summary_and_ratios():
    ep = {
        "success": False, "collided": False, "timed_out": False, "truncated": True,
        "deadlock": False, "cert_failure_counts": {"clearance": 7},
        "candidate_valid_ratio_attempted": 0.75,
        "candidate_cert_coverage": 0.5,
        "candidate_valid_ratio_total": 0.375,
        "proj_snap_energy": None,
        "n_nfe_per_plan": [8.0], "n_generated_per_plan": [8.0], "n_certified_per_plan": [4.0],
    }
    summary = summarize_results([ep])
    assert summary["n_episodes"] == 1
    assert summary["truncated_rate"] == 1.0
    assert summary["proj_snap_energy"]["mean"] is None
    assert summary["proj_snap_energy"]["n_valid"] == 0
    assert summary["candidate_valid_ratio_attempted"]["mean"] == 0.75
    assert summary["cert_failure_counts"] == {"clearance": 7}


def test_safeflowmatcher_alg1_vtfd_nfe():
    pol = ConditionalFlowPolicy(action_mode="waypoints", use_snap_whitening=False, norm_mode="isotropic")
    planner = SafeFlowMatcherPlanner(pol, mode="pc_cbf_qp", num_ode_steps=4, pc_steps=6, pc_tw=0.6)
    obs = (np.zeros(16, dtype=np.float32), np.zeros((10, 9), dtype=np.float32))
    st = QuadState(p=np.array([0.0, 0.0, 2.2]))
    ob = [ObstacleSphere([2.0, 0.0, 2.2], np.zeros(3), 0.5, max_accel=0.0, uncertainty_p=0.0, uncertainty_v=0.0)]
    calls = {"n": 0}
    orig = pol.flow.predict_velocity
    def spy(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)
    with patch.object(pol.flow, "predict_velocity", side_effect=spy):
        res = planner.plan(obs, st, ob, np.array([10.0, 0.0, 2.2]), 0.0)
    assert calls["n"] == 6
    assert res.extra["correction_nfe"] == 6
    assert res.extra["n_nfe"] == 14
    assert res.extra["projection"]["slack_weights_last"] == 0.0


def test_nmpc_fallback_backend_honesty():
    planner = NMPCPlanner(backend="casadi")
    if planner.backend == "casadi":
        def boom(*args, **kwargs):
            raise RuntimeError("simulated ipopt failure")
        planner._casadi_solver = boom
    obs = (np.zeros(16, dtype=np.float32), np.zeros((10, 9), dtype=np.float32))
    st = QuadState(p=np.array([0.0, 0.0, 2.2]))
    res = planner.plan(obs, st, [], np.array([5.0, 0.0, 2.2]), 0.0)
    assert res.extra["backend"] != "casadi"
    assert "scipy_lbfgsb" in res.extra["used_backend"]
    assert res.extra["fallback_reason"] is not None


def test_motion_primitives_fields_and_raw_energy():
    planner = MotionPrimitivesSnapHOCBFPlanner(max_outer=8, cert_horizon=0.40, use_accel_tube_in_qp=True)
    obs = (np.zeros(16, dtype=np.float32), np.zeros((10, 9), dtype=np.float32))
    st = QuadState(p=np.array([0.0, 0.0, 2.2]))
    res = planner.plan(obs, st, [], np.array([10.0, 0.0, 2.2]), 0.0,
                       arena_bounds=(np.array([-2.5, -9.0, 0.25]), np.array([30.0, 9.0, 6.5])))
    assert res.extra["n_generated"] == 27
    assert res.extra["n_candidates"] == 27
    assert res.extra["raw_snap_energy"] is not None
    assert math.isfinite(res.extra["raw_snap_energy"])


def test_terminal_drift_bound_and_telemetry():
    """Hard 14-face terminal drift polytope bounds ||Delta p(T)||_2 <= 0.11 for delta_T=0.10."""
    from flatsafeflow.math.dynamic_hocbf import _project_dual
    bm = BernsteinManifold(horizon=1.6)
    B_04 = _basis_derivative(7, 0.4 / 1.6, 0)
    g = np.kron(B_04[3:][None, :], np.eye(3))[0]
    proj_unbounded = SnapHOCBFProjector(bm, lambda_snap=1.0)
    proj_bounded = SnapHOCBFProjector(bm, lambda_snap=1.0, terminal_drift_bound=0.10)
    z_pred = np.zeros(15, dtype=np.float64)
    G_u, b_u = g[None, :], np.array([0.02], dtype=np.float64)
    zu, _ = _project_dual(G_u, b_u, z_pred, proj_unbounded.W,
                          W_sqrt=proj_unbounded.whitener.W_sqrt,
                          W_inv_sqrt=proj_unbounded.whitener.W_inv_sqrt)
    assert float(np.linalg.norm(zu.reshape(5, 3)[-1])) > 1.0
    from flatsafeflow.math.dynamic_hocbf import _TERM_POLYTOPE_NORMALS
    G_term = np.zeros((len(_TERM_POLYTOPE_NORMALS), 15), dtype=np.float64)
    G_term[:, 12:15] = -_TERM_POLYTOPE_NORMALS
    b_term = -0.10 * np.ones(len(_TERM_POLYTOPE_NORMALS), dtype=np.float64)
    zb, info_b = _project_dual(np.vstack([G_u, G_term]), np.concatenate([b_u, b_term]),
                               z_pred, proj_bounded.W,
                               W_sqrt=proj_bounded.whitener.W_sqrt,
                               W_inv_sqrt=proj_bounded.whitener.W_inv_sqrt)
    assert info_b["feasible"] is True
    assert float(np.linalg.norm(zb.reshape(5, 3)[-1])) <= 0.11
    # Verify project() reports exact proj_terminal_drift_m and honors the 14-face polytope
    # (exact circumradius sqrt(3/2)*delta_T ~= 1.225*delta_T; unbounded Snap(1.0) drifts >4 m).
    p0 = np.array([5.0, 0.0, 2.2])
    v0 = np.array([0.0, 1.0, 0.0])
    z0 = _controls_for_poly(bm, p0, v0, np.zeros(3))
    obs = [ObstacleSphere([5.15, 0.75, 2.2], np.zeros(3), 0.25, max_accel=0.0,
                          uncertainty_p=0.0, uncertainty_v=0.0, latency=0.0)]
    zp, pinfo = proj_bounded.project(p0, v0, np.zeros(3), z0, obs,
                                     use_inter_sample_margin=False, max_outer=15)
    zu2, uinfo2 = proj_unbounded.project(p0, v0, np.zeros(3), z0, obs,
                                         use_inter_sample_margin=False, max_outer=15)
    actual_drift = float(np.linalg.norm(zp[-1] - z0[-1]))
    assert math.isclose(pinfo["proj_terminal_drift_m"], actual_drift, rel_tol=1e-12, abs_tol=1e-12)
    assert pinfo["solver_feasible"] is True
    assert uinfo2["solver_feasible"] is True
    assert uinfo2["proj_terminal_drift_m"] > 1.0
    assert actual_drift <= 1.25 * 0.10


def test_check_full_horizon_equivalence():
    bm = BernsteinManifold(horizon=1.6)
    proj = SnapHOCBFProjector(bm, drone_radius=0.20, buffer=0.06, cert_horizon=0.40,
                              use_accel_tube_in_qp=True)
    p0 = np.array([0.0, 0.0, 2.2])
    z = np.tile(p0, (5, 1))
    obs = [ObstacleSphere([7.0, 0.0, 2.2], [0.0, 1.0, 0.0], 0.6, max_accel=2.0,
                          uncertainty_p=0.08, uncertainty_v=0.36, latency=0.03)]
    d_full = verify_detailed(proj, p0, np.zeros(3), np.zeros(3), z, obs, True, True, True,
                             cert_horizon=0.40, check_full_horizon=True)
    d_fast = verify_detailed(proj, p0, np.zeros(3), np.zeros(3), z, obs, True, True, True,
                             cert_horizon=0.40, check_full_horizon=False)
    for key in ("exec_geom_certified", "exec_hocbf_certified", "exec_horizon_certified",
                "continuous_envelope", "continuous_clearance", "continuous_hocbf"):
        assert d_fast[key] == d_full[key]
    assert d_fast["full_horizon_certified"] is None
    assert d_full["full_horizon_certified"] is not None


def test_nnls_ldp_matches_convex_qp():
    from flatsafeflow.math.dynamic_hocbf import _project_dual
    bm = BernsteinManifold(horizon=1.6)
    rng = np.random.default_rng(42)
    G = rng.normal(size=(12, 15))
    z_pred = rng.normal(size=15)
    b = G @ z_pred + rng.uniform(-0.5, 0.5, size=12)
    for lam in (0.0, 1.0):
        w = SnapWhitener(bm, lambda_snap=lam)
        z, info = _project_dual(G, b, z_pred, w.W,
                                W_sqrt=w.W_sqrt, W_inv_sqrt=w.W_inv_sqrt)
        assert info["feasible"] is True
        assert info["max_violation"] <= 1e-6
        # Check KKT stationarity residual: W(z - z_pred) = G^T lam, lam >= 0
        act = np.abs(G @ z - b) <= 1e-5
        if np.any(act):
            grad = w.W @ (z - z_pred)
            lam_est, *_ = np.linalg.lstsq(G[act].T, grad, rcond=None)
            res = np.linalg.norm(G[act].T @ lam_est - grad) / max(np.linalg.norm(grad), 1.0)
            assert res < 1e-4
            assert float(np.min(lam_est)) >= -1e-4
