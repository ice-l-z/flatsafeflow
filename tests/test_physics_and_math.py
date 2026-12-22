"""CPU-only verification of proposal Sections 2--3 (Theorems 1--3)."""
import math

import time

import numpy as np
import pytest
import torch

from flatsafeflow.physics import SE3Controller, SE3Gains
from flatsafeflow.physics.quadrotor_6dof import (
    M_alloc, M_alloc_inv, QuadParams, QuadState, WindField, QuadrotorDynamics,
    quat_to_rotmat, rotmat_to_quat, quat_multiply, quat_to_euler_zyx,
    quat_wxyz_to_xyzw, quat_xyzw_to_wxyz,
    yaw_from_quat, world_to_ego_yaw, ego_yaw_to_world,
)
from flatsafeflow.math.bernstein import BernsteinManifold, SnapWhitener, evaluate_trajectory, _basis_derivative
from flatsafeflow.math.dynamic_hocbf import (
    ObstacleSphere, SnapHOCBFProjector, EuclideanWaypointCBF, ReactiveHOCBFController,
    evaluate_dynamic_hocbf, dynamic_hocbf_gradients, inter_sample_margin,
    h_second_derivative_bound, box_to_closest_sphere, capsule_to_closest_sphere,
)


def test_rotation_quaternion_euler_roundtrip():
    rng = np.random.default_rng(42)
    for _ in range(100):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = quat_to_rotmat(q)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)
        q2 = rotmat_to_quat(R)
        assert np.allclose(quat_to_rotmat(q2), R, atol=1e-12)
        roll, pitch, yaw = quat_to_euler_zyx(q)
        cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                                  math.sin(pitch), math.cos(yaw), math.sin(yaw))
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        assert np.allclose(Rz @ Ry @ Rx, R, atol=1e-12)
        assert yaw_from_quat(q) == pytest.approx(yaw, abs=1e-12)


def test_enu_flu_yaw_transforms():
    rng = np.random.default_rng(5)
    points = rng.normal(size=(20, 3))
    yaw = 0.73
    assert np.allclose(world_to_ego_yaw(ego_yaw_to_world(points, yaw), yaw), points)
    assert np.allclose(quat_to_rotmat([1, 0, 0, 0]), np.eye(3))
    body_forward = quat_to_rotmat([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]) @ [1, 0, 0]
    assert np.allclose(body_forward, [math.cos(yaw), math.sin(yaw), 0])


def test_hover_equilibrium_and_telemetry():
    params = QuadParams()
    dynamics = QuadrotorDynamics(params, QuadState(), WindField(sigma=0.0))
    initial = dynamics.state.copy()
    for _ in range(400):
        telemetry = dynamics.step(np.full(4, 9.81 / 4))
    assert np.linalg.norm(dynamics.state.p - initial.p) < 1e-10
    assert np.linalg.norm(dynamics.state.v) < 1e-10
    assert np.linalg.norm(dynamics.state.omega) < 1e-10
    assert np.linalg.norm(dynamics.state.q) == pytest.approx(1.0, abs=1e-14)
    assert telemetry.tilt_rad == pytest.approx(0.0, abs=1e-12)
    assert np.linalg.norm(telemetry.world_accel) < 1e-12
    assert not telemetry.rotor_saturated
    assert not telemetry.is_flipped


def test_allocation_inverse_and_sign_physics():
    params = QuadParams()
    assert np.allclose(M_alloc @ M_alloc_inv, np.eye(4), atol=1e-12)
    # The proposal prints +16 d^2 c_tau, but its explicitly specified matrix
    # has determinant -16 d^2 c_tau. Preserve the matrix verbatim and verify
    # the exact determinant magnitude/sign of those entries.
    assert np.linalg.det(M_alloc) == pytest.approx(-16 * params.d ** 2 * params.yaw_drag_to_thrust)
    hover = np.full(4, 9.81 / 4)
    cases = [
        ([0, 0.02, 0, 0], [0, 3], [1, 2]),   # positive roll torque: FL/RR thrusters
        ([0, 0, 0.02, 0], [2, 3], [0, 1]),   # positive pitch torque: RL/RR thrusters
        ([0, 0, 0, 0.002], [1, 3], [0, 2]),  # positive yaw torque: FR/RR thrusters
    ]
    for wrench, larger, smaller in cases:
        f = params.M_alloc_inv @ (np.array(wrench) + np.array([9.81, 0, 0, 0]))
        assert np.all(f[larger] > f[smaller])
        assert np.allclose(M_alloc @ f, np.array(wrench) + [9.81, 0, 0, 0])


def test_ou_wind_deterministic():
    a = WindField(sigma=1.0, tau=0.8, seed=123)
    b = WindField(sigma=1.0, tau=0.8, seed=123)
    for i in range(1, 100):
        assert np.array_equal(a.sample(t=i * 0.005), b.sample(t=i * 0.005))
    assert np.linalg.norm(a.sample(t=0.5)) > 0.0
    with pytest.raises(ValueError):
        a.sample(t=0.4)


def _reference(t, kind="figure8"):
    if kind == "hover":
        p = np.array([0.0, 0.0, 2.0])
        return p, np.zeros(3), np.zeros(3), np.zeros(3), 0.0, 0.0
    w = 0.8 if kind == "figure8" else 1.0
    if kind == "figure8":
        p = np.array([1.2 * math.sin(w * t), 0.75 * math.sin(2 * w * t), 2.0 + 0.3 * math.sin(0.7 * t)])
        v = np.array([1.2 * w * math.cos(w * t), 1.5 * w * math.cos(2 * w * t), 0.21 * math.cos(0.7 * t)])
        a = np.array([-1.2 * w ** 2 * math.sin(w * t), -3.0 * w ** 2 * math.sin(2 * w * t), -0.147 * math.sin(0.7 * t)])
        j = np.array([-1.2 * w ** 3 * math.cos(w * t), -6.0 * w ** 3 * math.cos(2 * w * t), -0.1029 * math.cos(0.7 * t)])
    else:
        p = np.array([1.1 * math.sin(w * t), 0.65 * math.sin(2 * w * t), 2.0 + 0.25 * math.sin(3 * w * t)])
        v = np.array([1.1 * w * math.cos(w * t), 1.3 * w * math.cos(2 * w * t), 0.75 * w * math.cos(3 * w * t)])
        a = np.array([-1.1 * w ** 2 * math.sin(w * t), -2.6 * w ** 2 * math.sin(2 * w * t), -2.25 * w ** 2 * math.sin(3 * w * t)])
        j = np.array([-1.1 * w ** 3 * math.cos(w * t), -5.2 * w ** 3 * math.cos(2 * w * t), -6.75 * w ** 3 * math.cos(3 * w * t)])
    return p, v, a, j, 0.2 * math.sin(0.5 * t), 0.1 * math.cos(0.5 * t)


def _closed_loop(kind, seconds=12.0, wind_sigma=0.8):
    params = QuadParams()
    controller = SE3Controller(params)
    dynamics = QuadrotorDynamics(params, QuadState(p=np.array([0.0, 0.0, 2.0])), WindField(sigma=wind_sigma, seed=7))
    errors, tilts, flips, saturated = [], [], 0, 0
    n = int(seconds / params.dt)
    for i in range(n):
        t = i * params.dt
        ref = _reference(t, kind)
        f_cmd, _ = controller.compute(dynamics.state, *ref[:6])
        telemetry = dynamics.step(f_cmd)
        if t >= 1.0:
            errors.append(np.linalg.norm(dynamics.state.p - ref[0]))
            tilts.append(telemetry.tilt_rad)
        flips += int(telemetry.is_flipped)
        saturated += int(telemetry.rotor_saturated)
    return np.asarray(errors), np.asarray(tilts), flips, saturated


def test_se3_hover_under_wind():
    errors, tilts, flips, saturated = _closed_loop("hover")
    assert np.sqrt(np.mean(errors ** 2)) < 0.05
    assert errors.max() < 0.15
    assert flips == 0


@pytest.mark.parametrize("kind", ["figure8", "lissajous"])
def test_se3_3d_tracking(kind):
    errors, tilts, flips, saturated = _closed_loop(kind)
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    assert rmse < 0.12
    assert errors.max() < 0.4
    assert flips == 0


def _manifold_inputs():
    manifold = BernsteinManifold()
    p0 = np.array([0.2, -0.3, 1.5])
    v0 = np.array([0.4, 0.1, -0.2])
    a0 = np.array([0.3, -0.1, 0.0])
    z = np.array([[0.4, -0.1, 1.8], [0.8, 0.3, 2.0], [1.0, 0.7, 2.1],
                  [0.5, 0.9, 2.2], [-0.2, 0.4, 2.0]])
    return manifold, p0, v0, a0, z


def test_bernstein_c2_boundary_continuity():
    manifold, p0, v0, a0, z = _manifold_inputs()
    p, v, a, j, s = manifold.evaluate(p0, v0, a0, z, 0.0)
    assert np.allclose(p, p0, atol=1e-12)
    assert np.allclose(v, v0, atol=1e-12)
    assert np.allclose(a, a0, atol=1e-12)
    out = evaluate_trajectory(p0, v0, a0, z, 0.0, horizon=1.6)
    assert np.allclose(out[0], p0, atol=1e-12)


def test_bernstein_finite_difference_derivatives():
    manifold, p0, v0, a0, z = _manifold_inputs()
    t, h = 0.71, 1e-5
    p, v, a, j, s = manifold.evaluate(p0, v0, a0, z, t)
    pm, vm, am, jm, sm = manifold.evaluate(p0, v0, a0, z, t - h)
    pp, vp, ap, jp, sp = manifold.evaluate(p0, v0, a0, z, t + h)
    assert np.max(np.abs((pp - pm) / (2 * h) - v)) < 1e-6
    assert np.max(np.abs((vp - vm) / (2 * h) - a)) < 1e-6
    assert np.max(np.abs((ap - am) / (2 * h) - j)) < 1e-6
    assert np.max(np.abs((jp - jm) / (2 * h) - s)) < 1e-6


def test_snap_hessian_spd_and_quadrature_energy():
    manifold, p0, v0, a0, z = _manifold_inputs()
    eig = np.linalg.eigvalsh(manifold.Q_zz)
    assert eig[0] > 0.0
    assert np.allclose(manifold.Q_zz, manifold.Q_zz.T, atol=1e-14)
    qz, Q, q0 = manifold.snap_energy_components(p0, v0, a0, z)
    zf = z.reshape(-1)
    quadratic = zf @ Q @ zf + 2 * qz @ zf + q0
    assert quadratic == pytest.approx(manifold.snap_energy(p0, v0, a0, z, 200), rel=1e-12)
    # Independent dense integration at 1001 samples (O(h^2) trapezoid error).
    t = np.linspace(0, 1.6, 1001)
    snaps = manifold.evaluate(p0, v0, a0, z, t)[4]
    dense = np.trapezoid(np.sum(snaps ** 2, axis=1), t)
    assert quadratic == pytest.approx(dense, rel=1e-5)
    # Symmetric finite-difference check of the Hessian itself.
    rng = np.random.default_rng(1)
    u = rng.normal(size=15)
    u /= np.linalg.norm(u)
    h = 1e-4
    zp = z + h * u.reshape(5, 3)
    zm = z - h * u.reshape(5, 3)
    fd = (manifold.snap_energy(p0, v0, a0, zp) - 2 * manifold.snap_energy(p0, v0, a0, z)
          + manifold.snap_energy(p0, v0, a0, zm)) / h ** 2
    # For E(z) = z^T Q z + 2 q_z^T z + q_0, the exact Hessian is 2 Q.
    assert fd == pytest.approx(2.0 * (u @ Q @ u), rel=1e-6)


def test_bernstein_torch_batch_and_gradients():
    manifold, p0, v0, a0, z = _manifold_inputs()
    zt = torch.tensor(np.stack([z, 2 * z]), dtype=torch.float64, requires_grad=True)
    t = torch.linspace(0, 1.6, 17, dtype=torch.float64)
    outputs = manifold.evaluate(torch.tensor(p0), torch.tensor(v0), torch.tensor(a0), zt, t)
    assert all(o.shape == (2, 17, 3) for o in outputs)
    loss = sum(o.square().sum() for o in outputs)
    loss.backward()
    assert zt.grad is not None and torch.isfinite(zt.grad).all()
    np_out = manifold.evaluate(p0, v0, a0, z, t)
    assert np.allclose(outputs[0][0].detach().numpy(), np_out[0], atol=1e-12)
    assert torch.autograd.gradcheck(
        lambda zz: manifold.evaluate(torch.tensor(p0), torch.tensor(v0), torch.tensor(a0), zz, 0.4)[0],
        (torch.tensor(z, dtype=torch.float64, requires_grad=True),), eps=1e-6, atol=1e-5)


def test_bernstein_fit_free_points():
    manifold = BernsteinManifold()
    times = np.linspace(0, 1.6, 30)
    waypoints = np.column_stack([np.sin(times), 0.3 * np.sin(2 * times), 2.0 + 0.1 * np.cos(times)])
    p0 = waypoints[0].copy()
    v0 = np.array([1.0, 0.6, 0.0])
    a0 = np.array([0.0, 0.0, -0.1])
    z = manifold.fit_free_control_points(p0, v0, a0, waypoints, times, snap_reg=1e-6)
    p = manifold.evaluate(p0, v0, a0, z, times)[0]
    assert np.sqrt(np.mean((p - waypoints) ** 2)) < 0.03
    assert z.shape == (5, 3)


def _gradient_problem():
    manifold, p0, v0, a0, z = _manifold_inputs()
    obstacle = ObstacleSphere(np.array([0.8, 0.2, 1.8]), np.array([0.3, -0.2, 0.0]),
                              0.15, max_accel=1.0, uncertainty_v=0.15)
    return manifold, p0, v0, a0, z, obstacle, 0.63


@pytest.mark.parametrize("quantity,index", [("h", 0), ("h_dot", 1), ("h_ddot", 2), ("psi2", 3)])
def test_dynamic_hocbf_analytic_gradients(quantity, index):
    manifold, p0, v0, a0, z, obstacle, t = _gradient_problem()
    grads = dynamic_hocbf_gradients(manifold, p0, v0, a0, z, obstacle, t)
    analytic = grads[index]
    fd = np.zeros(15)
    h = 1e-6
    for i in range(15):
        zp, zm = z.copy(), z.copy()
        zp.reshape(-1)[i] += h
        zm.reshape(-1)[i] -= h
        def value(zz):
            p, v, a, _, _ = manifold.evaluate(p0, v0, a0, zz, t)
            bar = evaluate_dynamic_hocbf(p, v, a, obstacle, t)
            return (bar.h, bar.h_dot, bar.h_ddot, bar.psi2)[index]
        fd[i] = (value(zp) - value(zm)) / (2 * h)
    assert np.max(np.abs(analytic - fd)) < 1e-5
    fd_hddot = np.zeros(15)
    for i in range(15):
        zp, zm = z.copy(), z.copy()
        zp.reshape(-1)[i] += h
        zm.reshape(-1)[i] -= h
        def hddot_value(zz):
            return evaluate_dynamic_hocbf(*manifold.evaluate(p0, v0, a0, zz, t)[:3], obstacle, t).h_ddot
        fd_hddot[i] = (hddot_value(zp) - hddot_value(zm)) / (2 * h)
    assert np.max(np.abs(grads[2] - fd_hddot)) < 1e-5


def test_barrier_exact_formulas_and_helpers():
    p, v, a = np.array([2.0, 0.0, 1.0]), np.array([0.5, 0.0, 0.0]), np.array([0.0, 0.2, 0.0])
    obstacle = ObstacleSphere(np.zeros(3), np.array([0.1, 0.0, 0.0]), 0.2,
                              max_accel=0.7, uncertainty_v=0.15)
    t = 0.4
    d, dv = p - obstacle.position(t), v - obstacle.vel
    R = obstacle.inflated_radius(t, 0.1, 0.05)
    bar = evaluate_dynamic_hocbf(p, v, a, obstacle, t, drone_radius=0.1, buffer=0.05)
    expected_h = d @ d - R ** 2
    expected_hd = 2 * d @ dv - 2 * R * 0.15
    expected_hdd = 2 * dv @ dv + 2 * d @ a - 2 * 0.15 ** 2
    assert bar.h == pytest.approx(expected_h)
    assert bar.h_dot == pytest.approx(expected_hd)
    assert bar.h_ddot == pytest.approx(expected_hdd)
    assert bar.psi2 == pytest.approx(expected_hdd + 2 * expected_hd + expected_h)
    L2 = h_second_derivative_bound(8.0, obstacle, 15.0, 3.0)
    assert L2 == pytest.approx(2 * (8 + np.linalg.norm(obstacle.vel)) ** 2 + 2 * 3 * (15 + 0.7) + 2 * 0.15 ** 2)
    assert inter_sample_margin(0.005, 8.0, obstacle, 15.0, 3.0) == pytest.approx(0.005 ** 2 * L2 / 8)
    assert box_to_closest_sphere(np.zeros(3), [0.2, 0.3, 0.6]).radius == pytest.approx(0.7)
    spheres = capsule_to_closest_sphere([0, 0, 0], [2, 0, 0], 0.25)
    assert len(spheres) >= 4
    assert spheres[0].pos[0] == 0.0 and spheres[-1].pos[0] == 2.0


def _crossing_problem():
    manifold = BernsteinManifold(horizon=1.6)
    p0, v0, a0 = np.array([0.0, 0.0, 1.5]), np.zeros(3), np.zeros(3)
    # A straight nominal trajectory passes through this crossing at t=1.25 s.
    z = np.tile(np.array([0.0, 0.0, 1.5]), (5, 1))
    obstacle = ObstacleSphere(np.array([0.0, -5.0, 1.5]), np.array([0.0, 4.0, 0.0]),
                              0.15, max_accel=0.0, uncertainty_v=0.15)
    projector = SnapHOCBFProjector(manifold, lambda_snap=1.0, v_max=8.0, a_max=15.0,
                                   z_min=0.4, z_max=10.0, dt=0.005,
                                   drone_radius=0.1, buffer=0.0, active_distance=3.0)
    return manifold, p0, v0, a0, z, obstacle, projector


def _dense_min_h(manifold, p0, v0, a0, z, obstacle, dt=0.005):
    t = np.linspace(0.0, manifold.horizon, int(manifold.horizon / dt) + 1)
    p, v, a, _, _ = manifold.evaluate(p0, v0, a0, z, t)
    d = p - obstacle.position(t)
    R = obstacle.inflated_radius(t, 0.1, 0.0)
    return float(np.min(np.sum(d ** 2, axis=1) - R ** 2)), p, v, a, t


def test_theorem2_continuous_time_safety_and_jerk_ablations():
    manifold, p0, v0, a0, z, obstacle, projector = _crossing_problem()
    assert _dense_min_h(manifold, p0, v0, a0, z, obstacle)[0] < -0.1
    start = time.perf_counter()
    projected, info = projector.project(p0, v0, a0, z, [obstacle])
    projection_ms = 1000.0 * (time.perf_counter() - start)
    assert info["feasible"]
    assert projection_ms < 150.0  # cold-start symmetric head-on crossing in pure Python SLSQP
    min_h, p, v, a, t = _dense_min_h(manifold, p0, v0, a0, projected, obstacle)
    assert min_h >= -1e-8, min_h
    assert info["max_violation"] < 1e-6
    dense_p, dense_v, dense_a, dense_j, _ = manifold.evaluate(p0, v0, a0, projected, t)
    snap_peak_jerk = float(np.max(np.linalg.norm(dense_j, axis=1)))
    # Verify margins and psi2 at every enforceable knot (t_k > 0; t_0 is C2-anchored).
    for tk in projector.times[1:]:
        pk, vk, ak, _, _ = manifold.evaluate(p0, v0, a0, projected, tk)
        bar = evaluate_dynamic_hocbf(pk, vk, ak, obstacle, tk, drone_radius=0.1, buffer=0.0)
        assert bar.h >= inter_sample_margin(projector.dt_col, 8.0, obstacle, 15.0, 3.0) - 1e-7
        assert bar.psi2 >= 0.01 - 1e-7
    # Euclidean ablation remains feasible but produces substantially more jerk.
    euclid, _ = projector.project(p0, v0, a0, z, [obstacle], use_snap_metric=False)
    euclid_j = manifold.evaluate(p0, v0, a0, euclid, t)[3]
    euclid_peak_jerk = float(np.max(np.linalg.norm(euclid_j, axis=1)))
    assert _dense_min_h(manifold, p0, v0, a0, euclid, obstacle)[0] >= -1e-7
    assert snap_peak_jerk < euclid_peak_jerk
    # Fair discrete waypoint baseline: first-order static projection only.
    waypoint_times = np.arange(0.0, 1.6 + 1e-9, 0.05)
    W = np.tile([0.0, 0.0, 1.5], (len(waypoint_times), 1))
    safe_W, waypoint_info = EuclideanWaypointCBF(drone_radius=0.1, buffer=0.0).project(W, [obstacle])
    assert waypoint_info["feasible"]
    # Interpolate the projected waypoints densely for the collision comparison.
    dense_W = np.column_stack([np.interp(t, waypoint_times, safe_W[:, k]) for k in range(3)])
    R = obstacle.inflated_radius(t, 0.1, 0.0)
    d = dense_W - obstacle.position(t)
    baseline_min_h = float(np.min(np.sum(d ** 2, axis=1) - R ** 2))
    assert baseline_min_h < 0.0 and baseline_min_h < min_h + 1e-6  # static baseline tunnels into moving obstacle


def test_static_ablation_and_reactive_filter():
    manifold, p0, v0, a0, z, obstacle, projector = _crossing_problem()
    static, _ = projector.project(p0, v0, a0, z, [obstacle], use_dynamic_hocbf=False,
                                   use_inter_sample_margin=False)
    p, v, a, _, _ = manifold.evaluate(p0, v0, a0, static, 0.6)
    obstacle_static = ObstacleSphere(obstacle.pos, np.zeros(3), obstacle.radius)
    bar = evaluate_dynamic_hocbf(p, v, a, obstacle_static, 0.6, drone_radius=0.1, buffer=0.0)
    assert bar.h >= -1e-7
    reactive = ReactiveHOCBFController(drone_radius=0.1, buffer=0.0)
    p_near = np.array([0.0, -0.8, 1.5])
    v_near = np.zeros(3)
    a_safe, info = reactive.filter(p_near, v_near, np.array([0.0, 2.0, 0.0]), [obstacle], 1.05)
    assert info["modified"]
    bar = evaluate_dynamic_hocbf(p_near, v_near, a_safe, obstacle, 1.05, drone_radius=0.1, buffer=0.0)
    assert bar.psi2 >= 0.01 - 1e-6


def test_aggressive_bernstein_tracking():
    manifold = BernsteinManifold()
    params = QuadParams()
    controller = SE3Controller(params)
    dynamics = QuadrotorDynamics(params, QuadState(p=np.array([0.0, 0.0, 2.0])))
    p0 = dynamics.state.p.copy()
    v0, a0 = np.zeros(3), np.zeros(3)
    # Agile curved Bernstein maneuver inside the quadrotor thrust envelope.
    z = np.array([[0.25, 0.05, 2.0], [0.65, 0.30, 2.05], [0.75, 0.65, 2.15],
                  [0.20, 0.70, 2.20], [-0.25, 0.35, 2.05]])
    errors, flips = [], 0
    for i in range(int(1.6 / params.dt)):
        t = i * params.dt
        p, v, a, j, _ = manifold.evaluate(p0, v0, a0, z, t)
        psi = 0.2 * math.sin(t)
        f_cmd, _ = controller.compute(dynamics.state, p, v, a, j, psi, 0.2 * math.cos(t))
        telemetry = dynamics.step(f_cmd)
        flips += int(telemetry.is_flipped)
        if t >= 0.2:
            errors.append(np.linalg.norm(dynamics.state.p - p))
    assert np.sqrt(np.mean(np.asarray(errors) ** 2)) < 0.15
    assert flips == 0


def test_snap_whitener_isometry_and_torch_autograd():
    manifold, _, _, _, z = _manifold_inputs()
    whitener = manifold.make_whitener(lambda_snap=0.7)
    assert isinstance(whitener, SnapWhitener)
    np.testing.assert_allclose(whitener.W_sqrt @ whitener.W_sqrt, whitener.W, atol=1e-10)
    np.testing.assert_allclose(whitener.W_sqrt @ whitener.W_inv_sqrt, np.eye(15), atol=1e-10)
    np.testing.assert_allclose(whitener.W_inv_sqrt @ whitener.W_sqrt, np.eye(15), atol=1e-10)
    rng = np.random.default_rng(19)
    z1, z2 = rng.normal(size=(2, 15))
    metric_distance = np.sqrt((z1 - z2) @ whitener.W @ (z1 - z2))
    assert whitener.metric_norm(z1 - z2) == pytest.approx(metric_distance, abs=1e-10)
    assert np.linalg.norm(whitener.whiten(z1) - whitener.whiten(z2)) == pytest.approx(metric_distance, abs=1e-10)
    assert np.linalg.norm(whitener.whiten(z1)) == pytest.approx(whitener.metric_norm(z1), abs=1e-10)
    G = rng.normal(size=(7, 15))
    np.testing.assert_allclose(whitener.whiten_constraints(G), G @ whitener.W_inv_sqrt, atol=1e-12)
    for shape in ((15,), (5, 3), (4, 15), (4, 5, 3)):
        value = rng.normal(size=shape)
        whitened = whitener.whiten(value)
        assert whitened.shape == shape
        np.testing.assert_allclose(whitener.unwhiten(whitened), value, atol=1e-10)
    zt = torch.tensor(z, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(whitener.whiten, (zt,), eps=1e-6, atol=1e-5)
    assert torch.autograd.gradcheck(whitener.unwhiten, (zt,), eps=1e-6, atol=1e-5)
    whitened = whitener.whiten(zt)
    assert whitened.dtype == zt.dtype and whitened.device == zt.device
    whitened.square().sum().backward()
    expected_grad = (2 * zt.detach().numpy().reshape(15) @ whitener.W).reshape(5, 3)
    torch.testing.assert_close(zt.grad, torch.tensor(expected_grad, dtype=zt.dtype), atol=1e-10, rtol=1e-10)


def test_latency_and_pos_noise_dhocbf_gradients():
    manifold, p0, v0, a0, z, _, t = _gradient_problem()
    obstacle = ObstacleSphere(np.array([0.8, 0.2, 1.8]), np.array([0.3, -0.2, 0.0]),
                              0.15, max_accel=1.0, uncertainty_v=0.30,
                              uncertainty_p=0.08, latency=0.04)
    np.testing.assert_allclose(obstacle.position(t), obstacle.pos + obstacle.vel * (t + 0.04))
    expected_radius = 0.15 + 0.15 + 0.05 + 0.08 + 0.30 * (t + 0.04)
    assert obstacle.inflated_radius(t) == pytest.approx(expected_radius)
    times = np.array([0.2, 0.4, 0.6])
    assert obstacle.position(times).shape == (3, 3)
    assert obstacle.inflated_radius(times).shape == (3,)
    grads = dynamic_hocbf_gradients(manifold, p0, v0, a0, z, obstacle, t)
    assert all(g.shape == (15,) for g in grads)
    for index, analytic in enumerate(grads):
        fd = np.zeros(15)
        step = 1e-6
        for i in range(15):
            zp, zm = z.copy(), z.copy()
            zp.reshape(-1)[i] += step
            zm.reshape(-1)[i] -= step
            def value(zz):
                return (evaluate_dynamic_hocbf(*manifold.evaluate(p0, v0, a0, zz, t)[:3],
                                               obstacle, t).h,
                        evaluate_dynamic_hocbf(*manifold.evaluate(p0, v0, a0, zz, t)[:3],
                                               obstacle, t).h_dot,
                        evaluate_dynamic_hocbf(*manifold.evaluate(p0, v0, a0, zz, t)[:3],
                                               obstacle, t).h_ddot,
                        evaluate_dynamic_hocbf(*manifold.evaluate(p0, v0, a0, zz, t)[:3],
                                               obstacle, t).psi2)[index]
            fd[i] = (value(zp) - value(zm)) / (2 * step)
        assert np.max(np.abs(analytic - fd)) < 1e-6


def test_snap_projector_ablation_flags():
    manifold = BernsteinManifold()
    p0, v0, a0 = np.array([0.0, 0.0, 1.5]), np.zeros(3), np.zeros(3)
    z = np.tile(np.array([0.0, 0.0, 1.5]), (5, 1))
    obstacle = ObstacleSphere(np.array([0.0, -4.0, 1.5]), np.array([0.0, 3.0, 0.0]),
                              0.15, max_accel=0.0, uncertainty_v=0.30,
                              uncertainty_p=0.08, latency=0.04)
    projector = SnapHOCBFProjector(manifold, drone_radius=0.1, buffer=0.0)
    for flags in ({}, {"use_snap_metric": False}, {"use_dynamic_hocbf": False},
                  {"use_inter_sample_margin": False}):
        projected, info = projector.project(p0, v0, a0, z, [obstacle], **flags)
        assert projected.shape == (5, 3) and np.isfinite(projected).all()
        if flags.get("use_snap_metric", True):
            assert info["feasible"], f"Failed for flags={flags}: {info}"
            assert info["max_violation"] < 1e-6
            for tk in projector.times[1:]:
                bar = evaluate_dynamic_hocbf(*manifold.evaluate(p0, v0, a0, projected, tk)[:3],
                                             obstacle, tk, drone_radius=0.1, buffer=0.0)
                assert bar.h >= -1e-7
                if flags.get("use_dynamic_hocbf", True):
                    eps = inter_sample_margin(projector.dt_col, projector.v_max, obstacle,
                                              projector.a_max, projector.active_distance)
                    if flags.get("use_inter_sample_margin", True):
                        assert bar.h >= eps - 1e-7
                    assert bar.psi2 >= projector.eps_psi - 1e-7
