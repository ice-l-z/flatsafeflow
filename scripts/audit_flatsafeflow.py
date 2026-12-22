"""Read-only witnesses for the FlatSafeFlow review, 2026-12-20.

Run with the project's Windows conda Python and -I -B. Does not start a
simulator, import PyTorch, train, touch the project, or call pytest.
Each FAIL is a reproducible violation of the named property. Absence of a
witness is not a proof. Pass --strict to return exit code 1 for any FAIL.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
dll_handles = []
if os.name == "nt":
    dll_bin = Path(sys.executable).parent / "Library" / "bin"
    if dll_bin.is_dir():
        os.environ["PATH"] = str(dll_bin) + os.pathsep + os.environ["PATH"]
        dll_handles.append(os.add_dll_directory(str(dll_bin)))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path,
                    default=Path(__file__).resolve().parents[1])
parser.add_argument("--strict", action="store_true")
args = parser.parse_args()
src = args.root.resolve() / "src" / "flatsafeflow"
if not (src / "math" / "dynamic_hocbf.py").is_file():
    parser.error("Specify --root pointing to the FlatSafeFlow project.")
sys.path.insert(0, str(src.parent))

import numpy as np
import scipy
from flatsafeflow.math.bernstein import BernsteinManifold
from flatsafeflow.math.dynamic_hocbf import (
    ObstacleSphere, SnapHOCBFProjector, evaluate_dynamic_hocbf,
)
from flatsafeflow.physics.quadrotor_6dof import QuadState
from flatsafeflow.physics.se3_controller import SE3Controller


def load_source(name, relpath):
    # Avoid importing the simulator and the full planners package.
    spec = importlib.util.spec_from_file_location(name, src / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sc = load_source("flatsafeflow.env.scenarios", "env/scenarios.py")
perception = load_source("flatsafeflow.env.perception", "env/perception.py")
bm = BernsteinManifold()
zero = np.zeros(3)
failed = []
print("Python", sys.version.split()[0], "NumPy", np.__version__, "SciPy", scipy.__version__)
for path in ("math/bernstein.py", "math/dynamic_hocbf.py", "env/perception.py",
             "env/scenarios.py", "physics/se3_controller.py", "planners/base.py"):
    if (src / path).is_file():
        print(path, hashlib.sha256((src / path).read_bytes()).hexdigest()[:12])


def check(name, good, detail):
    print("PASS" if good else "FAIL", name, "|", detail)
    if not good:
        failed.append(name)


def controls(p, v, a):
    """Exact degree-7 representation of p + vt + a t^2/2."""
    i = np.arange(3, 8, dtype=float)[:, None]
    return p + i * bm.horizon * v / 7 + i * (i - 1) * bm.horizon**2 * a / 84


def project(name, projector, p0, v0, a0, z, obs):
    sol, info = projector.project(p0, v0, a0, z, obs)
    print(name, "feasible", info["feasible"], "max_violation", info["max_violation"],
          "max_control_change", np.max(np.abs(sol - z)))
    return sol, info["feasible"]


def configured():
    return SnapHOCBFProjector(bm, v_max=8., a_max=16., z_min=.55, z_max=5.9,
                              drone_radius=.20, buffer=.06, gamma1=.8, gamma2=1.,
                              eps_psi=.005)


def scene(boxes=(), dynamic=()):
    return SimpleNamespace(static_pillars=[], static_boxes=boxes, dynamic_obstacles=dynamic)


# Positive controls to distinguish algebraic properties from closed-loop ones.
z = np.arange(15, dtype=float).reshape(5, 3) / 10
pa, va, aa = np.array([2., 1., 2.2]), np.array([1., 0., 0.]), np.array([0., 1., 0.])
anchors = bm.evaluate(pa, va, aa, z, 0.)[:3]
err = np.max(np.abs(np.array(anchors) - np.array([pa, va, aa])))
check("single-segment anchoring", err < 1e-10, f"max error {err:.3g}")
w = bm.make_whitener()
err = abs(np.sum(w.whiten(z)**2) - z.ravel() @ w.W @ z.ravel())
check("Snap isometry", err < 1e-7, f"absolute squared-norm error {err:.3g}")
print("Exact Q rank", np.linalg.matrix_rank(bm._Q_zz_exact))

# A. Violations at the actual collocation nodes. No obstacle or tracking involved.
p0 = np.array([12., 0., 2.2])
pr = SnapHOCBFProjector(bm)
z = np.tile([4., 0., 2.2], (5, 1))
sol, ok = project("A", pr, p0, zero, zero, z, [])
_, v, a, *_ = bm.evaluate(p0, zero, zero, sol, pr.times)
vpk, apk = [max(np.linalg.norm(x, axis=1)) for x in (v, a)]
check("A: no false envelope acceptance",
      not ok or (vpk <= pr.v_max + 1e-6 and apk <= pr.a_max + 1e-6),
      f"v={vpk:.6f}/{pr.v_max} m/s, a={apk:.6f}/{pr.a_max} m/s^2")

# B. Constant-velocity encounter. The first interval contains the exact closest time.
p0, v0 = np.array([6., 0., 2.2]), np.array([-3.5, 0., 0.])
o = ObstacleSphere([5.9, .744, 2.2], [5., 0., 0.], .55, max_accel=0., uncertainty_v=0.)
pr = SnapHOCBFProjector(bm, drone_radius=.20, buffer=0.)
sol, ok = project("B", pr, p0, v0, zero, controls(p0, v0, zero), [o])
ts = np.array([0., .1 / 8.5, .1])
pos = bm.evaluate(p0, v0, zero, sol, ts)[0]
dist = np.linalg.norm(pos - o.position(ts), axis=1) - .75
check("B: no first-interval false acceptance", not ok or min(dist) >= -1e-8,
      f"clearance [m] at t={ts}: {dist}")

# C. Analytic T2-form motion, no random seed is attributed to this constructed case.
p0 = np.array([6.5, -7., 2.2])
ob = sc.DynamicSphereObs(0, [6.5, -6., 2.2], [0., 2., 0.], 2., np.pi/2, .6, 8.)
state = QuadState(p=p0)
sense = perception.LocalNoisyDelayedPerception(latency_ms=30., add_noise=False,
                                               add_uncertainty=True)
sense.update(0., scene(dynamic=[ob]), state)
obs = sense.get_local_obstacles(state, .03)
pr = configured()
sol, ok = project("C", pr, p0, zero, zero, np.tile(p0, (5, 1)), obs)
t = np.pi / 3 - .03
p = bm.evaluate(p0, zero, zero, sol, t)[0]
actual = np.linalg.norm(p - ob.pos(t + .03)) - ob.radius - .2
predicted = np.linalg.norm(p - obs[0].position(t)) - obs[0].inflated_radius(t, .2, .06)
bars = [evaluate_dynamic_hocbf(*bm.evaluate(p0, zero, zero, sol, tk)[:3],
                               obs[0], tk, .8, 1., .2, .06) for tk in pr.times]
print("C: min predicted h, psi1, psi2", *(min(getattr(b, k) for b in bars)
                                         for k in ("h", "psi1", "psi2")))
check("C: coverage of accelerating obstacle", not ok or actual >= -1e-8,
      f"t={t:.7f}s, predicted={predicted:.6f}m, actual={actual:.6f}m")

# D. The representative point of a wall is fixed while the vehicle descends.
p0, v0, a0 = np.array([10.18, 3., 5.4]), np.array([0., 0., -2.]), np.array([-1., 0., 0.])
box = sc.StaticBox([8.82, 1.6, .25], [9.18, 9., 6.5])
state = QuadState(p=p0, v=v0)
sense = perception.LocalNoisyDelayedPerception(latency_ms=0., add_noise=False,
                                               add_uncertainty=False)
sense.update(0., scene(boxes=[box]), state)
obs = sense.get_local_obstacles(state, 0.)
sol, ok = project("D", configured(), p0, v0, a0, controls(p0, v0, a0), obs)
p = bm.evaluate(p0, v0, a0, sol, 1.5)[0]
outside = np.linalg.norm(p - np.clip(p, box.min_corner, box.max_corner))
check("D: full static box coverage", not ok or outside >= .20 - 1e-8,
      f"center at 1.5s={p}, distance to solid box={outside:.5f}m")

# E. Consistency of one sensed frame and the flag of a known static object.
sense = perception.LocalNoisyDelayedPerception(seed=42, latency_ms=0.)
sense.update(0., scene(boxes=[box]), state)
o1 = sense.get_local_obstacles(state, 0.)[0]
_, tokens = sense.build_ego_observation(state, np.array([26., 0., 2.2]))
o2 = sense.get_local_obstacles(state, 0.)[0]
dp, dv = np.linalg.norm(o1.pos-o2.pos), np.linalg.norm(o1.vel-o2.vel)
check("E1: repeated reads of one frame", dp < 1e-10 and dv < 1e-10,
      f"position diff={dp:.5f}m, velocity diff={dv:.5f}m/s")
check("E2: static object flag", tokens[0, 7] == 0., f"is_dynamic={tokens[0,7]}")

# F. Body rates computed independently from the derivative of desired attitude.
ctrl = SE3Controller()
state = QuadState(p=np.array([0., 0., 2.2]))
def reference(t):
    return ctrl.compute(state, state.p, state.v, np.array([4., 5.*t, 0.]),
                        np.array([0., 5., 0.]), 0., 0.)[1]

dt = 1e-5
ref = reference(0.)
m = ref["R_d"].T @ ((reference(dt)["R_d"] - reference(-dt)["R_d"]) / (2 * dt))
omega = np.array([m[2, 1], m[0, 2], m[1, 0]])
check("F: exact rate feedforward", np.linalg.norm(omega-ref["omega_d"]) < 1e-5,
      f"vee(R.T dR)={omega}, controller={ref['omega_d']}")

# Optional interfaces, since Part 2 was in progress during the review.
if (src / "planners" / "base.py").is_file():
    base = load_source("audit_planner_base", "planners/base.py")
    state = QuadState(p=np.array([10.6, 3., 5.4]), v=np.array([-2., 0., -2.5]))
    def previous(t):
        return (np.array([10.4, 3., 5.4]), np.array([-2.4, 0., -2.5]),
                np.array([8., 0., 0.]), zero, 0., 0.)
    if hasattr(base, "stitched_anchor"):
        anc = base.stitched_anchor(state, previous, 0.)
        jumps = np.array(anc) - np.array(previous(0.)[:3])
        check("G: reference C2 stitch", np.max(np.abs(jumps)) < 1e-9,
              f"p,v,a jumps along x={jumps[:,0]}")
    if hasattr(base, "obstacles_at_horizon"):
        o = ObstacleSphere([2., 0., 2.2], [0., 3., 0.], .55, latency=.03)
        delta = base.obstacles_at_horizon([o], 2.)[0].position(0.) - o.position(0.)
        check("H: same delayed observation, same prediction", np.linalg.norm(delta)<1e-8,
              f"position error at t_now=2s: {delta} m")
    if hasattr(base, "make_braking_bernstein"):
        p0, v0 = np.array([5., 0., 2.2]), np.array([3., 0., 0.])
        z = base.make_braking_bernstein(bm, p0, v0, zero, np.array([-2.5, -9., .25]),
                                        np.array([30., 9., 6.5]))
        v_end = bm.evaluate(p0, v0, zero, z, bm.horizon)[1]
        check("I: terminal rest for stopping reference", np.linalg.norm(v_end)<1e-3,
              f"terminal speed={np.linalg.norm(v_end):.5f} m/s")

print(f"{len(failed)} violated properties in this audit. No simulation was run.")
if args.strict and failed:
    sys.exit(1)
