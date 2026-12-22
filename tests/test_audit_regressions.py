"""Additional witnesses for the continuous verifier and planner interface."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch  # Load Torch DLLs before Bullet on Windows.

from flatsafeflow.env.scenarios import generate_scenario
from flatsafeflow.math.bernstein import BernsteinManifold
from flatsafeflow.math.certificate import nonnegative
from flatsafeflow.math.dynamic_hocbf import SnapHOCBFProjector, ObstacleSphere
from flatsafeflow.planners.flow_planners import FlatSafeFlowPlanner


def test_witness_suite():
    script = Path(__file__).resolve().parents[1] / "scripts" / "audit_flatsafeflow.py"
    subprocess.run([sys.executable, "-I", "-B", str(script), "--strict"], check=True)


@pytest.mark.parametrize("tier", ["T2_DynamicCrossing", "T3_OOD_DenseWind"])
def test_crossing_reaches_center(tier):
    moving = generate_scenario(tier, 3).dynamic_obstacles
    assert moving and all(abs(o.base_pos[1]) < abs(o.amp[1]) for o in moving)


def test_translation_invariant_straight_line():
    m = BernsteinManifold()
    for x in (0., 10., 20.):
        p, v = np.array([x,0.,2.2]), np.array([2.,0.,0.])
        z = p + v*(m.horizon*np.arange(3,8)/7)[:,None]
        result, info = SnapHOCBFProjector(m).project(p,v,np.zeros(3),z,[])
        assert info["feasible"]
        np.testing.assert_allclose(result, z, atol=1e-10)


def test_positive_safe_obstacle_and_negative_interior_minimum():
    m = BernsteinManifold()
    p = np.array([1.,0.,2.2])
    obstacle = ObstacleSphere([1.,3.,2.2], np.zeros(3), .5, 0., 0.)
    _, info = SnapHOCBFProjector(m).project(p,np.zeros(3),np.zeros(3),
                                          np.tile(p, (5,1)), [obstacle])
    assert info["feasible"] and info["continuous_hocbf"]
    assert not nonnegative(np.array([1.,-2.,1.]))
    assert nonnegative(np.array([1.,-.5,1.]))


def test_batched_world_transform():
    z = np.zeros((8,5,3))
    z[...,0] = 1.
    p = np.array([4.,-2.,2.])
    result = FlatSafeFlowPlanner._world_candidates(z, np.pi/2, p)
    np.testing.assert_allclose(result, np.broadcast_to([4.,-1.,2.], z.shape), atol=1e-10)
