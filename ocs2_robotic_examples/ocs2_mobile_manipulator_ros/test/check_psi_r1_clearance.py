"""Recompute sampled R1 kitchen clearances using the original full robot, Pinocchio and Coal."""

import argparse
import sys
from pathlib import Path

import coal
import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from kitchen_geometry import cart, kitchen


def measure(run, package):
    trial = np.load(run / "r1_reach.npz")
    root = pin.JointModelComposite()
    for joint in (pin.JointModelPX(), pin.JointModelPY(), pin.JointModelRZ()):
        root.addJoint(joint)
    source = str(package / "urdf/Psi_R1.urdf")
    robot = pin.buildModelFromUrdf(source, root)
    geom = pin.buildGeomFromUrdf(
        robot, source, pin.GeometryType.COLLISION, package_dirs=[str(package.parent)]
    )
    robot_shapes = len(geom.geometryObjects)
    assert robot_shapes > 0

    def add_objects(parts, offset):
        for i, part in enumerate(parts):
            if not part.collision:
                continue
            shape = coal.Cylinder(part.size[0] / 2, part.size[2]) if part.cylinder else coal.Box(*part.size)
            pose = pin.SE3(np.eye(3), np.array(part.center) + offset)
            obj = geom.addGeometryObject(pin.GeometryObject(f"{part.name}_{i}", 0, pose, shape))
            for j in range(robot_shapes):
                geom.addCollisionPair(pin.CollisionPair(j, obj))

    add_objects(kitchen(), np.zeros(3))
    split = len(geom.collisionPairs)
    add_objects(cart(), np.r_[trial["cart_xy"], 0.0])
    data, shapes = robot.createData(), geom.createData()
    q = pin.neutral(robot)
    if "joint_names" not in trial:  # Legacy recordings used the parked left arm and body.
        for name, angle in {
            "ankle_pitch_joint": -0.45,
            "knee_pitch_joint": 0.90,
            "torso_pitch_joint": -0.45,
            "left_arm_joint1": 1.28,
            "left_arm_joint2": -1.12,
            "left_arm_joint4": -0.55,
        }.items():
            q[robot.joints[robot.getJointId(name)].idx_q] = angle
    names = trial["joint_names"] if "joint_names" in trial else [f"right_arm_joint{i}" for i in range(1, 8)]
    indices = [robot.joints[robot.getJointId(str(name))].idx_q for name in names]
    out = []
    for row in trial["observations"]:
        q[:3], q[indices] = row[1:4], row[4:4 + len(indices)]
        pin.framesForwardKinematics(robot, data, q)
        pin.updateGeometryPlacements(robot, data, geom, shapes)
        pin.computeDistances(geom, shapes)
        d = np.array([v.min_distance for v in shapes.distanceResults])
        tcp = data.oMf[robot.getFrameId("hand2_link_base")].translation
        out.append([row[0], min(d[:split]), min(d[split:]), np.linalg.norm(tcp - trial["goal_xyz"])])
        if "left_goal" in trial:
            left = data.oMf[robot.getFrameId("hand1_link_base")].translation
            out[-1].append(np.linalg.norm(left - trial["left_goal"][:3]))
    a = np.array(out)
    print(
        f"original URDF, {robot_shapes} robot collision shapes, {len(a)} samples; "
        f"min static/cart distances {a[:,1].min():.4f} / {a[:,2].min():.4f} m; final palm position errors {a[-1,3:]} m"
    )
    np.savetxt(
        run / "r1_clearance.csv",
        a,
        delimiter=",",
        header="time_s,kitchen_gap_m,cart_gap_m,right_error_m" + (",left_error_m" if "left_goal" in trial else ""),
        comments="",
    )
    assert min(a[:, 1:3].min(axis=0)) > 0 and max(a[-1, 3:]) < 0.025


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("run", type=Path)
    args.add_argument("psi_r1_package", type=Path)
    a = args.parse_args()
    measure(a.run, a.psi_r1_package.resolve())
