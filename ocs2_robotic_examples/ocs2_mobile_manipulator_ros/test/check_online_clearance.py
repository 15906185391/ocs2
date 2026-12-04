"""Offline geometry check of ROS observations. Requires Pinocchio and Coal."""

import argparse
from pathlib import Path

import coal
import numpy as np
import pinocchio as pin


def measure(directory, tag, urdf):
    root = pin.JointModelComposite()
    for joint in (pin.JointModelPX(), pin.JointModelPY(), pin.JointModelRZ()):
        root.addJoint(joint)
    robot = pin.buildModelFromUrdf(str(urdf), root)
    geom = pin.buildGeomFromUrdf(robot, str(urdf), pin.GeometryType.COLLISION)
    n = len(geom.geometryObjects)
    for name, center, size in [
        ("post", [0.85, 0.24, 0.35], [0.22, 0.22, 0.70]),
        ("moving", [0, 0, 0], [0.18] * 3),
    ]:
        idx = geom.addGeometryObject(
            pin.GeometryObject(name, 0, pin.SE3(np.eye(3), np.array(center, dtype=float)), coal.Box(*size))
        )
        for i in range(n):
            geom.addCollisionPair(pin.CollisionPair(i, idx))
    data, gd = robot.createData(), geom.createData()
    truth = np.loadtxt(directory / (tag + "-truth.txt"))
    rows = np.loadtxt(directory / (tag + ".txt"))
    metrics = []
    goal = np.array([1.31259841, -0.46929609, 0.61459614])
    for row in rows:
        t, q = row[0], row[1:]
        idx = max(0, truth[:, 0].searchsorted(t, side="right") - 1)
        timestamp, *center = truth[idx]
        geom.geometryObjects[n + 1].placement = pin.SE3(np.eye(3), np.asarray(center))
        pin.framesForwardKinematics(robot, data, q)
        pin.updateGeometryPlacements(robot, data, geom, gd)
        pin.computeDistances(geom, gd)
        d = np.array([result.min_distance for result in gd.distanceResults])
        gaps = [
            d[:n].min() if 0.3 <= timestamp < 15 else np.nan,
            d[n:].min() if 0.3 <= timestamp < 10 else np.nan,
        ]
        error = np.linalg.norm(data.oMf[robot.getFrameId("WRIST_2")].translation - goal)
        metrics.append([t, *gaps, error])
    metrics = np.asarray(metrics)
    np.savetxt(
        directory / (tag + "-metrics.csv"),
        metrics,
        delimiter=",",
        header="time_s,post_gap_m,moving_gap_m,tool_error_m",
        comments="",
    )
    gaps = np.nanmin(metrics[:, 1:3], axis=0)
    print(
        tag,
        "min surface gaps (post, moving)",
        gaps,
        "final tool error",
        metrics[-1, 3],
        "observations",
        len(rows),
    )
    return gaps, metrics[-1, 3]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("urdf", type=Path)
    args = parser.parse_args()
    baseline, _ = measure(args.directory, "blind", args.urdf)
    online, error = measure(args.directory, "online", args.urdf)
    assert min(baseline) < 0
    assert min(online) > 0.02 and error < 0.025
