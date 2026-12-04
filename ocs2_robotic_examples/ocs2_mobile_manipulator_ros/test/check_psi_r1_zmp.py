"""Replay a 21-DoF reach recording using the original URDF and centroidal momentum balance."""

import argparse
from pathlib import Path

import numpy as np
import pinocchio as pin


def measure(recording, package, ramp_time, inset):
    trial = np.load(recording)
    rows = trial["observations"]
    names = list(trial["joint_names"])
    stamps = rows[:, 0]
    if rows.shape[1] != 43 or len(names) != 18 or len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError("Expected a finite PSI R1 time/state/input recording")
    if not (np.isfinite(ramp_time) and np.isfinite(inset) and min(np.diff(stamps)) > 0 and ramp_time > 0 and inset >= 0):
        raise ValueError("Expected increasing timestamps, positive ramp time and nonnegative inset")
    base = pin.JointModelComposite()
    for joint in (pin.JointModelPX(), pin.JointModelPY(), pin.JointModelRZ()):
        base.addJoint(joint)
    model = pin.buildModelFromUrdf(str(package / "urdf/Psi_R1.urdf"), base)
    data = model.createData()
    q = pin.neutral(model)
    pin.framesForwardKinematics(model, data, q)
    wheel_xy = np.array([data.oMf[model.getFrameId(f"wheel_{end}_{side}_link")].translation[:2].copy()
                         for end in ("front", "back") for side in ("left", "right")])
    lo, hi = wheel_xy.min(axis=0), wheel_xy.max(axis=0)
    joints = [model.joints[model.getJointId(str(name))] for name in names]
    iq, iv = [j.idx_q for j in joints], [j.idx_v for j in joints]
    weight = pin.computeTotalMass(model) * 9.81
    margins = {"start": [], "brake": [], "sampled": []}
    loads = []
    previous = None
    for row in rows:
        t, state, command = row[0], row[1:22], row[22:]
        q[:3], q[iq] = state[:3], state[3:]
        yaw = q[2]
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s], [s, c]])
        v = np.zeros(model.nv)
        v[:2], v[2], v[iv] = rot @ command[:2], command[2], command[3:]
        spin = np.zeros_like(v)
        spin[:2] = v[2] * np.array([-v[1], v[0]])
        scenarios = {"start": spin + v / ramp_time, "brake": spin - v / ramp_time}
        if previous is not None:
            t0, u0 = previous
            # Reconstruct the commanded body acceleration independently; rotate it at the
            # current heading and add the transport term for the turning base.
            body_acc = (command - u0) / (t - t0)
            a = spin.copy()
            a[:2] += rot @ body_acc[:2]
            a[2], a[iv] = body_acc[2], body_acc[3:]
            scenarios["sampled"] = a
        previous = t, command
        for label, a in scenarios.items():
            dh = pin.computeCentroidalMomentumTimeVariation(model, data, q, v, a)
            force = dh.linear + np.array([0, 0, weight])
            moment = dh.angular + np.cross(data.com[0], force)
            loads.append(force[2] / weight)
            if loads[-1] <= 0:
                raise ValueError("Nonpositive normal support load")
            zmp = rot.T @ (np.array([-moment[1], moment[0]]) / force[2] - q[:2])
            margins[label].append(np.minimum(zmp - lo, hi - zmp).min())
    minima = {k: float(min(v)) for k, v in margins.items()}
    print(f"{len(rows)} samples; maximum sample interval {max(np.diff(stamps)):.3f} s; minimum Fz/mg {min(loads):.4f}")
    print("Minimum distance to wheel support boundary (m):", minima)
    print(f"Minimum reserve beyond the {inset:.3f} m inset: {min(minima.values()) - inset:.4f} m")
    pin.framesForwardKinematics(model, data, q)
    for frame, goal in (("hand2_link_base", trial["goal_xyz"]), ("hand1_link_base", trial["left_goal"][:3])):
        error = np.linalg.norm(data.oMf[model.getFrameId(frame)].translation - goal)
        print(f"{frame} final position error {error:.4f} m")
    return min(minima.values()) >= inset and min(loads) >= 0.1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("psi_r1_package", type=Path)
    parser.add_argument("--ramp-time", type=float, default=0.10)
    parser.add_argument("--inset", type=float, default=0.04)
    args = parser.parse_args()
    raise SystemExit(0 if measure(args.recording, args.psi_r1_package, args.ramp_time, args.inset) else 1)
