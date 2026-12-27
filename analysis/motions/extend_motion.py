#!/usr/bin/env python3
"""Build the dancing reference motion: append a velocity ramp-down and a still hold.

The dancing policies track LAFAN1 dance1_subject2 as retargeted to the G1 by
Unitree (lines 151-611 of g1/dance1_subject2.csv, via mjlab csv_to_npz). That
clip ends mid-motion; this script appends 0.5 s in which the
velocities decay linearly to zero (pose held) and 2 s of the final pose at zero
velocity, so the policy learns to come to rest and hold it.

    python analysis/motions/extend_motion.py --input /tmp/motion.npz --output dancing.npz

Input and output are mjlab tracking motion files (fps, joint_pos, joint_vel,
body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w). LAFAN1 is CC BY-NC-ND
4.0, which does not allow sharing the modified clip, so it is built locally.
"""
import argparse
from pathlib import Path

import numpy as np

POS_KEYS = ("joint_pos", "body_pos_w", "body_quat_w")
VEL_KEYS = ("joint_vel", "body_lin_vel_w", "body_ang_vel_w")


def extend(data, ramp_s: float, hold_s: float) -> dict[str, np.ndarray]:
    fps = float(data["fps"][0])
    n_ramp, n_hold = round(ramp_s * fps), round(hold_s * fps)
    out = {"fps": np.array([fps], dtype=np.float64)}
    for key in POS_KEYS + VEL_KEYS:
        arr = np.asarray(data[key])
        last = arr[-1:]
        if key in VEL_KEYS:  # ramp: last velocity scaled by (N-1)/N ... 0; hold: zero
            blend = np.linspace(1.0, 0.0, n_ramp + 1, dtype=arr.dtype)[1:]
            tail = [last * blend.reshape((-1,) + (1,) * (arr.ndim - 1)),
                    np.zeros((n_hold,) + arr.shape[1:], dtype=arr.dtype)]
        else:                # pose held through ramp and hold
            tail = [np.repeat(last, n_ramp + n_hold, axis=0)]
        out[key] = np.concatenate([arr, *tail], axis=0).astype(arr.dtype, copy=False)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="Retargeted dance1_subject2 motion .npz")
    p.add_argument("--output", required=True)
    p.add_argument("--ramp-seconds", type=float, default=0.5)
    p.add_argument("--hold-seconds", type=float, default=2.0)
    args = p.parse_args()

    data = np.load(args.input)
    out = extend(data, args.ramp_seconds, args.hold_seconds)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **out)
    fps = out["fps"][0]
    print(f"[motion] {len(data['joint_pos'])} -> {len(out['joint_pos'])} frames "
          f"({len(out['joint_pos']) / fps:.2f} s @ {fps:g} fps) -> {args.output}")


if __name__ == "__main__":
    main()
