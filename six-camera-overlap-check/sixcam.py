#!/usr/bin/env python3
"""Super 6 (six-camera cap) session reader.

What it does
  * loads a downloaded session folder (see download.sh)
  * lines up the six cameras by time, the way the dataset's AGENTS.md says to:
    pulse number g = round(host_ns * 30 / 1e9), same g = same moment; never by row number
  * decodes any frame of any camera from the 30-second pieces
  * interpolates the motion sensor (gyro, accel) at a frame's time
  * from calibration.json: fisheye project / unproject, the 6x6 field-of-view overlap
    between cameras, and the quarter-turn that makes each camera's picture upright

Command line
  python sixcam.py sync    SESSION_DIR                 # check the time alignment
  python sixcam.py overlap SESSION_DIR                 # 6x6 overlap from the calibration
  python sixcam.py moment  SESSION_DIR --at 600 --out moment.png
                                                       # one moment from all six + motion around it

Needs: numpy, opencv-python(-headless), matplotlib (only for `moment`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

CAMS = (1, 2, 3, 4, 5, 6)
FPS = 30
WIDTH, HEIGHT = 1920, 1200


# --------------------------------------------------------------------------------------
# Calibration: fisheye (Kannala-Brandt equidistant, same as cv2.fisheye) and rig geometry
# --------------------------------------------------------------------------------------
class Camera:
    def __init__(self, entry: dict):
        self.fx, self.fy, self.cx, self.cy = entry["intrinsics"]
        self.k = np.array(entry["distortion_coeffs"], dtype=np.float64)
        self.T_cam_ref = np.array(entry["T_cam_ref"], dtype=np.float64)  # camera 1 -> this camera
        self.T_cam_imu = np.array(entry["T_cam_imu"], dtype=np.float64)  # motion sensor -> this camera
        self.timeshift = float(entry.get("timeshift_cam_imu_s", 0.0))    # t_imu = t_cam + timeshift
        self.width, self.height = entry.get("resolution", (WIDTH, HEIGHT))
        self.position = entry.get("position", "")
        corners = np.array([[0, 0], [self.width - 1, 0], [0, self.height - 1],
                            [self.width - 1, self.height - 1]], dtype=np.float64)
        # Largest angle off the optical axis that still lands in the picture (the corners).
        self.theta_max = float(self._theta_of_pixels(corners).max())

    def _distort(self, theta):
        t2 = theta * theta
        k1, k2, k3, k4 = self.k
        return theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def _theta_of_pixels(self, px):
        x = (px[..., 0] - self.cx) / self.fx
        y = (px[..., 1] - self.cy) / self.fy
        rd = np.hypot(x, y)
        theta = rd.copy()
        k1, k2, k3, k4 = self.k
        for _ in range(20):  # Newton on theta_d(theta) = rd
            t2 = theta * theta
            f = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - rd
            df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
            theta = theta - f / df
        return theta

    def unproject(self, px):
        """Pixels (...,2) -> unit rays (...,3) in this camera's frame (x right, y down, z forward)."""
        px = np.asarray(px, dtype=np.float64)
        x = (px[..., 0] - self.cx) / self.fx
        y = (px[..., 1] - self.cy) / self.fy
        rd = np.hypot(x, y)
        theta = self._theta_of_pixels(px)
        s = np.where(rd > 1e-12, np.sin(theta) / np.maximum(rd, 1e-12), 1.0)
        return np.stack([x * s, y * s, np.cos(theta)], axis=-1)

    def project(self, pts):
        """Points (...,3) in this camera's frame -> (pixels (...,2), visible (...) bool)."""
        pts = np.asarray(pts, dtype=np.float64)
        r = np.hypot(pts[..., 0], pts[..., 1])
        theta = np.arctan2(r, pts[..., 2])
        rd = self._distort(theta)
        s = np.where(r > 1e-12, rd / np.maximum(r, 1e-12), 1.0)
        u = self.fx * pts[..., 0] * s + self.cx
        v = self.fy * pts[..., 1] * s + self.cy
        vis = (theta <= self.theta_max) & (u >= 0) & (u <= self.width - 1) & (v >= 0) & (v <= self.height - 1)
        return np.stack([u, v], axis=-1), vis


def load_calibration(path: str) -> dict[int, Camera]:
    with open(path) as f:
        data = json.load(f)
    return {c: Camera(data["cameras"][f"camera{c}"]) for c in CAMS}


def overlap_matrix(cams: dict[int, Camera], depth_m: float | None = None, grid: int = 40) -> np.ndarray:
    """O[i, j] = share of camera (i+1)'s picture that camera (j+1) also sees.

    depth_m None: the scene is far away (only the cameras' directions matter).
    depth_m = d: every pixel of camera i is a point d metres along its ray, so the few
    centimetres between cameras count too. On a cap that changes little beyond ~1 m.
    """
    out = np.eye(6)
    for i in CAMS:
        ci = cams[i]
        us = (np.arange(grid * 16 // 10) + 0.5) / (grid * 16 // 10) * ci.width
        vs = (np.arange(grid) + 0.5) / grid * ci.height
        px = np.stack(np.meshgrid(us, vs), axis=-1).reshape(-1, 2)
        rays = ci.unproject(px)
        T_ref_i = np.linalg.inv(ci.T_cam_ref)
        for j in CAMS:
            if i == j:
                continue
            T_j_i = cams[j].T_cam_ref @ T_ref_i
            if depth_m is None:
                pts = rays @ T_j_i[:3, :3].T
            else:
                pts = (rays * depth_m) @ T_j_i[:3, :3].T + T_j_i[:3, 3]
            out[i - 1, j - 1] = cams[j].project(pts)[1].mean()
    return out


def upright_turns(cams: dict[int, Camera]) -> dict[int, int]:
    """Counter-clockwise quarter turns (np.rot90 k) that bring each picture's 'down' in line
    with camera 1's. The two side cameras are mounted turned by about 90 degrees."""
    turns = {}
    for c in CAMS:
        down = cams[c].T_cam_ref[:3, :3] @ np.array([0.0, 1.0, 0.0])  # camera 1's down, seen from c
        angle = np.degrees(np.arctan2(down[0], down[1]))               # 0 = down the picture, +90 = to the right
        turns[c] = int(-np.rint(angle / 90.0)) % 4
    return turns


# --------------------------------------------------------------------------------------
# Session: indexes, time alignment, frame decoding, motion
# --------------------------------------------------------------------------------------
class Session:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        if not os.path.isfile(os.path.join(self.root, "frames_camera1.csv")):
            raise FileNotFoundError(f"{self.root} is not a session folder (no frames_camera1.csv)")
        # per camera: frame number, host_ns, key flag; row i = decoded picture i in play order
        self.frame, self.host_ns, self.key = {}, {}, {}
        for c in CAMS:
            a = np.loadtxt(os.path.join(self.root, f"frames_camera{c}.csv"), delimiter=",",
                           skiprows=1, usecols=(0, 1, 11), dtype=np.int64, ndmin=2)
            if not np.array_equal(a[:, 0], np.arange(len(a))):
                raise ValueError(f"frames_camera{c}.csv: frame column is not 0..N-1")
            self.frame[c], self.host_ns[c], self.key[c] = a[:, 0], a[:, 1], a[:, 2]
        self.t0_ns = int(self.host_ns[1][0])  # camera 1's first frame = second 0 of the take
        # pieces: for each camera the first frame number and the count held by each piece's mp4
        self.piece_dirs = sorted(d for d in os.listdir(self.root)
                                 if d.isdigit() and os.path.isfile(os.path.join(self.root, d, "piece.json")))
        self.piece_first = {c: [] for c in CAMS}
        self.piece_count = {c: [] for c in CAMS}
        for d in self.piece_dirs:
            with open(os.path.join(self.root, d, "piece.json")) as f:
                files = json.load(f)["files"]
            for c in CAMS:
                self.piece_first[c].append(int(files[f"camera{c}.mp4"]["first_frame"]))
                self.piece_count[c].append(int(files[f"camera{c}.mp4"]["frames"]))
        for c in CAMS:
            self.piece_first[c] = np.array(self.piece_first[c], dtype=np.int64)
            self.piece_count[c] = np.array(self.piece_count[c], dtype=np.int64)
        cal = os.path.join(self.root, "calibration.json")
        self.cams = load_calibration(cal) if os.path.isfile(cal) else None
        self._caps = {}     # camera -> (piece index, cv2.VideoCapture, next local frame)
        self._motion = None

    # ---- time alignment ---------------------------------------------------------------
    def pulses(self, c: int) -> np.ndarray:
        return np.rint(self.host_ns[c] * (FPS / 1e9)).astype(np.int64)

    def aligned(self, only_downloaded: bool = False):
        """Moments at which all six cameras have a frame.

        Returns (pulse (M,), rows (M,6), t_ns (M,)): rows[m, c-1] is the frame number of
        camera c at that moment and t_ns the mean host_ns of the six frames.
        only_downloaded: keep only moments whose six video files are on disk.
        """
        common, per_cam = None, {}
        for c in CAMS:
            g = self.pulses(c)
            off = np.abs(self.host_ns[c] - g * (1e9 / FPS))
            order = np.lexsort((off, g))          # if two frames claim a pulse keep the nearer one
            g_sorted = g[order]
            first = np.ones(len(order), dtype=bool)
            first[1:] = g_sorted[1:] != g_sorted[:-1]
            per_cam[c] = (g_sorted[first], order[first])
            common = per_cam[c][0] if common is None else np.intersect1d(common, per_cam[c][0])
        rows = np.stack([per_cam[c][1][np.searchsorted(per_cam[c][0], common)] for c in CAMS], axis=1)
        if only_downloaded:
            ok = np.ones(len(common), dtype=bool)
            for c in CAMS:
                have = np.array([os.path.isfile(self.video_path(c, p)) for p in range(len(self.piece_dirs))])
                p = self.piece_of(c, rows[:, c - 1])
                inside = (p >= 0) & (rows[:, c - 1] < (self.piece_first[c] + self.piece_count[c])[np.maximum(p, 0)])
                ok &= inside & have[np.maximum(p, 0)]
            common, rows = common[ok], rows[ok]
        t_ns = np.stack([self.host_ns[c][rows[:, c - 1]] for c in CAMS], axis=1).mean(axis=1)
        return common, rows, t_ns

    def spread_ms(self, rows: np.ndarray) -> np.ndarray:
        """For each moment: latest minus earliest of the six frame times, in milliseconds."""
        t = np.stack([self.host_ns[c][rows[:, c - 1]] for c in CAMS], axis=1)
        return (t.max(axis=1) - t.min(axis=1)) / 1e6

    # ---- frames -----------------------------------------------------------------------
    def piece_of(self, c: int, frame):
        return np.searchsorted(self.piece_first[c], frame, side="right") - 1

    def video_path(self, c: int, piece: int) -> str:
        return os.path.join(self.root, self.piece_dirs[piece], f"camera{c}.mp4")

    def read(self, c: int, frame: int) -> np.ndarray:
        """Decoded picture (BGR, 1200x1920) of camera c, frame number `frame`."""
        import cv2
        frame = int(frame)
        p = int(self.piece_of(c, frame))
        local = frame - int(self.piece_first[c][p]) if p >= 0 else -1
        if not 0 <= local < int(self.piece_count[c][p]):
            raise IndexError(f"camera {c} frame {frame} is outside the pieces")
        state = self._caps.get(c)
        if state is None or state[0] != p or local < state[2]:
            # Always decode forward from the start of the 30-second piece. Jumping by frame
            # number (CAP_PROP_POS_FRAMES) goes by time stamps and lands one picture off in
            # pieces where a camera skipped a pulse, so it is not used.
            if state is not None:
                state[1].release()
            path = self.video_path(c, p)
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise FileNotFoundError(f"cannot open {path} (not downloaded?)")
            state = [p, cap, 0]
            self._caps[c] = state
        cap = state[1]
        while state[2] < local:
            if not cap.grab():
                raise IOError(f"camera {c}: decode stopped at local frame {state[2]} of piece {self.piece_dirs[p]}")
            state[2] += 1
        ok, img = cap.read()
        if not ok:
            raise IOError(f"camera {c}: cannot decode frame {frame}")
        state[2] += 1
        return img

    def close(self):
        for state in self._caps.values():
            state[1].release()
        self._caps = {}

    # ---- motion -----------------------------------------------------------------------
    def motion(self, cleaned: bool = True):
        """{'gyro': (t_ns, xyz deg/s), 'accel': (t_ns, xyz g)}. Cleaned file unless asked otherwise."""
        if self._motion is None or self._motion[0] != cleaned:
            if cleaned:
                path, cols = os.path.join(self.root, "clean", "motion_clean.csv"), ("x", "y", "z")
            else:
                path, cols = os.path.join(self.root, "motion.csv"), ("x_scaled", "y_scaled", "z_scaled")
            with open(path) as f:
                header = f.readline().strip().split(",")
            use = [header.index("host_ns")] + [header.index(k) for k in cols]
            vals = np.loadtxt(path, delimiter=",", skiprows=1, usecols=use, dtype=np.float64)
            kind = np.loadtxt(path, delimiter=",", skiprows=1, usecols=header.index("sensor"), dtype="U8")
            out = {}
            for name in ("gyro", "accel"):
                v = vals[kind == name]
                v = v[np.argsort(v[:, 0], kind="stable")]
                out[name] = (v[:, 0], v[:, 1:4])
            self._motion = (cleaned, out)
        return self._motion[1]

    def motion_at(self, t_cam_ns, cleaned: bool = True):
        """Gyro and accel interpolated at picture time(s) t_cam_ns (the calibration's time shift applied)."""
        shift_ns = (self.cams[1].timeshift if self.cams else 0.0) * 1e9
        t = np.atleast_1d(np.asarray(t_cam_ns, dtype=np.float64)) + shift_ns
        m = self.motion(cleaned)
        return {name: np.stack([np.interp(t, m[name][0], m[name][1][:, k]) for k in range(3)], axis=1)
                for name in ("gyro", "accel")}


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------
def cmd_sync(args):
    s = Session(args.session)
    pulse, rows, _ = s.aligned()
    spread = s.spread_ms(rows)
    print(f"session: {s.root}")
    print("frames per camera:", " ".join(str(len(s.frame[c])) for c in CAMS))
    print(f"moments with all six cameras: {len(pulse)} "
          f"({(pulse[-1] - pulse[0]) / FPS:.1f} s from first to last)")
    for c in CAMS:
        g = s.pulses(c)
        missing = int(g.max() - g.min() + 1 - len(np.unique(g)))
        print(f"  camera {c}: first pulse {g.min()}, pulses without a frame {missing}")
    print(f"spread of the six frame times: median {np.median(spread):.3f} ms, "
          f"99 % within {np.percentile(spread, 99):.3f} ms, under 1 ms {100 * np.mean(spread < 1):.2f} %")
    same_row = float(np.mean(np.all(rows == rows[:, :1], axis=1)))
    print(f"moments where all six row numbers happen to be equal: {100 * same_row:.1f} % "
          f"(why pairing by row number is wrong)")


def cmd_overlap(args):
    s = Session(args.session)
    if s.cams is None:
        sys.exit("no calibration.json in the session folder")
    np.set_printoptions(precision=2, suppress=True)
    for depth in (None, 1.0):
        print("\nshare of row camera's picture also seen by column camera,",
              "scene far away" if depth is None else f"scene {depth} m away")
        print("        " + "  ".join(f"cam{c}" for c in CAMS))
        for i, row in enumerate(overlap_matrix(s.cams, depth)):
            print(f"  cam{i + 1}  " + "  ".join(f"{v:4.2f}" for v in row))
    print("\nupright quarter turns (counter-clockwise):", upright_turns(s.cams))
    for c in CAMS:
        z = np.linalg.inv(s.cams[c].T_cam_ref)[:3, 2]
        print(f"  camera {c} ({s.cams[c].position}): looks along {np.round(z, 2)} in camera 1's frame")


def cmd_moment(args):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = Session(args.session)
    pulse, rows, t_ns = s.aligned(only_downloaded=True)
    if len(pulse) == 0:
        sys.exit("no moment has all six videos on disk")
    want_ns = s.t0_ns + args.at * 1e9
    m = int(np.argmin(np.abs(t_ns - want_ns)))
    t = t_ns[m]
    at = (t - s.t0_ns) / 1e9
    if abs(at - args.at) > 0.5:
        print(f"note: nearest moment with all six videos on disk is at {at:.2f} s, not {args.at} s")
    turns = upright_turns(s.cams) if (args.upright and s.cams) else {c: 0 for c in CAMS}
    imgs, offs = {}, {}
    for c in CAMS:
        f = rows[m, c - 1]
        imgs[c] = np.rot90(cv2.cvtColor(s.read(c, f), cv2.COLOR_BGR2RGB), turns[c])
        offs[c] = (s.host_ns[c][f] - pulse[m] * 1e9 / FPS) / 1e3  # microseconds off the pulse
    s.close()
    motion = s.motion(cleaned=not args.raw_motion)
    here = s.motion_at(t, cleaned=not args.raw_motion)
    shift_ns = (s.cams[1].timeshift if s.cams else 0.0) * 1e9

    # as worn, seen from behind the wearer: top pair, side pair, bottom pair
    layout = [[5, 6], [3, 2], [4, 1]]
    fig = plt.figure(figsize=(17, 11.5))
    grid = fig.add_gridspec(6, 4, width_ratios=[1, 1, 1.05, 1.05], hspace=0.5, wspace=0.12,
                            left=0.02, right=0.98, top=0.93, bottom=0.06)
    for r, pair in enumerate(layout):
        for k, c in enumerate(pair):
            ax = fig.add_subplot(grid[2 * r:2 * r + 2, k])
            ax.imshow(imgs[c])
            ax.set_xticks([]), ax.set_yticks([])
            name = s.cams[c].position if s.cams else ""
            turned = f", turned {90 * turns[c]}°" if turns[c] else ""
            ax.set_title(f"camera {c} · {name} · frame {rows[m, c - 1]} · {offs[c]:+.0f} µs{turned}", fontsize=9)
    win = args.window
    for r, (name, unit) in enumerate((("gyro", "deg/s"), ("accel", "g"))):
        ax = fig.add_subplot(grid[3 * r:3 * r + 3, 2:])
        tt, xyz = motion[name]
        rel = (tt - shift_ns - t) / 1e9          # seconds from the moment, on the picture clock
        sel = np.abs(rel) <= win
        for k, (axis, col) in enumerate(zip("xyz", ("#d1495b", "#2e8b57", "#2c6fbb"))):
            ax.plot(rel[sel], xyz[sel, k], color=col, lw=1.0,
                    label=f"{axis}  {here[name][0, k]:+.3f} at the moment")
        ax.axvline(0, color="k", lw=1.0, ls="--")
        ax.set_xlim(-win, win)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8, ncol=3)
        ax.set_title(f"{name} ({unit}), {'as recorded' if args.raw_motion else 'cleaned'}", fontsize=10)
        ax.tick_params(labelsize=8)
        if r == 1:
            ax.set_xlabel("seconds from the moment")
    spread = float(s.spread_ms(rows[m:m + 1])[0])
    fig.suptitle(f"{os.path.basename(s.root)} · {at:.3f} s after camera 1's first frame · pulse {pulse[m]} · "
                 f"six frames within {spread:.3f} ms", fontsize=12)
    fig.savefig(args.out, dpi=args.dpi)
    print(f"moment at {at:.3f} s (pulse {pulse[m]}), six frames within {spread:.3f} ms")
    print("frame numbers, cameras 1 to 6:", " ".join(str(int(v)) for v in rows[m]))
    print("gyro  deg/s:", np.round(here["gyro"][0], 3), "  accel g:", np.round(here["accel"][0], 4))
    print("wrote", args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sync", help="check the time alignment of the six cameras")
    p.add_argument("session")
    p.set_defaults(fn=cmd_sync)
    p = sub.add_parser("overlap", help="field-of-view overlap between cameras, from the calibration")
    p.add_argument("session")
    p.set_defaults(fn=cmd_overlap)
    p = sub.add_parser("moment", help="one moment from all six cameras with the motion data around it")
    p.add_argument("session")
    p.add_argument("--at", type=float, default=600.0, help="seconds after camera 1's first frame")
    p.add_argument("--window", type=float, default=2.0, help="seconds of motion data on each side")
    p.add_argument("--out", default="moment.png")
    p.add_argument("--dpi", type=int, default=130)
    p.add_argument("--no-upright", dest="upright", action="store_false",
                   help="show the side cameras as recorded (turned by 90 degrees)")
    p.add_argument("--raw-motion", action="store_true", help="motion.csv instead of clean/motion_clean.csv")
    p.set_defaults(fn=cmd_moment)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
