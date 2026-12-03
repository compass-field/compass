#!/usr/bin/env python3
"""Track the target disks and the named cube through the VideoPlaceButton demonstration.

Disk and cube tracker, an evidence tool of the compile step; it reads only the front RGB-D frames of the
demonstration, the camera extrinsic and the reset region table.

The library tracker (video_tracks.py) follows tall containers only. This task needs flat target disks
(purple/white rings, 8 cm across, top at about 9 mm) and the cube the instruction names:
  - disk tracks over every demonstration frame (they stay put until the hard-level swap at the end);
  - rest segments of the named cube (resting at cube height, still for several frames);
  - for each rest after the first, the disk track under the cube.
The source fixes the demonstration order: pick -> drop on target_0 -> press the button -> pick ->
drop on target_1 -> pick -> drop on the bare table -> (hard) swap of two disks
(VideoPlaceButton.py:400-574). So rest 1 = "before the press", rest 2 = "after the press".

Writes into each episode directory:
  vpb_tracks.json   machine-readable result (used by the cross-check and for the disk positions)
  vpb_tracks.txt    the table given to the compile model
  vpb_track_sheet.jpg  tracker sheet: key frames with disk track numbers (magenta) and cube rests (yellow)

Usage (from the package root; tools/videoplacebutton/prepare_extra.py runs it after prepare.sh):
  $PY tools/videoplacebutton/place_tracks.py $O/resets/VideoPlaceButton/ep0 [<ep dir> ...]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perception import detect_regions, project  # noqa: E402

DISK_TOP_MAX = 0.02      # m; disks are purple regions whose top is below 2 cm (measured top 0.009)
DISK_MIN_PX_NORM = 6.0   # disk pixels x (camera distance in m)^2: a full disk shows 58-78
REST_Z = (0.03, 0.06)    # m; cube top while resting on the table (0.042) or on a disk (0.047)
REST_STILL = 0.005       # m; a rest frame is within this of the previous rest frame
REST_MIN_FRAMES = 6      # minimum length of a rest segment, in frames
GATE = 0.04              # m; max distance between a track's prediction and its assigned detection
ON_DISK = 0.05           # m; evaluator: dropped onto a target when within 5 cm (xy) of its centre


def merge_fragments(regs, ext):
    """Merge purple region pieces within 3 cm of each other into one disk (a cube or the arm can split a disk).

    Sizes are normalised by the squared camera distance (a disk near the camera shows ~2x the pixels).

    Returns:
        One dict per disk: `xy` (pixel-weighted world xy in metres) and `px` (normalised pixel count).
    """
    def norm_px(r):
        zc = float(ext[2, :3] @ np.array([r.centre[0], r.centre[1], 0.009]) + ext[2, 3])
        return r.n_pixels * zc * zc
    pieces = [(np.array(r.centre[:2]), norm_px(r)) for r in regs]
    out = []
    for xy, px in sorted(pieces, key=lambda p: -p[1]):
        for o in out:
            if np.linalg.norm(o["xy"] - xy) < 0.03:
                o["xy"] = (o["xy"] * o["px"] + xy * px) / (o["px"] + px)
                o["px"] += px
                break
        else:
            out.append({"xy": xy.copy(), "px": px})
    return out


def detections(rgbs, depths, ext, colour):
    """Detect the disks and the largest region of the named cube colour in every demonstration frame.

    Returns:
        (disks, cubes): per frame, the merged full-size disks and the cube region (or None).
    """
    disks, cubes = [], []
    for rgb, depth in zip(rgbs, depths):
        regs = detect_regions(rgb, depth, ext)
        disks.append([d for d in merge_fragments([r for r in regs if r.colour == "purple" and r.top_z < DISK_TOP_MAX], ext)
                      if d["px"] >= DISK_MIN_PX_NORM])
        cs = [r for r in regs if r.colour == colour and r.top_z > 0.02 and r.n_pixels >= 6]
        cubes.append(max(cs, key=lambda r: r.n_pixels) if cs else None)
    return disks, cubes


def track_disks(disks, n):
    """Track the n disks through the demonstration.

    Disks stand still except during the hard-level swap (VideoPlaceButton.py:713-740, statechange.py).
    Initial positions come from the first frame showing all n disks (n = disks in the reset frame). The swap
    window is the span of frames with a full-size detection more than 2 cm from every initial position (a disk
    in transit). Inside it, tracks are updated by global assignment against constant-velocity predictions;
    detections much larger than the track's reference size (two disks merged) or further than GATE from the
    prediction are ignored, the track then coasts on its prediction.

    Returns:
        (tracks, window, ignored): per track a dict with `pos` (list of (frame, xy)), `vel` and `ref`; the
        swap window (first, last frame) or None; the number of detections ignored inside the window.
    """
    t0 = next(t for t, d in enumerate(disks) if len(d) == n)
    tracks = [{"pos": [(t0, d["xy"].copy())], "vel": np.zeros(2), "ref": d["px"]} for d in disks[t0]]
    init = np.array([tr["pos"][0][1] for tr in tracks])
    moving = [t for t, dets in enumerate(disks) if t > t0 and any(
        np.min(np.linalg.norm(init - d["xy"], axis=1)) > 0.02 and d["px"] >= 0.5 * min(tr["ref"] for tr in tracks)
        for d in dets)]
    window = (max(moving[0] - 3, t0 + 1), min(moving[-1] + 3, len(disks) - 1)) if moving else None
    # Reference size of each disk: the largest detection at its initial place before the window (a cube or the
    # arm can hide part of a disk in any single frame, including the first).
    for tr in tracks:
        sizes = [d["px"] for t in range(t0, window[0] if window else len(disks)) for d in disks[t]
                 if np.linalg.norm(d["xy"] - tr["pos"][0][1]) < 0.01]
        tr["ref"] = max(sizes + [tr["ref"]])
    ignored = 0
    if window:
        for t in range(window[0], window[1] + 1):
            dets = disks[t]
            if not dets:
                continue
            pred = [tr["pos"][-1][1] + tr["vel"] * (t - tr["pos"][-1][0]) for tr in tracks]
            cost = np.array([[np.linalg.norm(p - d["xy"]) for d in dets] for p in pred])
            for i, j in zip(*linear_sum_assignment(cost)):
                d, tr = dets[j], tracks[i]
                if cost[i, j] > GATE or d["px"] > 1.5 * tr["ref"] or d["px"] < 0.35 * tr["ref"]:
                    ignored += 1
                    continue
                last_t, last = tr["pos"][-1]
                tr["vel"] = 0.5 * tr["vel"] + 0.5 * (d["xy"] - last) / max(t - last_t, 1)
                tr["pos"].append((t, d["xy"].copy()))
        # After the window every disk stands still again: snap to the last frame showing all n disks.
        tl = next((t for t in range(len(disks) - 1, window[1], -1) if len(disks[t]) == n), None)
        if tl is not None:
            ends = np.array([tr["pos"][-1][1] for tr in tracks])
            cost = np.array([[np.linalg.norm(e - d["xy"]) for d in disks[tl]] for e in ends])
            for i, j in zip(*linear_sum_assignment(cost)):
                tracks[i]["pos"].append((tl, disks[tl][j]["xy"].copy()))
                tracks[i]["snap_error"] = float(cost[i, j])
    return tracks, window, ignored


def at(track, t):
    """Track position at frame t (last known position at or before t, else the first one)."""
    past = [p for p in track["pos"] if p[0] <= t]
    return (past[-1] if past else track["pos"][0])[1]


def cube_rests(cubes):
    """Segments in which the named cube rests at cube height and stays still."""
    segs, cur = [], None
    for t, c in enumerate(cubes):
        ok = c is not None and REST_Z[0] < c.top_z < REST_Z[1]
        xy = np.array(c.centre[:2]) if ok else None
        if ok and cur is not None and np.linalg.norm(xy - cur["xys"][-1]) < REST_STILL and t - cur["t1"] <= 3:
            cur["t1"] = t
            cur["xys"].append(xy)
            continue
        if cur is not None and len(cur["xys"]) >= REST_MIN_FRAMES:
            segs.append(cur)
        cur = {"t0": t, "t1": t, "xys": [xy]} if ok else None
    if cur is not None and len(cur["xys"]) >= REST_MIN_FRAMES:
        segs.append(cur)
    # Merge consecutive segments at the same place (the arm hid the cube for a while).
    merged = []
    for s in segs:
        s["xy"] = np.median(np.array(s["xys"]), axis=0)
        if merged and np.linalg.norm(merged[-1]["xy"] - s["xy"]) < 0.02:
            merged[-1]["t1"] = s["t1"]
            merged[-1]["xys"] += s["xys"]
            merged[-1]["xy"] = np.median(np.array(merged[-1]["xys"]), axis=0)
        else:
            merged.append(s)
    return merged


def vacated(disks, tracks, window):
    """Read the swap pair from the motion model of the source (one pair exchanges places, the others are held).

    The pair is the two initial places left empty (no detection within 1.5 cm) in the most window frames.

    Returns:
        (pair, counts): the sorted track indices of the pair and, per track, the number of window frames in
        which its initial place was empty; two empty lists when there is no swap window.
    """
    if not window:
        return [], []
    frames = range(window[0], window[1] + 1)
    counts = [sum(not any(np.linalg.norm(d["xy"] - tr["pos"][0][1]) < 0.015 for d in disks[t]) for t in frames)
              for tr in tracks]
    order = list(np.argsort(counts)[::-1])
    return sorted(int(i) for i in order[:2]), counts


def nearest_region(final_disks, xy):
    """Return the id of the final disk region within 3 cm of `xy` (the nearest one), or None."""
    if not final_disks:
        return None
    fr = min(final_disks, key=lambda r: np.linalg.norm(np.array(r["centre"][:2]) - xy))
    return fr["id"] if np.linalg.norm(np.array(fr["centre"][:2]) - xy) < 0.03 else None


def on_disk_rests(rests):
    """Return the cube rests that lie on a disk track."""
    return [r for r in rests if r["disk_track"] is not None]


def analyse(ep_dir: Path):
    """Track disks and cube rests in one layout dump and read the disk the instruction refers to.

    Returns:
        (res, tracks, rests, rgbs, ext): the result written to vpb_tracks.json, the raw disk tracks, the raw
        cube rests, the demonstration RGB frames and the front camera extrinsic.
    """
    meta = json.loads((ep_dir / "meta.json").read_text())
    instr = meta["task_goal"][0]
    colour = re.search(r"place the (\w+) cube", instr).group(1)
    when = "before" if " before the button" in instr else "after"
    data = np.load(ep_dir / "demo.npz")
    ext = np.array(meta["front_camera_extrinsic_list_last"])
    rgbs, depths = data["rgb"], data["depth"]
    disks, cubes = detections(rgbs, depths, ext, colour)
    final = json.loads((ep_dir / "regions.json").read_text())
    final_disks = [r for r in final if r["colour"] == "purple" and r["top_z"] < DISK_TOP_MAX]
    # Number of disks: the largest count seen in at least 15 demonstration frames (the arm hides disks for long
    # stretches; the reset region table can split a disk touching a cube in the image, so it is not used).
    counts = [len(d) for d in disks]
    n = max(c for c in set(counts) if counts.count(c) >= min(15, max(counts.count(k) for k in set(counts))))
    tracks, window, ignored = track_disks(disks, n)
    rests = cube_rests(cubes)
    T = len(rgbs)
    pair, vacancy = vacated(disks, tracks, window)
    out_tracks = []
    for k, tr in enumerate(tracks, start=1):
        end = tr["pos"][-1][1]
        start = tr["pos"][0][1]
        i = k - 1
        model_end = tracks[pair[1 - pair.index(i)]]["pos"][0][1] if i in pair else start
        out_tracks.append({"track": k, "start_xy": start.round(3).tolist(), "end_xy": end.round(3).tolist(),
                           "final_xy": np.round(model_end, 3).tolist(),
                           "displacement_m": round(float(np.linalg.norm(end - start)), 3),
                           "frames_vacated": vacancy[i] if vacancy else 0,
                           "updates_in_swap_window": len(tr["pos"]) - 1, "ref_size": round(float(tr["ref"]), 1),
                           "followed_final_region": nearest_region(final_disks, end),
                           "final_region_id": nearest_region(final_disks, model_end)})
    out_rests = []
    for i, s in enumerate(rests):
        tm = (s["t0"] + s["t1"]) // 2
        dists = [float(np.linalg.norm(at(tr, tm) - s["xy"])) for tr in tracks]
        j = int(np.argmin(dists)) if dists else -1
        out_rests.append({"rest": i, "frames": [int(s["t0"]), int(s["t1"])], "xy": s["xy"].round(3).tolist(),
                          "disk_track": j + 1 if j >= 0 and dists[j] < ON_DISK else None,
                          "disk_distance_m": round(dists[j], 3) if j >= 0 else None})
    on_disk = on_disk_rests(out_rests)
    before = on_disk[0]["disk_track"] if len(on_disk) >= 1 else None
    after = on_disk[1]["disk_track"] if len(on_disk) >= 2 else None
    chosen = before if when == "before" else after
    region = next((t["final_region_id"] for t in out_tracks if t["track"] == chosen), None) if chosen else None
    chosen_xy = next((t["final_xy"] for t in out_tracks if t["track"] == chosen), None) if chosen else None
    ends = [t["final_region_id"] for t in out_tracks]
    # Self-check: every track ends on its own final region, the placements precede the swap, two placements
    # on disks were seen, and the swap reading (vacated places) agrees with the frame-by-frame following.
    consistent = None not in ends and len(set(ends)) == len(ends) and all(
        r["disk_track"] is None or window is None or r["frames"][1] < window[0] for r in out_rests[:3])
    consistent = bool(consistent and len(on_disk_rests(out_rests)) >= 2
                      and all(t["followed_final_region"] == t["final_region_id"] for t in out_tracks))
    res = {"instruction": instr, "colour": colour, "when": when, "n_frames": T, "n_disks": n,
           "swap_window": list(window) if window else None, "swap_pair_tracks": [i + 1 for i in pair], "detections_ignored_in_window": ignored,
           "consistent": consistent, "tracks": out_tracks, "cube_rests": out_rests,
           "before_track": before, "after_track": after, "chosen_track": chosen, "chosen_final_region": region, "chosen_final_xy": chosen_xy,
           "final_disk_regions": [r["id"] for r in final_disks]}
    return res, tracks, rests, rgbs, ext


def describe(res) -> str:
    """Return the vpb_tracks.txt table given to the compile model."""
    L = [f"demonstration frames: {res['n_frames']}; disks: {res['n_disks']}; disks moving during frames "
         f"{res['swap_window'] or 'none (no swap seen)'}; tool self-check consistent: {res['consistent']}",
         f"rests of the {res['colour']} cube (still at cube height), in order:",
         "rest frames        xy                disk_track  distance_m"]
    for r in res["cube_rests"]:
        L.append(f"{r['rest']:<4} {r['frames'][0]:>4}-{r['frames'][1]:<6}  ({r['xy'][0]:+.3f},{r['xy'][1]:+.3f})   "
                 f"{str(r['disk_track']):<10}  {r['disk_distance_m']}")
    L.append(f"swap: the two places left empty during the moving frames belong to tracks {res['swap_pair_tracks'] or 'none'}"
             " (those two disks exchanged places)")
    L.append("disk tracks: track start_xy          frames_vacated  final_region_id (by exchange)  final region (followed frame by frame)")
    for t in res["tracks"]:
        L.append(f"  {t['track']:<5} ({t['start_xy'][0]:+.3f},{t['start_xy'][1]:+.3f})  {t['frames_vacated']:<14}  "
                 f"{str(t['final_region_id']):<29}  {t['followed_final_region']}")
    L.append(f"tool reading (final disk position {res['chosen_final_xy']}): first placement on a disk (before the press) = track {res['before_track']}, "
             f"second placement (after the press) = track {res['after_track']}; instruction asks '{res['when']}' "
             f"-> track {res['chosen_track']} -> final region {res['chosen_final_region']}")
    return "\n".join(L)


def sheet(res, tracks, rests, rgbs, ext, scale=2, cols=4):
    """Render the tracker sheet: first frame, one frame per cube rest, six frames of the swap window, last frame."""
    T = len(rgbs)
    idx = [0]
    for r in res["cube_rests"]:
        idx.append((r["frames"][0] + r["frames"][1]) // 2)
    if res["swap_window"]:
        a, b = res["swap_window"]
        idx += np.linspace(a, b, 6).round().astype(int).tolist()
    idx.append(T - 1)
    idx = sorted(set(int(i) for i in idx))
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:                      # older Pillow: bitmap font only
        font = ImageFont.load_default()

    def label(dr, u, v, text, colour):
        """Draw `text` at pixel (u, v) on a black box so that it stays readable on any background."""
        box = dr.textbbox((u, v), text, font=font)
        dr.rectangle([box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1], fill=(0, 0, 0))
        dr.text((u, v), text, fill=colour, font=font)

    h, w = rgbs[0].shape[:2]
    rows = (len(idx) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w * scale, rows * h * scale), "black")
    for k, t in enumerate(idx):
        im = Image.fromarray(rgbs[t]).resize((w * scale, h * scale), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        label(dr, 4, 2, f"frame {t}", (255, 255, 0))
        for n_, tr in enumerate(tracks, start=1):
            xy = at(tr, t)
            u, v = project(np.array([xy[0], xy[1], 0.01]), ext) * scale
            label(dr, u + 16, v - 10, f"D{n_}", (255, 0, 255))
        for r in res["cube_rests"]:
            if r["frames"][0] <= t <= r["frames"][1]:
                u, v = project(np.array([r["xy"][0], r["xy"][1], 0.045]), ext) * scale
                label(dr, u - 30, v - 40, f"rest {r['rest']}", (255, 255, 0))
        canvas.paste(im, ((k % cols) * w * scale, (k // cols) * h * scale))
    return canvas


def run(ep_dir: Path):
    """Run the tracker on one layout dump, write its three files and return the result dict."""
    res, tracks, rests, rgbs, ext = analyse(ep_dir)
    (ep_dir / "vpb_tracks.json").write_text(json.dumps(res, indent=1))
    (ep_dir / "vpb_tracks.txt").write_text(describe(res) + "\n")
    sheet(res, tracks, rests, rgbs, ext).save(ep_dir / "vpb_track_sheet.jpg", quality=85)
    return res


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print("==", d, flush=True)
        try:
            print(describe(run(Path(d))), flush=True)
        except Exception as exc:                  # one bad episode must not stop the batch
            print(f"TRACKER ERROR {d}: {exc!r}", flush=True)
    print("TRACKS_DONE", flush=True)
