"""Measured hand-object contacts handed in by the caller, enforced as the hand's contact targets.

UMR's own object contacts are inferred: every source slot near an object is pulled to keep its
offset to the nearest object point (`hoi_scene.compute_scene_contact_map`). That offset is
measured on the SMPL-X hand the caller exported, so it is only as good as that hand's placement.
A caller that has MEASURED where the hand holds the object (embody: the MANO hand against the
object's mesh, latched while the grasp forms) can hand those contacts in instead.

`hand_contacts.npz` beside the scene's `prop_*.csv`, one row per (frame, grasp point):
- `frame` (source frame id);
- `side` (0 left, 1 right, as `hand_correspondence.SIDE_INDEX`);
- `smplx_vertex` (which point of the source hand);
- `object` (the scene object stem);
- `point` (on the object's surface, in its OWN frame, metres);
- `grasp` (which grasp the row belongs to);
- `weight`, optional (1 when absent): scales the row's contact cost. The caller ramps it 0 -> 1
  over a lead-in before the hand reaches the object, so the robot hand closes in on the grasp.
- `part`, `tip`, optional (patch mode): the row's hand part (`hand_correspondence.HAND_PARTS`
  index) and whether it is a fingertip's contact;
- `patch_points` (P, 3, object frame), `patch_grasp`, `patch_part` (P,), optional: per grasp and
  touching part, the object's surface around where that part touched.

What `inject` does with them, in the true-scale scene:
- each (side, smplx_vertex) is resolved ONCE, at the grasp's first frame, to the nearest hand
  slot of that side on the posed source mesh; points that land on the same slot are averaged;
- each point is posed on EVERY frame with its object's own prop trajectory, so it follows the
  object wherever the caller put it, and appended to the scene points;
- on a grasp's frames its slot gets distance 0, offset 0 and that point, so the existing object
  contact rows pull the robot slot onto the measured surface point, and the nearest-first
  `object_contact_map_max_points` cap keeps it first;
- with `replace_inferred`, the grasping hand's other slots take no inferred contact on those
  frames (they come from the hand the measurement replaces); the body and the other hand keep
  theirs.

Patch mode (`mode="patch"`, rows with `part` and the patches present). The robot hand is not the
human's size, so fixed points on the nearest slots of the whole hand cannot all be met. Instead:
- a row goes to the nearest slot of the SAME hand part (a fingertip row to the 3 slots of its
  finger nearest the measured tip), so a finger's contact is held by that finger;
- the solver pulls each such slot onto the NEAREST point of its part's surface patch, re-found
  on every iteration (`frame_patches`), instead of onto one point: a mesh-level contact;
- fingertip slots weigh `tip_cost_scale` times the row's weight, and their patch is only the
  part of their finger's within `tip_radius_m` of the measured fingertip contact: the pad goes
  where the human's fingertip was, not anywhere the finger touched;
- once the object starts moving (the caller's `onset`, in the `grasps` JSON) each slot's patch
  point is frozen in the object's frame where the solve had it (`latch`): a held object does not
  slide in the hand, so from then on the hand carries it instead of sliding over it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

FILENAME = "hand_contacts.npz"


def load(source_dir: Path | str | None) -> dict[str, np.ndarray] | None:
    """The caller's contact rows, or None when the scene has none."""
    if source_dir is None:
        return None
    path = Path(source_dir) / FILENAME
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (q[..., i] for i in range(4))
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


TIP_SLOTS = 3  # slots of a finger a fingertip contact is held by
TIP_PATCH = 10  # a fingertip's patch is keyed TIP_PATCH + its finger's part


def _resolve_slots(
    contacts: dict[str, np.ndarray],
    at_first: np.ndarray,
    vertex_pos: np.ndarray,
    slot_pos: np.ndarray,
    side_slots: np.ndarray,
    slot_parts: np.ndarray | None,
    patch: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per row (several for a fingertip row): its slot, the row index it came from, the slot's
    part (-1 unknown) and whether it holds a fingertip; plus each row's vertex-to-slot gap."""
    if not patch:
        gap, nearest = cKDTree(slot_pos).query(vertex_pos)
        slots = side_slots[nearest]
        return slots, np.arange(len(slots)), np.full(len(slots), -1), np.zeros(len(slots), bool), gap
    parts = np.asarray(contacts["part"][at_first], dtype=np.int64)
    tips = np.asarray(contacts["tip"][at_first], dtype=bool)
    out_slot, out_row, out_part, out_tip, gaps = [], [], [], [], []
    for r in range(len(at_first)):
        mine = np.flatnonzero(slot_parts[side_slots] == parts[r])
        pool = mine if len(mine) else np.arange(len(side_slots))
        k = min(TIP_SLOTS if tips[r] else 1, len(pool))
        d = np.linalg.norm(slot_pos[pool] - vertex_pos[r], axis=1)
        pick = pool[np.argsort(d)[:k]]
        gaps.append(float(d.min()))
        out_slot.extend(side_slots[pick])
        out_row.extend([r] * k)
        out_part.extend([parts[r]] * k)
        out_tip.extend([tips[r]] * k)
    return (
        np.asarray(out_slot, dtype=np.int64),
        np.asarray(out_row, dtype=np.int64),
        np.asarray(out_part, dtype=np.int64),
        np.asarray(out_tip, dtype=bool),
        np.asarray(gaps),
    )


def inject(
    source: dict[str, Any],
    contacts: dict[str, np.ndarray],
    frame_ids: np.ndarray,
    source_slots: np.ndarray,
    source_vertices: np.ndarray,
    hand_side: np.ndarray,
    replace_inferred: bool,
    enforce: bool = True,
    log_prefix: str = "HumanoidRetarget",
    slot_parts: np.ndarray | None = None,
    mode: str = "point",
    tip_cost_scale: float = 1.0,
    tip_radius_m: float = 0.01,
) -> dict[str, Any]:
    """Make the caller's contacts the grasping hand's object-contact targets (module docstring).

    `source` is the true-scale scene source (`load_true_scale_scene_source`), modified in place:
    its scene points gain one column per resolved grasp point, and it gains `external_mask`
    (T, S) and `external_grasps`. `source_slots` (T, S, 3) and `source_vertices` (T, V, 3) are
    the posed source slots and mesh in the same frame; `hand_side` (S,) is -1 for a body slot.
    Returns a summary.

    With `enforce` False nothing about the solve changes: the grasps are resolved and posed only
    so `evaluate` can say how far today's solve is from them (the baseline).

    `slot_parts` (S,) is each slot's hand part (`hand_correspondence.HAND_PARTS` index, -1 for the
    body); with it, `mode="patch"` and rows that carry `part`, the patch mode of the module
    docstring applies.
    """
    patch = (
        mode in ("patch", "tips") and slot_parts is not None and "part" in contacts and "patch_points" in contacts
    )
    if mode in ("patch", "tips") and not patch:
        print(f"[{log_prefix}][ExternalContacts][WARN] patch mode needs part rows and patches: using points")
    objects = source["objects"]
    names = [obj["name"] for obj in objects]
    frame_to_out = {int(f): i for i, f in enumerate(np.asarray(frame_ids).reshape(-1))}
    distances, object_ids, pair_vectors = source["distances"], source["object_ids"], source["pair_vectors"]
    n_points = source["retarget_points_world"].shape[1]
    columns: list[np.ndarray] = []
    column_object: list[int] = []
    try:  # the caller's per-grasp records (embody: span first/last/onset in source frames)
        import json

        records = json.loads(str(np.asarray(contacts["grasps"]))) if "grasps" in contacts else []
    except (TypeError, ValueError):
        records = []
    grasps: list[dict[str, Any]] = []
    skipped: list[str] = []
    for grasp in np.unique(contacts["grasp"]):
        rows = np.flatnonzero(contacts["grasp"] == grasp)
        outs = np.array([frame_to_out.get(int(f), -1) for f in contacts["frame"][rows]])
        rows, outs = rows[outs >= 0], outs[outs >= 0]
        if not len(rows):
            continue
        stem, side = str(contacts["object"][rows[0]]), int(contacts["side"][rows[0]])
        if stem not in names:
            skipped.append(f"grasp {int(grasp)}: object {stem!r} is not in the scene {names}")
            continue
        obj = objects[names.index(stem)]
        first = int(outs.min())
        at_first = rows[outs == first]  # a grasp's points are the same on every frame (not in tips mode)
        per_frame = bool(records[int(grasp)].get("per_frame")) if 0 <= int(grasp) < len(records) else False
        side_slots = np.flatnonzero(hand_side == side)
        if not len(side_slots):
            skipped.append(f"grasp {int(grasp)}: the robot has no slots on the {side} hand")
            continue
        slot_pos = np.asarray(source_slots[first, side_slots], dtype=np.float64)
        vertex_pos = np.asarray(source_vertices[first, contacts["smplx_vertex"][at_first]], dtype=np.float64)
        slots, row_of, slot_part, slot_tip, slot_gap = _resolve_slots(
            contacts, at_first, vertex_pos, slot_pos, side_slots, slot_parts, patch
        )
        points = np.asarray(contacts["point"][at_first], dtype=np.float64)[row_of]
        unique_slots = np.unique(slots)
        merged = np.stack([points[slots == s].mean(axis=0) for s in unique_slots])
        unique_part = np.array([slot_part[slots == s][0] for s in unique_slots])
        unique_tip = np.array([bool(slot_tip[slots == s].any()) for s in unique_slots])
        patches: dict[int, cKDTree] = {}
        tip_points: dict[int, np.ndarray] = {}
        tip_frame_patches: dict[int, dict[int, cKDTree]] = {}
        if patch:
            in_grasp = np.asarray(contacts["patch_grasp"]) == int(grasp)
            patch_frame = np.asarray(contacts["patch_frame"]) if "patch_frame" in contacts else np.full(in_grasp.shape, -1)
            latched = in_grasp & (patch_frame < 0)
            for p in np.unique(np.asarray(contacts["patch_part"])[latched]):
                sel = latched & (np.asarray(contacts["patch_part"]) == p)
                patches[int(p)] = cKDTree(np.asarray(contacts["patch_points"][sel], dtype=np.float64))
            timed = in_grasp & (patch_frame >= 0)
            if timed.any():       # tips mode: per source frame, the surface around that frame's fingertip target
                pf = patch_frame[timed]; pp = np.asarray(contacts["patch_part"])[timed]; pts_all = np.asarray(contacts["patch_points"], dtype=np.float64)[timed]
                for f_src in np.unique(pf):
                    out_f = frame_to_out.get(int(f_src), -1)
                    if out_f < 0:
                        continue
                    for p in np.unique(pp[pf == f_src]):
                        tip_frame_patches.setdefault(int(p), {})[out_f] = cKDTree(pts_all[(pf == f_src) & (pp == p)])
            row_tips = np.asarray(contacts["tip"][at_first], dtype=bool)
            row_parts = np.asarray(contacts["part"][at_first], dtype=np.int64)
            for r in np.flatnonzero(row_tips):
                f = int(row_parts[r])
                tip_points[f] = np.asarray(contacts["point"][at_first[r]], dtype=np.float64)
                finger = patches.get(f)
                near = finger.data[finger.query_ball_point(tip_points[f], tip_radius_m)] if finger else []
                patches[TIP_PATCH + f] = cKDTree(near if len(near) else tip_points[f][None])
            # a fingertip slot is held on its fingertip's patch
            unique_part = np.where(unique_tip, TIP_PATCH + unique_part, unique_part)
        rot = _quat_wxyz_to_mat(np.asarray(obj["quats_wxyz"], dtype=np.float64))
        pos = np.asarray(obj["positions"], dtype=np.float64)
        frames = np.unique(outs)
        row_weight = contacts["weight"][rows] if "weight" in contacts else np.ones(len(rows))
        frame_weight = np.array([float(row_weight[outs == f].max()) for f in frames])
        tip_frame_points: dict[int, np.ndarray] = {}
        if per_frame:
            # tips mode: every frame of the grasp carries its own points (the MANO fingertips in the
            # object frame at that frame); outside the grasp's frames the nearest frame's point holds
            n_out = len(pos)
            merged_t = np.repeat(merged[None], n_out, axis=0)           # (T, K, 3), object frame
            row_vertex = np.asarray(contacts["smplx_vertex"][rows])
            first_vertex = np.asarray(contacts["smplx_vertex"][at_first])
            per_slot_rows = [np.flatnonzero(first_vertex == first_vertex[row_of[slots == s][0]])[0] for s in unique_slots]
            for f in frames:
                on_f = rows[outs == f]
                pts_f = np.asarray(contacts["point"][on_f], dtype=np.float64)
                vert_f = np.asarray(contacts["smplx_vertex"][on_f])
                for k, s in enumerate(unique_slots):
                    v = first_vertex[per_slot_rows[k]]
                    hit = np.flatnonzero(vert_f == v)
                    if len(hit):
                        merged_t[f, k] = pts_f[hit].mean(axis=0)
            before, after = np.arange(n_out) < frames.min(), np.arange(n_out) > frames.max()
            merged_t[before] = merged_t[frames.min()]
            merged_t[after] = merged_t[frames.max()]
            targets = (np.einsum("tij,tkj->tki", rot, merged_t) + pos[:, None, :]).astype(np.float32)
            if patch:
                row_tips_all = np.asarray(contacts["tip"][rows], dtype=bool)
                row_parts_all = np.asarray(contacts["part"][rows], dtype=np.int64)
                for f_part in np.unique(row_parts_all[row_tips_all]):
                    sel = row_tips_all & (row_parts_all == f_part)
                    pts = np.full((n_out, 3), np.nan)
                    for f in frames:
                        on = sel & (outs == f)
                        if on.any():
                            pts[f] = np.asarray(contacts["point"][rows[on]], dtype=np.float64).mean(axis=0)
                    ok = ~np.isnan(pts[:, 0])
                    if not ok.any():
                        continue
                    idx = np.flatnonzero(ok)
                    for t in range(n_out):
                        if not ok[t]:
                            pts[t] = pts[idx[np.argmin(np.abs(idx - t))]]
                    tip_frame_points[int(f_part)] = pts
        else:
            targets = (np.einsum("tij,kj->tki", rot, merged) + pos[:, None, :]).astype(np.float32)
        grasp_columns = []
        for k in range(len(merged)):
            grasp_columns.append(n_points + len(columns))
            columns.append(targets[:, k])
            column_object.append(names.index(stem))
        grasps.append(
            {
                "grasp": int(grasp),
                "object": stem,
                "side": side,
                "frames": frames,
                "weights": frame_weight,  # per frame of `frames`: < 1 on the lead-in
                "slots": unique_slots,
                "columns": np.asarray(grasp_columns, dtype=np.int64),
                "targets": targets,  # (T, K, 3) every frame, the grasp's frames among them
                "vertex_to_slot_mm": float(np.median(slot_gap) * 1000),
                # patch mode: each slot's part and tip flag, the part patches (object frame), the
                # measured fingertip points per finger, and the object's pose on every frame
                "slot_part": unique_part,
                "slot_tip": unique_tip,
                "patches": patches,
                "tip_points": tip_points,
                "tip_frame_points": tip_frame_points,  # tips mode: finger -> (T, 3) object-frame target per frame
                "tip_frame_patches": tip_frame_patches,  # tips mode: finger -> {out frame: surface patch tree (object frame)}
                "per_frame": per_frame,
                "rot": rot,
                "pos": pos,
                "frame_mask": np.isin(np.arange(len(pos)), frames),
                # from this output frame on, each slot's patch point is frozen (`latch`)
                "freeze_from": _freeze_frame(records, int(grasp), frame_to_out, frames, frame_weight),
                "frozen": {},  # slot -> (3,) point in the object frame
            }
        )
    for note in skipped:
        print(f"[{log_prefix}][ExternalContacts][WARN] {note}")
    source["external_grasps"] = grasps
    if not grasps:
        return {"grasps": 0}
    for g in grasps:
        print(
            f"[{log_prefix}][ExternalContacts] grasp={g['grasp']} object={g['object']} "
            f"side={'left' if g['side'] == 0 else 'right'} frames={len(g['frames'])} "
            f"slots={len(g['slots'])} vertex->slot median={g['vertex_to_slot_mm']:.1f} mm "
            f"enforce={bool(enforce)} replace_inferred={bool(replace_inferred and enforce)} "
            f"mode={'patch' if patch else 'point'} per_frame={bool(g.get('per_frame'))} tip_slots={int(g['slot_tip'].sum())} "
            f"patches={ {int(p): t.n for p, t in g['patches'].items()} }"
        )
    if not enforce:
        return {"grasps": len(grasps), "slot_frames": 0}
    # Suppression first, for every grasp, so one grasp's suppression cannot erase another's targets.
    if replace_inferred:
        for g in grasps:
            side_slots = np.flatnonzero(hand_side == g["side"])
            distances[np.ix_(g["frames"], side_slots)] = np.inf
    external = np.zeros(distances.shape, dtype=np.float32)  # each measured row's weight, 0 = none
    for g in grasps:
        rows = np.ix_(g["frames"], g["slots"])
        distances[rows] = 0.0
        object_ids[rows] = g["columns"][None, :]
        pair_vectors[np.ix_(g["frames"], g["slots"], np.arange(3))] = 0.0
        scale = np.where(g["slot_tip"], float(tip_cost_scale), 1.0) if patch else np.ones(len(g["slots"]))
        external[rows] = g["weights"][:, None] * scale[None, :]
    source["retarget_points_world"] = np.concatenate(
        [source["retarget_points_world"], np.stack(columns, axis=1)], axis=1
    ).astype(np.float32)
    source["point_object_index"] = np.concatenate(
        [source["point_object_index"], np.asarray(column_object, dtype=np.int32)]
    )
    source["external_mask"] = external
    source["external_patch_mode"] = bool(patch)
    return {"grasps": len(grasps), "slot_frames": int((external > 0).sum())}


def bind_tip_slots(
    source: dict[str, Any],
    pad_slots: dict[tuple[int, int], np.ndarray],
    pad_sites: dict[tuple[int, int], int] | None = None,
) -> int:
    """Patch mode, once the robot is known: hold each fingertip contact by the slots nearest the
    robot's own fingertip pad (`pad_slots[(side, finger)]`), not by those chosen on the human hand.
    The slots `inject` gave it stop being targeted; the pad's slots take its rows, cost and patch.
    With `pad_sites` (the pad's MuJoCo site), the rows measure the PAD's offset from the patch: the
    slots move with the pad's link, so this pulls the pad itself onto the fingertip contact.
    Returns how many fingertips were rebound."""
    if not source.get("external_patch_mode"):
        return 0
    distances, object_ids = source["distances"], source["object_ids"]
    pair_vectors, external = source["pair_vectors"], source["external_mask"]
    rebound = 0
    for g in source.get("external_grasps") or []:
        for f in list(g["tip_points"]):
            new = np.asarray(pad_slots.get((g["side"], f), []), dtype=np.int64)
            old = np.flatnonzero(g["slot_part"] == TIP_PATCH + f)
            if not len(new) or not len(old):
                continue
            frames = g["frames"]
            weight = external[frames, g["slots"][old[0]]].copy()
            column = g["columns"][old[0]]
            target = g["targets"][:, old[0]]
            # the old tip slots go back to being untargeted on these frames
            distances[np.ix_(frames, g["slots"][old])] = np.inf
            external[np.ix_(frames, g["slots"][old])] = 0.0
            keep = np.setdiff1d(np.arange(len(g["slots"])), old)
            add = np.setdiff1d(new, g["slots"][keep])  # a pad slot already held stays as it is
            g["slots"] = np.concatenate([g["slots"][keep], add])
            g["slot_part"] = np.concatenate([g["slot_part"][keep], np.full(len(add), TIP_PATCH + f)])
            g["slot_tip"] = np.concatenate([g["slot_tip"][keep], np.ones(len(add), bool)])
            g["columns"] = np.concatenate([g["columns"][keep], np.full(len(add), column)])
            g["targets"] = np.concatenate([g["targets"][:, keep], np.repeat(target[:, None], len(add), 1)], 1)
            rows = np.ix_(frames, add)
            distances[rows] = 0.0
            object_ids[rows] = column
            pair_vectors[np.ix_(frames, add, np.arange(3))] = 0.0
            external[rows] = weight[:, None]
            g.setdefault("pad_sites", {})[f] = int((pad_sites or {}).get((g["side"], f), -1))
            rebound += 1
    return rebound


def _freeze_frame(records, grasp: int, frame_to_out, frames, frame_weight) -> int:
    """The output frame the object starts moving on (the caller's `onset`), else the first frame
    at full weight."""
    if 0 <= grasp < len(records) and "onset" in records[grasp]:
        out = frame_to_out.get(int(records[grasp]["onset"]))
        if out is not None:
            return int(out)
    full = frames[np.asarray(frame_weight) >= 1.0 - 1e-6]
    return int(full[0]) if len(full) else int(frames[0])


def latch(source: dict[str, Any], frame: int, robot_points_fn, robot_tip_fn=None) -> int:
    """After `frame` is solved: freeze, for every grasp held from this frame on, the patch point of
    each of its slots not yet frozen -- the one nearest the slot (a fingertip: nearest its pad) at
    the solved pose, in the object's frame. Returns how many slots were frozen."""
    if not source.get("external_patch_mode"):
        return 0
    n = 0
    for g in source.get("external_grasps") or []:
        if frame < g["freeze_from"] or not g["frame_mask"][frame]:
            continue
        todo = [k for k, sl in enumerate(g["slots"]) if int(sl) not in g["frozen"]]
        if not todo:
            continue
        rot, pos = g["rot"][frame], g["pos"][frame]
        points = robot_points_fn(g["slots"][todo])
        for k, point in zip(todo, points):
            p = int(g["slot_part"][k])
            tree = g["patches"].get(p)
            if tree is None:
                continue
            site = g.get("pad_sites", {}).get(p - TIP_PATCH, -1) if p >= TIP_PATCH else -1
            if site >= 0 and robot_tip_fn is not None:
                point = robot_tip_fn(g["side"], p - TIP_PATCH)
            world = nearest_on_patch(np.asarray(point)[None], tree, rot, pos)[0]
            g["frozen"][int(g["slots"][k])] = (world - pos) @ rot
            n += 1
    return n


def frame_patches(source: dict[str, Any], frame: int) -> list[tuple[np.ndarray, cKDTree, np.ndarray, np.ndarray, int]]:
    """Patch mode: on `frame`, per grasp and part, (its slots, its surface patch as a tree in the
    object frame, the object's rotation and position, the pad site that stands for the slots or
    -1). The solver pulls each slot (or that site) onto the patch point nearest to it, re-found on
    every iteration."""
    if not source.get("external_patch_mode"):
        return []
    out = []
    for g in source.get("external_grasps") or []:
        if not g["frame_mask"][frame]:
            continue
        for p, tree in g["patches"].items():
            slots = g["slots"][g["slot_part"] == p]
            if not len(slots):
                continue
            site = g.get("pad_sites", {}).get(p - TIP_PATCH, -1) if p >= TIP_PATCH else -1
            per_frame = g.get("tip_frame_points", {}).get(p - TIP_PATCH) if p >= TIP_PATCH else None
            if per_frame is not None:
                # tips mode: the surface around this frame's MANO fingertip (object frame) is the fingertip's
                # patch; the bare point when no surface was near it
                timed = g.get("tip_frame_patches", {}).get(p - TIP_PATCH, {}).get(int(frame))
                tree_f = timed if timed is not None else cKDTree(np.asarray(per_frame[frame])[None])
                out.append((slots, tree_f, g["rot"][frame], g["pos"][frame], site))
                continue
            frozen = [int(sl) in g["frozen"] for sl in slots] if frame >= g["freeze_from"] else []
            if any(frozen):
                # held: the frozen points stand for the patch, one per slot (a pad's slots share one)
                pts = np.stack([g["frozen"][int(sl)] for sl, f in zip(slots, frozen) if f])
                out.append((slots[np.asarray(frozen)], cKDTree(pts if site < 0 else pts[:1]), g["rot"][frame], g["pos"][frame], site))
                slots = slots[~np.asarray(frozen)]
                if not len(slots):
                    continue
            out.append((slots, tree, g["rot"][frame], g["pos"][frame], site))
    return out


def nearest_on_patch(points: np.ndarray, tree: cKDTree, rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """World points -> the nearest patch points, in the world."""
    _, j = tree.query((np.asarray(points, dtype=np.float64) - pos) @ rot)
    return tree.data[j] @ rot.T + pos


FINGERS = {1: "thumb", 2: "index", 3: "middle", 4: "ring", 5: "pinky"}  # HAND_PARTS indices


def evaluate(qpos_seq, source, robot_points_fn, robot_tip_fn=None) -> dict[str, Any]:
    """Per grasp: how far the robot's slots are from the measured points they were given, on
    the frames the hand is ON the object (weight 1; a lead-in is approach, not contact).

    `robot_points_fn(qpos, slot_ids)` returns those slots' world positions at `qpos`. In patch
    mode also: each slot's distance to its part's surface patch, and with `robot_tip_fn(qpos,
    side, finger)` (the robot fingertip pad's world position) each touching finger's pad distance
    to the measured fingertip contact.
    """
    grasps = source.get("external_grasps") or []
    out: dict[str, Any] = {"grasps": []}
    everything = []
    for g in grasps:
        errors, patch_errors, tip_slot_errors, tip_slot_site = [], [], [], []
        tip_errors: dict[int, list[float]] = {f: [] for f in g.get("tip_points", {})}
        weights = g.get("weights", np.ones(len(g["frames"])))
        for frame in g["frames"][weights >= 1.0 - 1e-6]:
            qpos = np.asarray(qpos_seq[frame], dtype=np.float64)
            robot = robot_points_fn(qpos, g["slots"])
            target = g["targets"][frame]
            errors.append(np.linalg.norm(robot - target, axis=1))
            for p, tree in g.get("patches", {}).items():
                mine = g["slot_part"] == p
                if mine.any():
                    near = nearest_on_patch(robot[mine], tree, g["rot"][frame], g["pos"][frame])
                    (tip_slot_errors if p >= TIP_PATCH else patch_errors).append(
                        np.linalg.norm(robot[mine] - near, axis=1)
                    )
                    if p >= TIP_PATCH and robot_tip_fn is not None:
                        site = robot_tip_fn(qpos, g["side"], p - TIP_PATCH)
                        tip_slot_site.append(np.linalg.norm(robot[mine] - site, axis=1))
            if robot_tip_fn is not None:
                for f, local in g.get("tip_points", {}).items():
                    per_frame = g.get("tip_frame_points", {}).get(f)
                    if per_frame is not None:          # tips mode: this frame's MANO fingertip
                        local = np.asarray(per_frame[frame], dtype=np.float64)
                    goal = g["rot"][frame] @ local + g["pos"][frame]
                    tip_errors[f].append(float(np.linalg.norm(robot_tip_fn(qpos, g["side"], f) - goal)))
        err = np.concatenate(errors) if errors else np.zeros(0)
        perr = np.concatenate(patch_errors) if patch_errors else np.zeros(0)
        terr = np.concatenate(tip_slot_errors) if tip_slot_errors else np.zeros(0)
        tsite = np.concatenate(tip_slot_site) if tip_slot_site else np.zeros(0)
        tips = {
            FINGERS[f]: {
                "mean_m": float(np.mean(v)),
                "p95_m": float(np.percentile(v, 95)),
                "within_1cm": float(np.mean(np.asarray(v) < 0.01)),
            }
            for f, v in tip_errors.items()
            if v
        }
        everything.append(err)
        out["grasps"].append(
            {
                "grasp": g["grasp"],
                "object": g["object"],
                "side": "left" if g["side"] == 0 else "right",
                "frames": int((weights >= 1.0 - 1e-6).sum()),
                "lead_frames": int((weights < 1.0 - 1e-6).sum()),
                "slots": int(len(g["slots"])),
                "error_mean_m": float(err.mean()) if err.size else float("nan"),
                "error_p95_m": float(np.percentile(err, 95)) if err.size else float("nan"),
                "error_max_m": float(err.max()) if err.size else float("nan"),
                "patch_error_mean_m": float(perr.mean()) if perr.size else float("nan"),
                "patch_error_p95_m": float(np.percentile(perr, 95)) if perr.size else float("nan"),
                # fingertip slots: to their fingertip patch, and to the robot's fingertip pad
                "tip_slot_patch_mean_m": float(terr.mean()) if terr.size else float("nan"),
                "tip_slot_to_pad_mean_m": float(tsite.mean()) if tsite.size else float("nan"),
                "tips": tips,
            }
        )
    err = np.concatenate(everything) if everything else np.zeros(0)
    out["error_mean_m"] = float(err.mean()) if err.size else float("nan")
    out["error_p95_m"] = float(np.percentile(err, 95)) if err.size else float("nan")
    return out


def summary(result: dict[str, Any]) -> str:
    parts = []
    for g in result.get("grasps", []):
        line = (
            f"{g['object']}/{g['side']}: mean={g['error_mean_m'] * 100:.2f} cm p95={g['error_p95_m'] * 100:.2f} cm "
            f"max={g['error_max_m'] * 100:.2f} cm ({g['slots']} slots x {g['frames']} frames)"
        )
        if np.isfinite(g.get("patch_error_mean_m", float("nan"))):
            line += f" patch mean={g['patch_error_mean_m'] * 100:.2f} p95={g['patch_error_p95_m'] * 100:.2f} cm"
        if np.isfinite(g.get("tip_slot_patch_mean_m", float("nan"))):
            line += (
                f" tip slots: to tip patch {g['tip_slot_patch_mean_m'] * 100:.2f} cm,"
                f" to pad {g['tip_slot_to_pad_mean_m'] * 100:.2f} cm"
            )
        if g.get("tips"):
            line += " tips " + " ".join(
                f"{f}={t['mean_m'] * 100:.1f}cm/{t['within_1cm']:.0%}" for f, t in g["tips"].items()
            )
        parts.append(line)
    return "; ".join(parts) if parts else "none"
