"""Measurements from observed tracks in usable frames only."""

import math

import numpy as np
import pandas as pd

from .tracking import Clip

SPRINT_THRESHOLD_MPS = 7.0


def _usable_rows(clip: Clip) -> pd.DataFrame:
    usable = np.fromiter((clip.usable(f) for f in range(clip.meta.n_frames)), bool)
    df = clip.frames
    return df.loc[df.observed & usable[df.frame.to_numpy()]]


def track_kinematics(clip: Clip, max_speed: float = 12.0) -> pd.DataFrame:
    df = (
        clip.frames.loc[clip.frames.role != "ball"]
        .sort_values(["track_id", "frame"])
        .copy()
    )
    groups = df.groupby("track_id", sort=False)
    dx, dy = groups.x.diff(), groups.y.diff()
    distance = np.hypot(dx, dy)
    usable = clip._usable[df.frame.to_numpy()]
    eligible = df.observed & usable
    previous_eligible = eligible.groupby(df.track_id).shift(fill_value=False)
    valid = groups.frame.diff().eq(1) & eligible & previous_eligible
    speed = distance * clip.meta.fps
    valid &= speed.le(max_speed)
    result = df[["frame", "track_id"]].copy()
    result["speed_mps"] = speed.where(valid)
    result["cum_distance_m"] = distance.where(valid, 0).groupby(df.track_id).cumsum()
    return result.sort_values(["frame", "track_id"]).reset_index(drop=True)


def possession(clip: Clip, radius_m: float = 2.5) -> pd.DataFrame:
    result = pd.DataFrame({"frame": np.arange(clip.meta.n_frames, dtype="int32")})
    df = _usable_rows(clip)
    balls = df.loc[df.role == "ball", ["frame", "x", "y"]].drop_duplicates("frame")
    players = df.loc[df.role.isin(["home", "away"])]
    near = players.merge(balls, on="frame", suffixes=("", "_ball"))
    near["distance"] = np.hypot(near.x - near.x_ball, near.y - near.y_ball)
    owners = (
        near.loc[near.distance <= radius_m]
        .sort_values(["distance", "track_id"])
        .drop_duplicates("frame")
        .set_index("frame")
    )
    result["owner_track_id"] = result.frame.map(owners.track_id).astype("Int32")
    result["owner_role"] = result.frame.map(owners.role).astype("string")
    return result


def _share(owners: pd.DataFrame) -> dict[str, float]:
    counts = owners.owner_role.value_counts()
    total = int(counts.sum())
    return {
        role: float(counts.get(role, 0) / total) if total else 0.0
        for role in ("home", "away")
    }


def possession_share(clip: Clip) -> dict[str, float]:
    return _share(possession(clip))


def _pass_events(owners: pd.DataFrame) -> np.ndarray:
    events = np.zeros((len(owners), 2), dtype=np.int64)
    known = owners.dropna()
    previous_id, previous_role = known.owner_track_id.shift(), known.owner_role.shift()
    changed = known.owner_track_id.ne(previous_id).fillna(False).to_numpy(
        dtype=bool
    ) & known.owner_role.eq(previous_role).fillna(False).to_numpy(dtype=bool)
    for column, role in enumerate(("home", "away")):
        events[known.index, column] = changed & known.owner_role.eq(role).to_numpy(
            dtype=bool
        )
    return events


def _passes(owners: pd.DataFrame) -> dict[str, int]:
    totals = _pass_events(owners).sum(axis=0)
    return {role: int(totals[i]) for i, role in enumerate(("home", "away"))}


def cumulative_team_stats(clip: Clip) -> tuple[np.ndarray, np.ndarray]:
    """Inclusive running possession shares and pass counts; columns home, away."""
    owners = possession(clip)
    counts = np.column_stack(
        [
            owners.owner_role.eq(role).fillna(False).to_numpy(dtype=bool)
            for role in ("home", "away")
        ]
    ).cumsum(axis=0)
    total = counts.sum(axis=1, keepdims=True)
    shares = np.divide(
        counts, total, out=np.zeros(counts.shape, dtype=float), where=total != 0
    )
    return shares, _pass_events(owners).cumsum(axis=0)


def pass_count(clip: Clip) -> dict[str, int]:
    return _passes(possession(clip))


def heatmap(clip: Clip, role: str, cell_m: float = 1.0) -> np.ndarray:
    if not math.isfinite(cell_m) or cell_m <= 0:
        raise ValueError("cell_m must be positive")
    df = _usable_rows(clip)
    df = df.loc[df.role == role]
    length, width = clip.meta.pitch_length, clip.meta.pitch_width
    xedges = (
        np.minimum(np.arange(math.ceil(length / cell_m) + 1) * cell_m, length)
        - length / 2
    )
    yedges = (
        np.minimum(np.arange(math.ceil(width / cell_m) + 1) * cell_m, width) - width / 2
    )
    return np.histogram2d(df.y, df.x, bins=(yedges, xedges))[0].astype("int64")


def team_hull(clip: Clip, frame: int, role: str) -> np.ndarray:
    empty = np.empty((0, 2), dtype=float)
    if not clip.usable(frame):
        return empty
    df = clip.at(frame)
    points = sorted(
        set(map(tuple, df.loc[df.observed & df.role.eq(role), ["x", "y"]].to_numpy()))
    )
    if len(points) < 3:
        return empty

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(sequence):
        hull = []
        for p in sequence:
            while len(hull) >= 2 and cross(hull[-2], hull[-1], p) <= 0:
                hull.pop()
            hull.append(p)
        return hull

    hull = half(points)[:-1] + half(reversed(points))[:-1]
    return np.array(hull, dtype=float) if len(hull) >= 3 else empty


def summary(clip: Clip) -> dict:
    owners = possession(clip)
    kinetics = track_kinematics(clip)
    observed = _usable_rows(clip).groupby("track_id").size()
    roles = clip.frames.drop_duplicates("track_id").set_index("track_id").role
    smooth_df = smoothed_speed(clip)
    smooth = smooth_df.groupby("track_id").speed_mps.max()
    sprint_counts = _sprints_from_speed(clip, smooth_df, SPRINT_THRESHOLD_MPS, 1.0).groupby("track_id").size()
    tracks = {}
    for track, group in kinetics.groupby("track_id", sort=True):
        speeds = group.speed_mps.dropna()
        tracks[str(track)] = {
            "role": str(roles.loc[track]),
            "distance_m": float(group.cum_distance_m.max()),
            "top_speed_mps": float(speeds.max()) if len(speeds) else None,
            "mean_speed_mps": float(speeds.mean()) if len(speeds) else None,
            "observed_frames": int(observed.get(track, 0)),
            "top_speed_smoothed_mps": float(smooth[track])
            if track in smooth and pd.notna(smooth[track])
            else None,
            "sprints": int(sprint_counts.get(track, 0)),
        }
    series = position_series(clip)
    teams = {}
    for role in ("home", "away"):
        teams[role] = {}
        for column, label in [
            ("width", "width_m"),
            ("length", "length_m"),
            ("area", "area_m2"),
            ("line", "line_height_m"),
            ("space", "space_share"),
        ]:
            values = series[f"{role}_{column}"].dropna()
            teams[role][f"mean_{label}"] = float(values.mean()) if len(values) else None
        teams[role]["frames_measured"] = int(series[f"{role}_width"].notna().sum())
        teams[role]["line_frames"] = int(series[f"{role}_line"].notna().sum())
        teams[role]["space_frames"] = int(series[f"{role}_space"].notna().sum())
    directions = attack_directions(clip)
    direction_info = {
        **(directions or {}),
        "source": "metadata"
        if clip.meta.home_attacks
        else "inferred"
        if directions
        else None,
    }
    return {
        "possession_share": _share(owners),
        "pass_count": _passes(owners),
        "tracks": tracks,
        "teams": teams,
        "attack_directions": direction_info,
    }


def attack_directions(clip: Clip) -> dict[str, int] | None:
    if clip.meta.home_attacks is not None:
        sign = 1 if clip.meta.home_attacks == "right" else -1
        return {"home": sign, "away": -sign}
    df = _usable_rows(clip)
    df = df.loc[df.role.isin(["home", "away"])]
    means = df.groupby(["frame", "role"]).x.agg(["mean", "count"])
    valid = means["mean"].where(means["count"] >= 4).unstack("role")
    if not {"home", "away"} <= set(valid.columns):
        return None
    differences = (valid.home - valid.away).dropna()
    if differences.empty or abs(differences.median()) < 3:
        return None
    sign = 1 if differences.median() < 0 else -1
    windows = differences.groupby(np.floor(differences.index / (10 * clip.meta.fps)))
    for _, window in windows:
        if len(window) >= 25:
            median = window.median()
            if abs(median) < 3 or (1 if median < 0 else -1) != sign:
                return None
    return {"home": sign, "away": -sign}


def smoothed_speed(
    clip: Clip, window_s: float = 0.6, max_speed: float = 12.0
) -> pd.DataFrame:
    """Centred displacement speed, requiring every sample in the window."""
    if (
        not math.isfinite(window_s)
        or window_s <= 0
        or not math.isfinite(max_speed)
        or max_speed <= 0
    ):
        raise ValueError("window and max speed must be positive")
    k = max(1, round(window_s * clip.meta.fps / 2))
    df = clip.frames.loc[clip.frames.role.isin(["home", "away"])].sort_values(
        ["track_id", "frame"]
    )
    parts = []
    for _, group in df.groupby("track_id", sort=False):
        frames = group.frame.to_numpy()
        xy = group[["x", "y"]].to_numpy(dtype=float)
        eligible = group.observed.to_numpy() & clip._usable[frames]
        speeds = np.full(len(group), np.nan)
        if len(group) > 2 * k:
            count = np.concatenate(([0], np.cumsum(~eligible)))
            valid = (frames[2 * k :] - frames[: -2 * k] == 2 * k) & (
                count[2 * k + 1 :] - count[: -2 * k - 1] == 0
            )
            values = (
                np.linalg.norm(xy[2 * k :] - xy[: -2 * k], axis=1)
                * clip.meta.fps
                / (2 * k)
            )
            speeds[k:-k] = np.where(valid & (values <= max_speed), values, np.nan)
        part = group[["frame", "track_id"]].copy()
        part["speed_mps"] = speeds
        parts.append(part)
    if not parts:
        return pd.DataFrame(
            {
                "frame": pd.Series(dtype="int32"),
                "track_id": pd.Series(dtype="int32"),
                "speed_mps": pd.Series(dtype=float),
            }
        )
    return pd.concat(parts).sort_values(["frame", "track_id"]).reset_index(drop=True)


def _sprints_from_speed(
    clip: Clip, data: pd.DataFrame, threshold_mps: float, min_duration_s: float
) -> pd.DataFrame:
    rows = []
    for track, group in data.groupby("track_id", sort=False):
        group = group.sort_values("frame")
        runs = (group.speed_mps.notna() & (group.speed_mps < threshold_mps)).cumsum()
        high = group.loc[group.speed_mps >= threshold_mps]
        for _, run in high.groupby(runs.loc[high.index]):
            if len(run) / clip.meta.fps >= min_duration_s:
                rows.append(
                    (
                        int(track),
                        int(run.frame.iloc[0]),
                        int(run.frame.iloc[-1]),
                        float(run.speed_mps.max()),
                    )
                )
    return pd.DataFrame(
        rows, columns=["track_id", "start_frame", "end_frame", "top_speed_mps"]
    )


def sprints(
    clip: Clip, threshold_mps: float | None = None, min_duration_s: float = 1.0
) -> pd.DataFrame:
    """Merge unknown gaps; only measured speeds count toward sprint duration."""
    if threshold_mps is None:
        threshold_mps = SPRINT_THRESHOLD_MPS
    if (
        not math.isfinite(threshold_mps)
        or threshold_mps <= 0
        or not math.isfinite(min_duration_s)
        or min_duration_s <= 0
    ):
        raise ValueError("sprint threshold and duration must be positive")
    return _sprints_from_speed(clip, smoothed_speed(clip), threshold_mps, min_duration_s)


def _position_points(clip):
    """Index immutable Clip rows once, avoiding pandas work in the frame loop."""
    if not hasattr(clip, "_position_points"):
        df = _usable_rows(clip)
        roles_arr = df.role.to_numpy()
        is_home = roles_arr == "home"
        is_away = roles_arr == "away"
        mask = is_home | is_away
        if not mask.any():
            clip._position_points = {}
        else:
            frames = df.frame.to_numpy(dtype=np.int64)[mask]
            away_bit = is_away[mask].astype(np.int64)
            xy = df[["x", "y"]].to_numpy(dtype=np.float32)[mask]
            keys = frames * 2 + away_bit
            order = np.argsort(keys, kind="mergesort")
            sorted_keys = keys[order]
            sorted_xy = xy[order]
            uniq_keys, split_idx = np.unique(sorted_keys, return_index=True)
            chunks = np.split(sorted_xy, split_idx[1:])
            role_names = ("home", "away")
            clip._position_points = {
                (int(k // 2), role_names[int(k % 2)]): chunk
                for k, chunk in zip(uniq_keys, chunks)
            }
    return clip._position_points


def _keeper_excluded(points, sign, meta):
    if sign is None or len(points) < 2:
        return points
    depth = sign * points[:, 0]
    order = np.argsort(depth)
    i, j = order[:2]
    if (
        0 <= depth[i] + meta.pitch_length / 2 <= 16.5
        and abs(points[i, 1]) <= 20.16
        and depth[j] - depth[i] >= 3
    ):
        return np.delete(points, i, axis=0)
    return points


def _hull(points):
    points = sorted(set(map(tuple, points)))
    if len(points) < 3:
        return np.empty((0, 2))

    def half(sequence):
        result = []
        for p in sequence:
            while len(result) >= 2:
                a, b = result[-2:]
                if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0:
                    break
                result.pop()
            result.append(p)
        return result

    return np.asarray(half(points)[:-1] + half(reversed(points))[:-1])


def _shape(points):
    if len(points) < 4:
        return None
    hull = _hull(points)
    area = (
        abs(
            np.sum(
                hull[:, 0] * np.roll(hull[:, 1], -1)
                - hull[:, 1] * np.roll(hull[:, 0], -1)
            )
        )
        / 2
        if len(hull) >= 3
        else 0.0
    )
    return {
        "n": len(points),
        "width_m": float(np.ptp(points[:, 1])),
        "length_m": float(np.ptp(points[:, 0])),
        "area_m2": float(area),
        "centroid": tuple(map(float, points.mean(axis=0))),
    }


def _team_points(clip, frame, role, directions):
    points = _position_points(clip).get((frame, role), np.empty((0, 2)))
    return _keeper_excluded(
        points, directions.get(role) if directions else None, clip.meta
    )


def team_shape(clip: Clip, frame: int, role: str) -> dict | None:
    if role not in ("home", "away") or not clip.usable(frame):
        return None
    return _shape(_team_points(clip, frame, role, attack_directions(clip)))


def team_shape_hull(clip: Clip, frame: int, role: str) -> np.ndarray:
    """Outline of exactly the players included in the shape measurement."""
    if role not in ("home", "away") or not clip.usable(frame):
        return np.empty((0, 2))
    points = _team_points(clip, frame, role, attack_directions(clip))
    return _hull(points) if len(points) >= 4 else np.empty((0, 2))


def _inside(polygon, points):
    """Convex polygon inclusion, including its boundary, for arbitrary winding."""
    result_positive = np.ones(len(points), dtype=bool)
    result_negative = result_positive.copy()
    n = len(polygon)
    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]
        cross = (b[0] - a[0]) * (points[:, 1] - a[1]) - (b[1] - a[1]) * (
            points[:, 0] - a[0]
        )
        result_positive &= cross >= -1e-6
        result_negative &= cross <= 1e-6
    return result_positive | result_negative


def _line(clip, frame, points, sign):
    if sign is None or len(points) < 4:
        return None
    x = points[np.argmin(sign * points[:, 0]), 0]
    polygon = clip.visible_polygon(frame)
    edge = clip.meta.pitch_width / 2 - 0.5
    if (
        polygon is None
        or not _inside(
            polygon, np.array([[x - sign * 5, -edge], [x - sign * 5, edge]])
        ).all()
    ):
        return None
    return {"x": float(x), "height_m": float(sign * x + clip.meta.pitch_length / 2)}


def defensive_line(clip: Clip, frame: int, role: str) -> dict | None:
    directions = attack_directions(clip)
    if not directions or role not in directions or not clip.usable(frame):
        return None
    return _line(
        clip, frame, _team_points(clip, frame, role, directions), directions[role]
    )


def _control(clip, frame, cell_m, points):
    if not clip.usable(frame) or any(len(p) < 3 for p in points):
        return None
    polygon = clip.visible_polygon(frame)
    if polygon is None:
        return None
    nx, ny = (
        round(clip.meta.pitch_length / cell_m),
        round(clip.meta.pitch_width / cell_m),
    )
    if nx < 1 or ny < 1:
        raise ValueError("cell size exceeds pitch dimensions")
    xs = ((np.arange(nx, dtype=np.float32) + 0.5) / nx - 0.5) * clip.meta.pitch_length
    ys = ((np.arange(ny, dtype=np.float32) + 0.5) / ny - 0.5) * clip.meta.pitch_width
    distances = [
        np.min(
            (xs[None, :, None] - p[:, 0]) ** 2 + (ys[:, None, None] - p[:, 1]) ** 2,
            axis=2,
        )
        for p in points
    ]
    grid = np.where(
        distances[0] < distances[1], 0, np.where(distances[1] < distances[0], 1, -1)
    ).astype("int8")
    if clip.view is None:
        visible = np.ones(grid.shape, dtype=bool)
    else:
        xx, yy = np.meshgrid(xs, ys)
        visible = _inside(polygon, np.column_stack((xx.ravel(), yy.ravel()))).reshape(
            ny, nx
        )
    grid[~visible] = -1
    count = int(visible.sum())
    if count == 0:
        return None
    return grid, {
        role: float(np.count_nonzero(grid == i) / count)
        for i, role in enumerate(("home", "away"))
    }


def space_control(
    clip: Clip, frame: int, cell_m: float = 1.0
) -> tuple[np.ndarray, dict[str, float]] | None:
    if not math.isfinite(cell_m) or cell_m <= 0:
        raise ValueError("cell_m must be positive")
    data = _position_points(clip)
    return _control(
        clip,
        frame,
        cell_m,
        [data.get((frame, r), np.empty((0, 2))) for r in ("home", "away")],
    )


def position_series(clip: Clip) -> pd.DataFrame:
    """Current-frame measurements. Cached for an immutable clip and direction."""
    key = clip.meta.home_attacks
    if getattr(clip, "_position_series_key", object()) == key:
        return clip._position_series
    directions = attack_directions(clip)
    columns = [
        f"{r}_{name}"
        for r in ("home", "away")
        for name in ("width", "length", "area", "line", "n", "line_x")
    ]
    columns += ["home_space", "away_space"]
    values = np.full((clip.meta.n_frames, len(columns)), np.nan)
    data = _position_points(clip)
    for frame in range(clip.meta.n_frames):
        if not clip.usable(frame):
            continue
        for i, role in enumerate(("home", "away")):
            points = _team_points(clip, frame, role, directions)
            shape = _shape(points)
            if shape is not None:
                values[frame, i * 6 : i * 6 + 3] = (
                    shape["width_m"],
                    shape["length_m"],
                    shape["area_m2"],
                )
                values[frame, i * 6 + 4] = shape["n"]
            line = _line(clip, frame, points, directions[role] if directions else None)
            if line is not None:
                values[frame, i * 6 + 3] = line["height_m"]
                values[frame, i * 6 + 5] = line["x"]
        control = _control(
            clip,
            frame,
            1.0,
            [data.get((frame, r), np.empty((0, 2))) for r in ("home", "away")],
        )
        if control is not None:
            values[frame, -2:] = control[1]["home"], control[1]["away"]
    clip._position_series = pd.DataFrame(values, columns=columns)
    clip._position_series_key = key
    return clip._position_series
