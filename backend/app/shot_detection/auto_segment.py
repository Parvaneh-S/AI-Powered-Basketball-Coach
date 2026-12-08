
from pathlib import Path
import json

import numpy as np
import pandas as pd


# Share of the dip window a knee must be measured in to locate the dip from it.
# Below this (e.g. the feet are out of the picture), the shooting hand's lowest
# point - the ball dip - stands in for the deepest knee bend.
MIN_KNEE_COVERAGE = 0.3
DIP_BEFORE_RISE_S = 1.5  # the dip is looked for this long before the hand's rise
RISE_SPAN_S = 0.1  # the hand's rise is measured over this long
# Without the shooting-side knee, a shot must show the shooting hand climbing at
# least this share of the frame height within a second of the dip. A catch or a
# hand that never goes up (e.g. a recording that starts after the release) does not.
MIN_SHOT_CLIMB = 0.10

NO_SHOT_MESSAGE = (
    "No shot could be found in this video: the player's shooting motion was not "
    "visible. Record the whole shot, from before the ball dips until after it "
    "leaves the hands, with the player's whole body, feet included, in the picture."
)


class ShotNotFoundError(ValueError):
    """The recording does not show a shooting motion that can be analysed."""


def largest_climb(wrist_y):
    """Biggest upward move of the hand (in image pixels) within wrist_y, in time order."""
    lowest, climb = -np.inf, 0.0
    for value in wrist_y:
        if np.isfinite(value):
            lowest = max(lowest, value)  # image y grows downward
            climb = max(climb, lowest - value)
    return climb


def smoothed(values):
    """Rolling median, for detection only; the CSV is not changed."""
    return pd.Series(values).rolling(window=5, center=True, min_periods=3).median().to_numpy()


def shooting_rise(df, last, shooting_arm, fps):
    """Index where the shooting hand moves up fastest (the shot itself), or None."""
    column = f"{shooting_arm}_wrist_y"
    if column not in df.columns:
        return None
    wrist = smoothed(df[column].to_numpy(dtype=float))
    span = max(1, round(RISE_SPAN_S * fps))
    rise = np.full(len(wrist), np.nan)
    rise[span:] = wrist[:-span] - wrist[span:]  # image y grows downward
    rise[last:] = np.nan
    if not np.isfinite(rise).any():
        return None
    return int(np.nanargmax(rise))


def dip_signal(df, lo, hi, shooting_arm):
    """The smoothed signal whose minimum in [lo, hi) marks the dip, and its column.

    Both knees bend together in a free throw, so the better-measured knee is used:
    a side-on camera sees only the near leg. Without a usable knee, the shooting
    hand's height stands in (negated image y, so lower in the picture is smaller).
    """
    coverage = {
        column: float(df[column].iloc[lo:hi].notna().mean())
        for column in (f"{shooting_arm}_knee_angle", "left_knee_angle", "right_knee_angle")
        if column in df.columns
    }
    if coverage:
        column = max(coverage, key=coverage.get)  # ties keep the shooting side
        if coverage[column] >= MIN_KNEE_COVERAGE:
            return smoothed(df[column].to_numpy(dtype=float)), column
    wrist = f"{shooting_arm}_wrist_y"
    if wrist in df.columns and df[wrist].iloc[lo:hi].notna().any():
        return smoothed(-df[wrist].to_numpy(dtype=float)), wrist
    raise ShotNotFoundError(NO_SHOT_MESSAGE)


def detect_shot_events(csv_path, output_path, annotation_path=None, shooting_arm="right",
                       frame_height=None):
    """Find the shot's start, deepest dip and release in the pose measurements.

    frame_height (pixels), when given, lets a shot found without the
    shooting-side knee be checked for a real upward hand movement.
    """
    df = pd.read_csv(csv_path).sort_values("frame").reset_index(drop=True)

    if shooting_arm not in ("left", "right"):
        raise ValueError("shooting_arm must be 'left' or 'right'")

    elbow_column = f"{shooting_arm}_elbow_angle"
    required = ["frame", "timestamp_ms", elbow_column]

    if any(col not in df.columns for col in required):
        raise ValueError("Required measurement columns are missing")

    if len(df) < 15:
        raise ValueError("Not enough video frames")

    frame = df["frame"].to_numpy(dtype=int)
    time = df["timestamp_ms"].to_numpy(dtype=float)
    elbow = df[elbow_column].to_numpy(dtype=float)

    # Approximate recorded video frame rate
    step_ms = float(np.median(np.diff(time)))
    if step_ms <= 0:
        raise ValueError("Invalid timestamps")

    fps = 1000.0 / step_ms

    # Single-shot assumption: shooting preparation occurs
    # in the first 70% of this recording.
    search_end = max(1, int(len(df) * 0.70))

    # STEP 1: Identify the deepest dip.
    # When the shooting-side knee is tracked, its deepest flexion in the
    # search range. Otherwise (e.g. a side-on camera that sees only the
    # near leg, or feet out of the picture) the dip is looked for in the
    # 1.5 s before the shooting hand's fastest rise, from the other knee
    # or, failing that, the hand's lowest point: a barely tracked knee
    # can otherwise put the "dip" anywhere in the clip.
    lo, hi = 0, search_end
    side_knee = f"{shooting_arm}_knee_angle"
    fallback = not (
        side_knee in df.columns
        and df[side_knee].iloc[lo:hi].notna().mean() >= MIN_KNEE_COVERAGE
    )
    if not fallback:
        knee_smooth, dip_column = smoothed(df[side_knee].to_numpy(dtype=float)), side_knee
    else:
        rise_idx = shooting_rise(df, search_end + round(1.0 * fps), shooting_arm, fps)
        if rise_idx is not None:
            lo, hi = max(0, rise_idx - round(DIP_BEFORE_RISE_S * fps)), rise_idx + 1
        knee_smooth, dip_column = dip_signal(df, lo, hi, shooting_arm)

    knee_candidates = np.where(
        np.isfinite(knee_smooth[lo:hi])
    )[0] + lo

    if len(knee_candidates) == 0:
        raise ValueError("No usable knee measurements")

    knee_idx = int(
        knee_candidates[
            np.argmin(knee_smooth[knee_candidates])
        ]
    )

    wrist_column = f"{shooting_arm}_wrist_y"
    if fallback and frame_height and wrist_column in df.columns:
        after_dip = smoothed(df[wrist_column].to_numpy(dtype=float))[
            knee_idx:knee_idx + round(1.0 * fps) + 1
        ]
        if largest_climb(after_dip) < MIN_SHOT_CLIMB * frame_height:
            raise ShotNotFoundError(NO_SHOT_MESSAGE)

    # STEP 2: Estimate shot start.
    # Look backward up to 0.9 seconds for the knee angle
    # preceding flexion. This is a preliminary heuristic.
    lookback = round(0.9 * fps)
    left = max(0, knee_idx - lookback)

    candidates = np.where(
        np.isfinite(knee_smooth[left:knee_idx + 1])
    )[0] + left

    start_idx = int(
        candidates[np.argmax(knee_smooth[candidates])]
    )

    # STEP 3: Estimate release from rapid elbow extension.
    # Search after deepest knee flexion for up to 1 second.
    right = min(len(df) - 1, knee_idx + round(1.0 * fps))

    release_candidates = []

    for i in range(knee_idx + 1, right + 1):
        # Compare only truly consecutive, valid frames.
        if not (np.isfinite(elbow[i]) and np.isfinite(elbow[i - 1])):
            continue

        if frame[i] != frame[i - 1] + 1:
            continue

        delta = elbow[i] - elbow[i - 1]

        if delta > 0:
            release_candidates.append((delta, i))

    if not release_candidates:
        # No elbow extension after the dip: no release to find.
        raise ShotNotFoundError(NO_SHOT_MESSAGE)

    largest_change, extension_idx = max(
        release_candidates,
        key=lambda item: item[0],
    )

    # A rapid elbow extension is only a proxy for release.
    # Use the frame immediately preceding the largest jump.
    release_idx = extension_idx - 1

    prediction = {
        "video": Path(csv_path).stem,
        "method": "pose_angle_heuristic_v2",
        "dip_signal": dip_column,
        "elbow_signal": elbow_column,
        "start_frame": int(frame[start_idx]),
        "start_time_ms": int(time[start_idx]),
        "knee_min_frame": int(frame[knee_idx]),
        "release_frame": int(frame[release_idx]),
        "release_time_ms": int(time[release_idx]),
        "max_elbow_change_deg_per_frame": round(
            float(largest_change), 2
        ),
        "end_frame": None,
        "outcome": "unknown",
        "status": "experimental_review_required",
    }

    # Validate AFTER prediction, never use manual values
    # to select predicted events.
    if annotation_path and Path(annotation_path).exists():
        with open(annotation_path, encoding="utf-8") as f:
            actual = json.load(f)

        prediction["validation"] = {
            "manual_start_frame": actual["start_frame"],
            "manual_release_frame": actual["release_frame"],
            "start_error_frames": abs(
                prediction["start_frame"] - actual["start_frame"]
            ),
            "release_error_frames": abs(
                prediction["release_frame"] - actual["release_frame"]
            ),
        }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(prediction, f, indent=2)

    print(json.dumps(prediction, indent=2))
    print(f"\nSaved to: {output_path}")

    return prediction



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Detect basketball shot events"
    )

    parser.add_argument(
        "video_stem",
        help="Video name without extension, e.g. free_throw_01"
    )

    args = parser.parse_args()

    root = Path(__file__).resolve().parents[3]
    output_dir = root / "outputs" / args.video_stem

    csv_path = output_dir / "joint_angles.csv"
    annotation_path = output_dir / "shot_annotations.json"

    if not csv_path.is_file():
        parser.error(f"Measurements not found: {csv_path}")

    detect_shot_events(
        csv_path=csv_path,
        output_path=(
            output_dir / "predicted_shot_events.json"
        ),
        annotation_path=(
            annotation_path
            if annotation_path.exists()
            else None
        ),
    )

