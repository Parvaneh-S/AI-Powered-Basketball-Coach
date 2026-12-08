import json

import numpy as np
import pandas as pd
import pytest

from backend.app.shot_detection.auto_segment import ShotNotFoundError, detect_shot_events

FRAMES = 90
DIP, RELEASE = 40, 52


def measurements(*, right_knee=True, left_knee=True, hand_climbs=True):
    """A 30 fps single shot: the knees bend deepest at DIP, the elbow snaps straight at RELEASE."""
    frame = np.arange(FRAMES)
    knee = 175 - 45 * np.exp(-((frame - DIP) / 6.0) ** 2)
    elbow = np.where(frame < RELEASE, 60.0, 170.0)
    if hand_climbs:
        wrist_y = np.where(frame <= DIP, 900 + frame * 1.2, np.maximum(600, 948 - (frame - DIP) * 30))
    else:
        wrist_y = 900 + 5 * np.sin(frame / 4)
    return pd.DataFrame({
        "frame": frame,
        "timestamp_ms": (frame * 1000 / 30).round(),
        "left_elbow_angle": elbow,
        "right_elbow_angle": elbow,
        "left_knee_angle": knee if left_knee else np.nan,
        "right_knee_angle": knee if right_knee else np.nan,
        "left_wrist_x": 500.0,
        "left_wrist_y": wrist_y,
        "right_wrist_x": 520.0,
        "right_wrist_y": wrist_y,
    })


def detect(tmp_path, df, **options):
    csv = tmp_path / "joint_angles.csv"
    df.to_csv(csv, index=False)
    return detect_shot_events(csv, tmp_path / "events.json", **options)


def test_the_shooting_side_knee_finds_the_dip(tmp_path):
    events = detect(tmp_path, measurements())

    assert events["dip_signal"] == "right_knee_angle"
    assert events["elbow_signal"] == "right_elbow_angle"
    assert abs(events["knee_min_frame"] - DIP) <= 1
    assert events["release_frame"] == RELEASE - 1
    assert json.loads((tmp_path / "events.json").read_text())["knee_min_frame"] == events["knee_min_frame"]


def test_a_side_on_camera_that_sees_only_the_near_knee_still_finds_the_shot(tmp_path):
    events = detect(tmp_path, measurements(right_knee=False), frame_height=1080)

    assert events["dip_signal"] == "left_knee_angle"
    assert abs(events["knee_min_frame"] - DIP) <= 1
    assert events["release_frame"] == RELEASE - 1


def test_a_left_handed_shooter_uses_the_left_arm_and_knee(tmp_path):
    df = measurements(right_knee=False)
    df["right_elbow_angle"] = 90.0  # the guide arm does not extend
    events = detect(tmp_path, df, shooting_arm="left")

    assert events["dip_signal"] == "left_knee_angle"
    assert events["elbow_signal"] == "left_elbow_angle"
    assert events["release_frame"] == RELEASE - 1


def test_without_any_knee_the_hands_lowest_point_marks_the_dip(tmp_path):
    events = detect(tmp_path, measurements(right_knee=False, left_knee=False), frame_height=1080)

    assert events["dip_signal"] == "right_wrist_y"
    assert abs(events["knee_min_frame"] - DIP) <= 2
    assert events["knee_min_frame"] < events["release_frame"] + 1


def test_a_recording_without_a_shooting_motion_is_refused_with_a_clear_message(tmp_path):
    df = measurements(right_knee=False, left_knee=False, hand_climbs=False)

    with pytest.raises(ShotNotFoundError, match="No shot could be found"):
        detect(tmp_path, df, frame_height=1080)


def test_nothing_tracked_is_refused_with_a_clear_message(tmp_path):
    df = measurements(right_knee=False, left_knee=False)
    df[["right_wrist_y", "left_wrist_y"]] = np.nan

    with pytest.raises(ShotNotFoundError, match="whole body"):
        detect(tmp_path, df)
