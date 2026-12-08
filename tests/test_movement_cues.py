"""The takeaway's movement drawn as an arrow on the player's own frame."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend.app.agent.movement_cues import (
    MOVEMENTS, arrow_path, facing, matches_takeaway, player_crop, takeaway_visual,
)
from frontend.coaching import cue_html

WIDTH, HEIGHT = 800, 450
# A right-handed player standing at x = 0.3, facing right (hands in front at release).
STANDING = {"12": [0.30, 0.40], "14": [0.33, 0.48], "16": [0.36, 0.44],
            "24": [0.30, 0.60], "26": [0.31, 0.72], "28": [0.30, 0.85]}
RELEASE = {"12": [0.30, 0.40], "14": [0.34, 0.33], "16": [0.37, 0.25]}


def pixels(points):
    return [np.array([x * WIDTH, y * HEIGHT]) for x, y in points]


def test_takeaway_words_must_name_the_movement():
    assert matches_takeaway("arm_extend_up", "Finish with your arm reaching high.")
    assert matches_takeaway("knee_bend_deeper", "Bend your knees a little more.")
    assert not matches_takeaway("knee_bend_deeper", "Finish with your arm reaching high.")
    assert not matches_takeaway("arm_extend_up", None)
    assert not matches_takeaway("cartwheel", "Finish with your arm reaching high.")


def test_facing_comes_from_the_hands_at_release():
    assert facing(RELEASE, STANDING, "right") == 1
    mirrored = {key: [1 - x, y] for key, (x, y) in RELEASE.items()}
    assert facing(mirrored, None, "right") == -1
    assert facing(None, None, "right") == 0


def test_arm_arrow_points_up_and_toward_the_basket():
    start, end = arrow_path("arm_extend_up", STANDING, None, "right", WIDTH, HEIGHT, toward=1)
    assert end[1] < start[1] and end[0] > start[0]
    start, end = arrow_path("arm_extend_up", STANDING, None, "right", WIDTH, HEIGHT, toward=-1)
    assert end[1] < start[1] and end[0] < start[0]
    # Without knowing which way the player faces, no arm arrow is guessed.
    assert arrow_path("arm_extend_up", STANDING, None, "right", WIDTH, HEIGHT) is None


def test_leg_arrows_point_down_to_load_and_up_to_drive():
    hip = pixels([STANDING["24"]])[0]
    down = arrow_path("knee_bend_deeper", STANDING, None, "right", WIDTH, HEIGHT)
    up = arrow_path("legs_drive_up", STANDING, None, "right", WIDTH, HEIGHT)
    assert np.allclose(down[0], hip) and down[-1][1] > hip[1]
    assert np.allclose(up[0], hip) and up[-1][1] < hip[1]


def test_rhythm_arrow_is_a_curve_from_the_set_point_to_the_release():
    path = arrow_path("smooth_rhythm", RELEASE, STANDING, "right", WIDTH, HEIGHT)
    assert len(path) > 3
    assert np.allclose(path[0], pixels([STANDING["16"]])[0]) and np.allclose(path[-1], pixels([RELEASE["16"]])[0])


def test_missing_joints_draw_nothing():
    partial = {key: value for key, value in STANDING.items() if key != "14"}
    assert arrow_path("elbow_under_ball", partial, None, "right", WIDTH, HEIGHT) is None
    assert arrow_path("elbow_under_ball", {**STANDING, "14": [1.4, 0.2]}, None, "right", WIDTH, HEIGHT) is None


def test_crop_frames_the_player_and_the_arrow_inside_the_picture():
    path = arrow_path("arm_extend_up", STANDING, None, "right", WIDTH, HEIGHT, toward=1)
    x, y, w, h = player_crop(STANDING, path, WIDTH, HEIGHT)
    assert 0 <= x and 0 <= y and x + w <= WIDTH and y + h <= HEIGHT
    assert w / h == pytest.approx(0.8)
    for px, py in [*pixels(STANDING.values()), *path]:
        assert x <= px <= x + w and y <= py <= y + h


@pytest.fixture
def recorded(tmp_path):
    shot = SimpleNamespace(shot_id="shot_a", video_id="video_a", shot_number=3, session_id=7, outcome="missed",
                           conditions={"shooting_arm": "right"},
                           analysis={"shot_events": {"start_frame": 10, "release_frame": 20}})
    folder = tmp_path / "outputs" / "video_a"
    folder.mkdir(parents=True)
    (folder / "pose_landmarks.json").write_text(json.dumps({"10": STANDING, "20": RELEASE, "24": STANDING}))
    jpg = cv2.imencode(".jpg", np.zeros((HEIGHT, WIDTH, 3), np.uint8))[1].tobytes()
    frames = {"follow_through": 24, "release": 20, "knee_dip": 24}

    def video_frames(shot_id, phases):
        phase = phases[0]
        if phase not in frames:
            return []
        return [(SimpleNamespace(id=f"frame:{shot_id}:{phase}:{frames[phase]}", frame=frames[phase]), jpg)]

    tools = SimpleNamespace(session_id=None, shots=[shot], session_shots=[], video_frames=video_frames)
    return SimpleNamespace(tools=tools, anchor=None), tmp_path


@pytest.mark.parametrize("movement", sorted(MOVEMENTS))
def test_visual_uses_a_frame_of_the_players_own_shot(recorded, movement):
    ctx, root = recorded
    visual = takeaway_visual(ctx, movement, root=root)
    assert visual["shot_id"] == "shot_a" and visual["phase"] == MOVEMENTS[movement]["phases"][0]
    assert visual["reference_id"] == f"frame:shot_a:{visual['phase']}:{visual['frame']}"
    assert visual["image_size"] == [WIDTH, HEIGHT] and len(visual["path"]) >= 2
    assert all(0 < value < 1 for point in visual["path"] for value in point)
    x, y, w, h = visual["crop"]
    assert 0 <= x and 0 <= y and x + w <= 1.0001 and y + h <= 1.0001


def test_no_visual_without_pose_landmarks(recorded):
    ctx, root = recorded
    (root / "outputs" / "video_a" / "pose_landmarks.json").unlink()
    assert takeaway_visual(ctx, "arm_extend_up", root=root) is None
    assert takeaway_visual(ctx, "not_a_movement", root=root) is None


def test_cue_html_is_plain_html_with_the_frame_and_an_animated_arrow():
    visual = {"label": "Reach <up>", "image_size": [WIDTH, HEIGHT], "crop": [0.2, 0.1, 0.3, 0.6],
              "path": [[0.3, 0.5], [0.35, 0.3]]}
    html = cue_html(visual, b"jpeg-bytes")
    assert "<svg" not in html and "<script" not in html  # st.html keeps HTML only
    assert 'src="data:image/jpeg;base64,anBlZy1ieXRlcw=="' in html
    assert "offset-path:path('M " in html and html.count('class="sc-cue-dot"') >= 3
    assert 'aria-label="Reach &lt;up&gt;"' in html
