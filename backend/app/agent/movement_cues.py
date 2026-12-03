"""Turn the coach's key takeaway into an arrow on one of the player's own frames.

The model only names the movement (one of MOVEMENTS). The frame, the joint positions and the
arrow geometry all come from the player's saved recording and pose landmarks, so the arrow is
anchored to the player's actual body. The arrow shows the direction of the suggested movement;
it is not a measurement.
"""

import math
import re

import cv2
import numpy as np

from backend.app.agent.evidence import ROOT
from backend.app.agent.video import stored_landmarks
from backend.app.measurements.joint_angles import JOINT_LANDMARKS

# For each movement: where in the shot to show it (first available phase wins), a short caption
# and the words a takeaway about that movement uses.
MOVEMENTS = {
    "arm_extend_up": {
        "phases": ("follow_through", "release"),
        "label": "Reach up and through: let your shooting arm finish long and high.",
        "words": r"arm|follow|extend|reach|finish|high|wrist|release|through",
    },
    "knee_bend_deeper": {
        "phases": ("knee_dip", "preparation"),
        "label": "Sit a little lower: a bit more bend in your knees before you rise.",
        "words": r"knee|bend|legs?|sit|lower|dip|load|crouch",
    },
    "legs_drive_up": {
        "phases": ("knee_dip", "preparation"),
        "label": "Push up through your legs as the ball goes up.",
        "words": r"legs?|knee|drive|push|rise|lift|jump|power|spring",
    },
    "elbow_under_ball": {
        "phases": ("release", "preparation"),
        "label": "Keep your elbow under the ball and lift straight up.",
        "words": r"elbow|under|straight|line|align|lift",
    },
    "smooth_rhythm": {
        "phases": ("release",),
        "label": "One smooth motion from your set point to the release.",
        "words": r"smooth|rhythm|tempo|calm|time|rush|flow|pace|steady|hurr",
    },
}

SHOULDER, ELBOW, WRIST = 0, 1, 2
HIP, KNEE, ANKLE = 0, 1, 2
MIN_ARROW = 0.08  # of the zoomed picture's height; shorter arrows are not drawn
CROP_ASPECT = 0.8  # width / height of the zoomed picture (portrait, like a standing player)


def matches_takeaway(movement, takeaway):
    """True when the takeaway's own words are about this movement."""
    return bool(movement in MOVEMENTS and takeaway and re.search(MOVEMENTS[movement]["words"], takeaway, re.I))


def joint_points(landmarks, side, chain, width, height):
    """Pixel positions of a joint chain (shoulder-elbow-wrist or hip-knee-ankle), or None."""
    if not isinstance(landmarks, dict):
        return None
    points = []
    for index in JOINT_LANDMARKS.get(side, {}).get(chain, ()):
        point = landmarks.get(str(index))
        if (not isinstance(point, list) or len(point) != 2
                or not all(type(value) in (int, float) and 0 <= value < 1 for value in point)):
            return None
        points.append(np.array([point[0] * width, point[1] * height]))
    return points if len(points) == 3 else None


def unit(vector):
    length = float(np.linalg.norm(vector))
    return vector / length if length else None


def facing(release_marks, frame_marks, side):
    """+1 when the player faces right in the picture, -1 when left: where the hands are at release."""
    for marks in (release_marks, frame_marks):
        arm = joint_points(marks, side, "elbow", 1, 1)
        if arm and abs(arm[WRIST][0] - arm[SHOULDER][0]) > 0.005:
            return 1 if arm[WRIST][0] > arm[SHOULDER][0] else -1
    return 0


def arrow_path(movement, frame_marks, start_marks, side, width, height, toward=0):
    """Arrow points in pixels for one movement on this frame, or None when the joints are not visible.

    toward is the direction the player faces (+1 right, -1 left, 0 unknown).
    """
    up = np.array([0.0, -1.0])
    if movement in ("arm_extend_up", "elbow_under_ball"):
        arm = joint_points(frame_marks, side, "elbow", width, height)
        if not arm:
            return None
        shoulder, elbow, wrist = arm
        reach = np.linalg.norm(elbow - shoulder) + np.linalg.norm(wrist - elbow)
        if movement == "arm_extend_up":
            # A long, high finish: up and toward the basket from the shoulder, along where a straight
            # arm would point. The joints set the place and size; one frame's arm angle is too noisy
            # to set the direction.
            if not toward:
                return None
            angle = math.radians(65)
            direction = np.array([toward * math.cos(angle), -math.sin(angle)])
            return [shoulder + direction * reach * 0.35, shoulder + direction * reach * 1.2]
        # Straight up from the elbow, to the height of the hand (or a forearm's length).
        rise = max(elbow[1] - wrist[1], np.linalg.norm(wrist - elbow) * 1.2)
        return [elbow, elbow + up * rise]
    if movement in ("knee_bend_deeper", "legs_drive_up"):
        leg = joint_points(frame_marks, side, "knee", width, height)
        if not leg:
            return None
        hip, knee, ankle = leg
        thigh = np.linalg.norm(knee - hip)
        if movement == "knee_bend_deeper":
            return [hip, hip + np.array([0.0, thigh * 0.8])]
        direction = unit(hip - ankle)
        if direction is None or direction[1] > -0.2:
            direction = up
        return [hip, hip + direction * thigh]
    if movement == "smooth_rhythm":
        before = joint_points(start_marks, side, "elbow", width, height)
        after = joint_points(frame_marks, side, "elbow", width, height)
        if not before or not after:
            return None
        start, end = before[WRIST], after[WRIST]
        # A gentle curve from the set point to the release, bowed away from the body.
        middle = (start + end) / 2
        normal = unit(np.array([-(end - start)[1], (end - start)[0]]))
        if normal is None:
            return None
        if normal[0] * (after[SHOULDER][0] - middle[0]) > 0:
            normal = -normal
        bow = middle + normal * np.linalg.norm(end - start) * 0.35
        return [(1 - t) ** 2 * start + 2 * t * (1 - t) * bow + t ** 2 * end for t in np.linspace(0, 1, 9)]
    return None


def player_crop(landmarks, path, width, height):
    """A portrait box (in pixels) around the player's tracked joints and the arrow, inside the frame."""
    points = [np.array([value[0] * width, value[1] * height]) for value in (landmarks or {}).values()
              if isinstance(value, list) and len(value) == 2
              and all(type(item) in (int, float) and 0 <= item < 1 for item in value)]
    if len(points) < 3:
        return None
    body = max(point[1] for point in points) - min(point[1] for point in points)
    if body <= 0:
        return None
    every = points + list(path)
    # Room above the shoulders for the head and ball, a little at the sides and below the feet.
    left = min(p[0] for p in every) - body * 0.25
    right = max(p[0] for p in every) + body * 0.25
    top = min(p[1] for p in every) - body * 0.35
    bottom = max(p[1] for p in every) + body * 0.1
    box_w, box_h = right - left, bottom - top
    if box_w / box_h < CROP_ASPECT:
        box_w = box_h * CROP_ASPECT
    else:
        box_h = box_w / CROP_ASPECT
    box_w, box_h = min(box_w, width), min(box_h, height)
    centre_x, centre_y = (left + right) / 2, (top + bottom) / 2
    x = min(max(centre_x - box_w / 2, 0), width - box_w)
    y = min(max(centre_y - box_h / 2, 0), height - box_h)
    return x, y, box_w, box_h


def candidate_shots(ctx):
    """The selected shot first, then the most recent shots in scope, misses before makes."""
    scope = ctx.tools.session_shots if ctx.tools.session_id is not None else ctx.tools.shots
    recent = list(reversed(scope))
    ordered = [ctx.anchor] if ctx.anchor else []
    ordered += [shot for shot in recent if shot.outcome == "missed"] + [shot for shot in recent if shot.outcome != "missed"]
    unique = {}
    for shot in ordered:
        if shot is not None:
            unique.setdefault(shot.shot_id, shot)
    return list(unique.values())[:8]


def takeaway_visual(ctx, movement, *, root=ROOT):
    """The frame and arrow that illustrate the takeaway's movement, or None when none can be drawn."""
    cue = MOVEMENTS.get(movement)
    if not cue:
        return None
    for shot in candidate_shots(ctx):
        side = shot.conditions.get("shooting_arm")
        landmarks = stored_landmarks(root / "outputs" / shot.video_id)
        if side not in JOINT_LANDMARKS or not landmarks:
            continue
        for phase in cue["phases"]:
            frames = ctx.tools.video_frames(shot.shot_id, (phase,))
            if not frames:
                continue
            ref, jpg = frames[0]
            image = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR) if jpg else None
            if image is None:
                continue
            height, width = image.shape[:2]
            events = shot.analysis.get("shot_events") or {}
            start, release = events.get("start_frame"), events.get("release_frame")
            marks = landmarks.get(str(ref.frame))
            if not isinstance(marks, dict):
                continue
            path = arrow_path(movement, marks, landmarks.get(str(start)) if type(start) is int else None,
                              side, width, height,
                              facing(landmarks.get(str(release)) if type(release) is int else None, marks, side))
            if not path:
                continue
            # Keep the arrow inside the picture, then zoom in on the player.
            path = [np.array([min(max(x, width * 0.01), width * 0.99), min(max(y, height * 0.01), height * 0.99)])
                    for x, y in path]
            crop = player_crop(landmarks.get(str(ref.frame)), path, width, height)
            if not crop or math.dist(path[0], path[-1]) < MIN_ARROW * crop[3]:
                continue
            points = [[round(float(x) / width, 4), round(float(y) / height, 4)] for x, y in path]
            return {
                "movement": movement, "label": cue["label"], "shot_id": shot.shot_id,
                "shot_number": shot.shot_number, "session_id": shot.session_id, "outcome": shot.outcome,
                "reference_id": ref.id, "phase": phase, "frame": ref.frame, "image_size": [width, height],
                "crop": [round(float(crop[0]) / width, 4), round(float(crop[1]) / height, 4),
                         round(float(crop[2]) / width, 4), round(float(crop[3]) / height, 4)],
                "path": points,
            }
    return None
