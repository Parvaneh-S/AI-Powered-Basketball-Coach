"""Adapt the team's existing form-profile model to the coach's evidence policy."""

from backend.app.agent.evidence import FORM_FIELDS, comparable, flight_geometry, measurement, saved_flight

# Where a side-on clip saw the missed ball come down, relative to the rim centre.
MISS_DIRECTIONS = {"before_rim_centre": "short", "beyond_rim_centre": "long"}


def miss_direction(shot):
    """'short' or 'long' for a miss seen from the side, otherwise None (direction unknown)."""

    if shot.outcome != "missed":
        return None
    outcome, points = saved_flight(shot)
    if not outcome:
        return None
    geometry = flight_geometry(shot, outcome, points or []) or {}
    if geometry.get("camera_view_estimate") != "side_on_likely":
        return None
    return MISS_DIRECTIONS.get(geometry.get("crossing_side_along_travel"))


def personal_profile(shots, anchor=None):
    try:
        from backend.app.ml.form_profile import FEATURES, _feature_value, compute_form_profile
    except ImportError:
        return {"status": "unavailable", "reason": "Personal form profile is unavailable."}

    # A selected shot defines a cohort when condition metadata exists.
    # Segment-derived measurements that failed the coach's quality policy are excluded.
    anchor = anchor or (shots[-1] if shots else None)
    cohort = [shot for shot in shots if anchor is not None and comparable(anchor, shot)]
    rows = []
    for shot in cohort:
        features = dict(shot.analysis.get("biomechanics", {}))
        for field in FORM_FIELDS:
            features[field] = measurement(shot, field)["value"]
        rows.append({"shot_id": shot.shot_id, "outcome": shot.outcome, "session_id": shot.session_id,
                     "miss_direction": miss_direction(shot),
                     "features": features, "outcome_source": shot.outcome_source})
    result = compute_form_profile(rows)
    for field, feature in result["features"].items():
        for outcome in ("made", "missed"):
            feature[f"{outcome}_shot_ids"] = [
                row["shot_id"] for row in rows if row["outcome"] == outcome
                and _feature_value(row, field, FEATURES[field]) is not None
            ]
    # Measurements ordered from the largest to the smallest make-versus-miss difference (effect size),
    # so the coach leads with the measurement that leans most.
    result["largest_differences"] = [
        field for field, _ in sorted(
            ((field, feature.get("effect_size")) for field, feature in result["features"].items()
             if isinstance(feature.get("effect_size"), (int, float))),
            key=lambda item: -abs(item[1]),
        )
    ]
    result["provenance"] = f"Existing form_profile.{result['method']}"
    result["conditions"] = anchor.conditions if anchor else {}
    result["sample_shots"] = len(rows)
    result["caveats"] += [
        "Only recorded shot type and shooting arm are matched; distance, fatigue and camera equivalence may be unknown.",
        "Associations cannot establish causation.",
    ]
    return result
