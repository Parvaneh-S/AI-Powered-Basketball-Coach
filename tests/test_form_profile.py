"""
Tests for the personal form profile, using simulated players.
Run from the project root:  python -m pytest
"""

import numpy as np

from backend.app.ml.form_profile import (
    FEATURES,
    compute_form_profile,
)


# Typical values for a player whose form does not depend
# on the outcome.
BASE = {
    "min_knee_angle": (140.0, 6.0),
    "knee_angle_range": (35.0, 5.0),
    "release_elbow_angle": (128.0, 5.0),
    "max_elbow_angle": (170.0, 4.0),
    "elbow_angle_range": (90.0, 8.0),
    "elbow_extension_after_release": (45.0, 6.0),
    "shooting_motion_ms": (600.0, 60.0),
}


def simulated_shots(
    n_made,
    n_missed,
    made_shift=None,
    seed=1,
    knee_coverage=100.0,
):
    """
    Create shots whose features are drawn from BASE.
    made_shift moves the mean of chosen features on makes only.
    """

    made_shift = made_shift or {}
    rng = np.random.default_rng(seed)
    shots = []

    for outcome, count in (("made", n_made), ("missed", n_missed)):
        for _ in range(count):
            features = {
                "knee_coverage_pct": knee_coverage,
                "elbow_coverage_pct": 100.0,
            }

            for feature, (mean, sd) in BASE.items():
                if outcome == "made":
                    mean += made_shift.get(feature, 0.0)

                features[feature] = float(rng.normal(mean, sd))

            shots.append({"outcome": outcome, "features": features})

    return shots


def test_finds_a_real_pattern():
    # Makes bend the knees 13 degrees deeper (smaller angle).
    shots = simulated_shots(
        20, 20, made_shift={"min_knee_angle": -13.0}
    )

    profile = compute_form_profile(shots)
    knee = profile["features"]["min_knee_angle"]

    assert profile["status"] == "ok"
    assert knee["result"] == "likely_pattern"
    assert knee["direction"] == "lower_on_makes"
    assert knee["p_adjusted"] < 0.05
    assert "min_knee_angle" in profile["likely_patterns"]


def test_finds_no_pattern_when_form_does_not_differ():
    shots = simulated_shots(20, 20)

    profile = compute_form_profile(shots)

    assert profile["status"] == "ok"
    assert profile["likely_patterns"] == []

    for result in profile["features"].values():
        assert result["result"] == "no_clear_difference"
        assert result["p_adjusted"] >= 0.05


def test_too_few_shots_gives_insufficient_data():
    # Like the current demo: 3 makes and 1 miss.
    shots = simulated_shots(3, 1)

    profile = compute_form_profile(shots)

    assert profile["status"] == "insufficient_data"
    assert profile["counts"]["made"] == 3
    assert profile["counts"]["missed"] == 1
    assert profile["features"] == {}


def test_needs_both_makes_and_misses():
    shots = simulated_shots(15, 2)

    profile = compute_form_profile(shots)

    assert profile["status"] == "insufficient_data"


def test_unknown_outcomes_are_ignored():
    shots = simulated_shots(10, 10)
    shots += [
        {"outcome": "unknown", "features": shot["features"]}
        for shot in shots[:5]
    ]

    profile = compute_form_profile(shots)

    assert profile["counts"]["labelled_shots"] == 20
    assert profile["counts"]["unlabelled_shots"] == 5


def test_poorly_tracked_knees_only_affect_knee_features():
    shots = simulated_shots(10, 10, knee_coverage=40.0)

    profile = compute_form_profile(shots)

    for feature, coverage_key in FEATURES.items():
        result = profile["features"][feature]

        if coverage_key == "knee_coverage_pct":
            assert result["result"] == "insufficient_data"
            assert result["n_made"] == 0
        else:
            assert result["n_made"] == 10


def test_few_false_alarms_across_many_players():
    # 100 players whose form does not depend on the outcome.
    # With the correction, about 5% should see any pattern;
    # without it, about 30% did.
    players = 100

    false_alarms = sum(
        bool(
            compute_form_profile(
                simulated_shots(20, 20, seed=seed)
            )["likely_patterns"]
        )
        for seed in range(players)
    )

    assert false_alarms <= 0.10 * players


def test_strong_patterns_are_still_found():
    # 100 players whose makes bend the knees 13 degrees deeper,
    # each with only 10 makes and 10 misses.
    players = 100

    found = sum(
        "min_knee_angle" in compute_form_profile(
            simulated_shots(
                10, 10,
                made_shift={"min_knee_angle": -13.0},
                seed=seed,
            )
        )["likely_patterns"]
        for seed in range(players)
    )

    assert found >= 0.90 * players


def test_results_are_reproducible():
    shots = simulated_shots(
        20, 20, made_shift={"release_elbow_angle": 6.0}
    )

    assert compute_form_profile(shots) == compute_form_profile(shots)


def in_session(shots, session_id, **fields):
    return [{**shot, "session_id": session_id, **fields} for shot in shots]


def test_camera_change_between_sessions_is_not_a_pattern():
    # Session 1 was filmed from a spot that reads every knee angle 20 degrees
    # higher, and the player happened to shoot better that day. Within each
    # session, makes and misses look the same.
    good_day = simulated_shots(14, 6, seed=3)
    bad_day = simulated_shots(6, 14, seed=4)
    for shot in good_day:
        shot["features"]["min_knee_angle"] += 20.0

    profile = compute_form_profile(in_session(good_day, 1) + in_session(bad_day, 2))
    knee = profile["features"]["min_knee_angle"]

    assert knee["difference_made_minus_missed"] > 5
    assert knee["result"] == "no_clear_difference"
    assert "min_knee_angle" not in profile["likely_patterns"]


def test_pattern_within_sessions_survives_a_camera_change():
    first = simulated_shots(10, 10, made_shift={"min_knee_angle": -13.0}, seed=5)
    second = simulated_shots(10, 10, made_shift={"min_knee_angle": -13.0}, seed=6)
    for shot in second:
        shot["features"]["min_knee_angle"] += 25.0

    profile = compute_form_profile(in_session(first, 1) + in_session(second, 2))

    assert profile["features"]["min_knee_angle"]["direction"] == "lower_on_makes"
    assert profile["features"]["min_knee_angle"]["session_adjusted"]["session_groups"] == 2


def scattered_misses(n_made, n_missed, seed, spread=3.0):
    # Misses vary more than makes but have the same averages, so no single
    # measurement differs on average between makes and misses.
    shots = simulated_shots(n_made, 0, seed=seed)
    rng = np.random.default_rng(seed + 100)
    for _ in range(n_missed):
        features = {"knee_coverage_pct": 100.0, "elbow_coverage_pct": 100.0}
        for feature, (mean, sd) in BASE.items():
            features[feature] = float(rng.normal(mean, sd * spread))
        shots.append({"outcome": "missed", "features": features})
    return shots


def test_consistency_finds_misses_that_stray_in_both_directions():
    profile = compute_form_profile(scattered_misses(15, 15, seed=7))

    assert profile["consistency"]["result"] == "misses_further_from_makes"
    assert profile["consistency"]["mean_distance_missed"] > profile["consistency"]["mean_distance_made"]
    assert profile["consistency"]["largest_deviation_features"]


def test_consistency_has_few_false_alarms():
    false_alarms = sum(
        compute_form_profile(simulated_shots(15, 15, seed=seed))["consistency"]["result"]
        == "misses_further_from_makes"
        for seed in range(60)
    )

    assert false_alarms <= 0.10 * 60


def test_short_and_long_misses_are_compared_separately():
    # Short misses bend the knees less, long misses more: together they average
    # out to the makes, so only the split shows the difference.
    makes = simulated_shots(15, 0, seed=8)
    short = simulated_shots(0, 12, seed=9)
    long = simulated_shots(0, 12, seed=10)
    for shot in short:
        shot["features"]["min_knee_angle"] += 14.0
        shot["miss_direction"] = "short"
    for shot in long:
        shot["features"]["min_knee_angle"] -= 14.0
        shot["miss_direction"] = "long"

    profile = compute_form_profile(makes + short + long)

    assert profile["features"]["min_knee_angle"]["result"] == "no_clear_difference"
    assert profile["miss_direction"]["counts"] == {"short": 12, "long": 12, "direction_unknown": 0}
    assert {"field": "min_knee_angle", "miss_type": "short", "direction": "lower_on_makes"} in (
        profile["miss_direction"]["likely_patterns"])
    assert {"field": "min_knee_angle", "miss_type": "long", "direction": "higher_on_makes"} in (
        profile["miss_direction"]["likely_patterns"])


def test_automatic_and_player_labels_count_the_same():
    # The ball tracker's labels show the opposite of the player's own labels and
    # outnumber them; every labelled shot counts, so the larger group decides.
    confirmed = [dict(shot, outcome_source="manual") for shot in
                 simulated_shots(8, 8, made_shift={"min_knee_angle": -10.0}, seed=11)]
    automatic = [dict(shot, outcome_source="auto") for shot in
                 simulated_shots(25, 25, made_shift={"min_knee_angle": 15.0}, seed=12)]

    mixed = compute_form_profile(confirmed + automatic)
    knee = mixed["features"]["min_knee_angle"]

    assert knee["n_made"] == 33 and knee["n_missed"] == 33
    assert knee["result"] == "likely_pattern" and knee["direction"] == "higher_on_makes"
    assert "confirmed_only" not in knee and "reason" not in knee

    relabelled = [dict(shot, outcome_source="manual") for shot in confirmed + automatic]
    assert compute_form_profile(relabelled) == mixed


def few_makes(made_values, missed_values, feature="elbow_angle_range"):
    shots = simulated_shots(len(made_values), len(missed_values), seed=21)
    for shot, value in zip(shots, list(made_values) + list(missed_values)):
        shot["features"][feature] = value
    return shots


def test_early_lead_when_both_makes_stand_out_from_most_misses():
    # Like Jonny: 2 measured makes, 18 misses, and both makes above almost every miss.
    misses = [89, 89, 92, 93, 93, 93, 93, 94, 96, 97, 98, 98, 100, 100, 101, 102, 102, 105]
    profile = compute_form_profile(few_makes([103.0, 105.8], misses))

    lead = next(lead for lead in profile["early_leads"] if lead["field"] == "elbow_angle_range")
    assert lead["direction"] == "higher_on_makes" and lead["result"] == "early_lead"
    assert lead["n_made"] == 2 and lead["n_missed"] == 18 and lead["misses_as_far"] == 1
    assert profile["status"] == "insufficient_data"  # an early lead is not a pattern
    assert "likely_patterns" not in profile


def test_no_early_lead_when_makes_sit_among_the_misses():
    misses = [89, 89, 92, 93, 93, 93, 93, 94, 96, 97, 98, 98, 100, 100, 101, 102, 102, 105]
    profile = compute_form_profile(few_makes([93.5, 101.5], misses))

    assert all(lead["field"] != "elbow_angle_range" for lead in profile["early_leads"])


def test_no_early_leads_once_makes_can_be_tested():
    profile = compute_form_profile(simulated_shots(10, 10, made_shift={"elbow_angle_range": 30.0}))

    assert profile["early_leads"] == []
    assert "elbow_angle_range" in profile["likely_patterns"]
