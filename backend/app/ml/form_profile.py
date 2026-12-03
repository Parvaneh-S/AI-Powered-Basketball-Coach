"""
Personal form profile: how one player's form differs between made and missed shots.

Three questions are asked of the player's own recorded shots:

1. Per measurement: is it different on makes than on misses?
2. Consistency: do misses sit further from the player's own make motion than makes do?
   A player can miss in several directions with the same average form, so this can
   find a difference that the per-measurement averages hide.
3. Miss direction: is a measurement different on makes than on short misses, or than on
   long misses? Short and long misses can pull an average in opposite directions.
   Only side-on clips can tell short from long, so this needs that label on each miss.

How the tests guard against false findings:

- Within-session comparison. 2D angles depend on where the camera stands, so each value
  is compared with the average of its own session, and outcome labels are shuffled only
  within a session. Sessions with few usable shots are grouped together.
- Permutation tests: they make no assumption about the shape of the data, which matters
  with the small groups a single player has.
- Holm correction across the tests that answer one question (the 7 measurements; the
  miss-direction tests separately), so the 5% false-alarm chance is shared across them.
  Holm is less strict than Bonferroni with the same guarantee. Consistency is one
  one-sided test decided in advance, so it keeps its own 5%.
- A pattern whose overall averages lean the opposite way from the within-session
  comparison is reported as session dependent, not as a pattern.
- Every shot with a known outcome counts the same, whether the player labelled it or
  the ball tracker detected it.
"""

import json
import sys
import warnings

import numpy as np


# Form features compared between makes and misses, and the
# landmark coverage each one depends on.
FEATURES = {
    "min_knee_angle": "knee_coverage_pct",
    "knee_angle_range": "knee_coverage_pct",
    "release_elbow_angle": "elbow_coverage_pct",
    "max_elbow_angle": "elbow_coverage_pct",
    "elbow_angle_range": "elbow_coverage_pct",
    "elbow_extension_after_release": "elbow_coverage_pct",
    "shooting_motion_ms": None,
}

# The consistency score leaves out the two measurements that depend on the exact
# release frame: the release elbow angle is only accurate to about 25 degrees.
CONSISTENCY_FEATURES = (
    "min_knee_angle",
    "knee_angle_range",
    "max_elbow_angle",
    "elbow_angle_range",
    "shooting_motion_ms",
)
MIN_CONSISTENCY_FEATURES = 2

# Same threshold the measurement step uses for quality.
MIN_COVERAGE_PCT = 80.0

# Minimum data before any personal conclusion is made.
MIN_LABELLED_SHOTS = 10
MIN_PER_OUTCOME = 3

# A session with fewer usable shots than this is grouped with the other small sessions.
MIN_SESSION_SHOTS = 4

PERMUTATIONS = 2000
RANDOM_SEED = 0

# Chance of at least one false finding per question for a player whose form
# does not really differ between makes and misses.
FAMILY_FALSE_ALARM_RATE = 0.05

MISS_TYPES = ("short", "long")

# Early leads: with only one or two usable makes no test is possible, but when every make sits
# beyond most misses on a measurement, that is worth testing on the next set. Enough misses are
# needed to say what "most misses" look like; the share is how far beyond the makes must sit.
MIN_MISSES_FOR_LEAD = 8
LEAD_SHARE = 0.8
MAX_LEADS = 2


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and np.isfinite(value)
    )


def _feature_value(shot, feature, coverage_key):
    """Return the feature value if it was reliably measured, otherwise None."""

    features = shot.get("features", {})
    value = features.get(feature)

    if not _is_number(value):
        return None

    if coverage_key is not None:
        coverage = features.get(coverage_key)

        if not _is_number(coverage) or coverage < MIN_COVERAGE_PCT:
            return None

    return float(value)


def _strata(sessions):
    """
    Group label for each shot: its own session when that session has enough
    usable shots, otherwise one shared group for all small sessions.
    """

    counts = {}
    for session in sessions:
        counts[session] = counts.get(session, 0) + 1

    return np.array([
        str(session) if counts[session] >= MIN_SESSION_SHOTS else "small_sessions"
        for session in sessions
    ])


def _informative(is_made, strata):
    """Shots in groups that contain both a make and a miss; other groups cannot be compared."""

    keep = np.zeros(len(is_made), dtype=bool)
    for stratum in np.unique(strata):
        members = strata == stratum
        if is_made[members].any() and (~is_made[members]).any():
            keep |= members
    return keep


def _centered(values, strata):
    """Each value minus the average of its own group."""

    centered = values.astype(float).copy()
    for stratum in np.unique(strata):
        members = strata == stratum
        centered[members] -= values[members].mean()
    return centered


def _shuffled_labels(is_made, strata, rng):
    """PERMUTATIONS rows of outcome labels, shuffled only within each group."""

    labels = np.empty((PERMUTATIONS, len(is_made)), dtype=bool)
    for stratum in np.unique(strata):
        members = np.flatnonzero(strata == stratum)
        labels[:, members] = rng.permuted(
            np.tile(is_made[members], (PERMUTATIONS, 1)), axis=1
        )
    return labels


def _effect_size(made, missed):
    """Cohen's d: the difference in units of typical spread."""

    pooled_sd = np.sqrt(
        (
            (len(made) - 1) * np.var(made, ddof=1)
            + (len(missed) - 1) * np.var(missed, ddof=1)
        )
        / (len(made) + len(missed) - 2)
    )

    if pooled_sd == 0:
        return None

    return float((np.mean(made) - np.mean(missed)) / pooled_sd)


def _holm(p_values):
    """Holm-adjusted p-values, in the input order."""

    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def _compare(values, is_made, sessions, rng):
    """
    Within-session permutation test of mean(made) - mean(missed).

    Returns None when either group has fewer than MIN_PER_OUTCOME usable values.
    """

    values = np.asarray(values, dtype=float)
    is_made = np.asarray(is_made, dtype=bool)

    if is_made.sum() < MIN_PER_OUTCOME or (~is_made).sum() < MIN_PER_OUTCOME:
        return None

    strata = _strata(sessions)
    keep = _informative(is_made, strata)
    values_kept, made_kept, strata_kept = values[keep], is_made[keep], strata[keep]

    n_made, n_missed = int(made_kept.sum()), int((~made_kept).sum())
    if n_made < MIN_PER_OUTCOME or n_missed < MIN_PER_OUTCOME:
        return None

    centered = _centered(values_kept, strata_kept)
    observed = centered[made_kept].mean() - centered[~made_kept].mean()

    labels = _shuffled_labels(made_kept, strata_kept, rng)
    null = labels @ centered / n_made - (~labels) @ centered / n_missed
    p_value = (1 + np.sum(np.abs(null) >= abs(observed) - 1e-12)) / (PERMUTATIONS + 1)

    effect = _effect_size(centered[made_kept], centered[~made_kept])
    raw_difference = values[is_made].mean() - values[~is_made].mean()

    return {
        "mean_made": round(float(values[is_made].mean()), 2),
        "mean_missed": round(float(values[~is_made].mean()), 2),
        "difference_made_minus_missed": round(float(raw_difference), 2),
        "session_adjusted": {
            "difference_made_minus_missed": round(float(observed), 2),
            "n_made": n_made,
            "n_missed": n_missed,
            "session_groups": int(len(np.unique(strata_kept))),
        },
        "effect_size": round(effect, 2) if effect is not None else None,
        "p_value": round(float(p_value), 4),
    }


def _feature_rows(shots, feature):
    """Usable values of one feature: (values, is_made, sessions, shots)."""

    rows = [
        (value, shot)
        for shot in shots
        if (value := _feature_value(shot, feature, FEATURES[feature])) is not None
    ]
    return (
        [value for value, _ in rows],
        [shot["outcome"] == "made" for _, shot in rows],
        [shot.get("session_id") for _, shot in rows],
        [shot for _, shot in rows],
    )


def _consistency_matrix(shots):
    """Shots with enough consistency features, and their values (NaN where missing)."""

    matrix, kept = [], []
    for shot in shots:
        row = [_feature_value(shot, feature, FEATURES[feature]) for feature in CONSISTENCY_FEATURES]
        if sum(value is not None for value in row) >= MIN_CONSISTENCY_FEATURES:
            matrix.append([np.nan if value is None else value for value in row])
            kept.append(shot)
    return np.array(matrix, dtype=float).reshape(len(kept), len(CONSISTENCY_FEATURES)), kept


def _distances(z, present, labels):
    """
    Distance of every shot from the make template, for each row of labels.

    The template is the average make; a make is compared with the average of the
    other makes, so every distance is out of sample. Distances are the root mean
    squared difference over the features the shot has, in units of typical spread.
    Returns (distances [rows, shots], squared differences [rows, shots, features]).
    """

    weights = labels.astype(float)
    filled = np.where(present, z, 0.0)
    totals = weights @ filled                     # rows x features
    counts = weights @ present.astype(float)      # rows x features

    own = weights[:, :, None]
    template_totals = totals[:, None, :] - own * filled[None]
    template_counts = counts[:, None, :] - own * present[None]
    usable = present[None] & (template_counts > 0)

    with np.errstate(invalid="ignore", divide="ignore"):
        template = template_totals / template_counts
        squared = np.where(usable, (filled[None] - template) ** 2, np.nan)
        features_used = usable.sum(axis=2)
        distance = np.sqrt(np.nansum(np.nan_to_num(squared, nan=0.0), axis=2) / features_used)

    distance[features_used < MIN_CONSISTENCY_FEATURES] = np.nan
    return distance, squared


def _consistency(shots, rng):
    """
    Do misses sit further from this player's own make motion than makes do?

    One-sided within-session permutation test of
    mean distance on misses - mean distance on makes.
    """

    matrix, kept = _consistency_matrix(shots)
    is_made = np.array([shot["outcome"] == "made" for shot in kept], dtype=bool)
    result = {"n_made": int(is_made.sum()), "n_missed": int((~is_made).sum())}

    if result["n_made"] < MIN_PER_OUTCOME or result["n_missed"] < MIN_PER_OUTCOME:
        return {**result, "result": "insufficient_data"}

    strata = _strata([shot.get("session_id") for shot in kept])
    keep = _informative(is_made, strata)
    matrix, is_made, strata = matrix[keep], is_made[keep], strata[keep]

    # Standardize each feature within its session group, so camera position and
    # session-to-session drift do not count as inconsistency.
    present = ~np.isnan(matrix)
    z = np.full(matrix.shape, np.nan)
    used = []
    for column, feature in enumerate(CONSISTENCY_FEATURES):
        has = present[:, column]
        if (has & is_made).sum() < MIN_PER_OUTCOME or (has & ~is_made).sum() < MIN_PER_OUTCOME:
            continue
        centered = _centered(matrix[has, column], strata[has])
        spread = centered.std(ddof=1)
        if spread > 0:
            z[has, column] = centered / spread
            used.append(column)

    present = ~np.isnan(z)
    enough = present.sum(axis=1) >= MIN_CONSISTENCY_FEATURES
    z, present, is_made, strata = z[enough], present[enough], is_made[enough], strata[enough]

    n_made, n_missed = int(is_made.sum()), int((~is_made).sum())
    if len(used) < MIN_CONSISTENCY_FEATURES or n_made < MIN_PER_OUTCOME or n_missed < MIN_PER_OUTCOME:
        return {**result, "result": "insufficient_data"}

    observed_distance, squared = _distances(z, present, is_made[None])
    observed_distance, squared = observed_distance[0], squared[0]
    made_distance = np.nanmean(observed_distance[is_made])
    missed_distance = np.nanmean(observed_distance[~is_made])
    observed = missed_distance - made_distance

    labels = _shuffled_labels(is_made, strata, rng)
    null_distance, _ = _distances(z, present, labels)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a shuffle can leave a group without distances
        null = (
            np.nanmean(np.where(~labels, null_distance, np.nan), axis=1)
            - np.nanmean(np.where(labels, null_distance, np.nan), axis=1)
        )
    p_value = (1 + np.sum(null >= observed - 1e-12)) / (PERMUTATIONS + 1)

    # Which measurements the misses stray on most, compared with the makes.
    contributions = {}
    for column in used:
        made_sq = squared[is_made, column]
        missed_sq = squared[~is_made, column]
        if np.isfinite(made_sq).any() and np.isfinite(missed_sq).any():
            contributions[CONSISTENCY_FEATURES[column]] = float(np.nanmean(missed_sq) - np.nanmean(made_sq))

    return {
        "n_made": n_made,
        "n_missed": n_missed,
        "features_used": [CONSISTENCY_FEATURES[column] for column in used],
        "mean_distance_made": round(float(made_distance), 2),
        "mean_distance_missed": round(float(missed_distance), 2),
        "distance_unit": "typical spread (standard deviations within the session)",
        "largest_deviation_features": [
            feature for feature, amount in sorted(contributions.items(), key=lambda item: -item[1])
            if amount > 0
        ][:2],
        "p_value": round(float(p_value), 4),
    }


def _miss_direction_profile(labelled, rng):
    """Makes compared separately with short misses and with long misses."""

    counts = {
        miss_type: sum(
            shot["outcome"] == "missed" and shot.get("miss_direction") == miss_type
            for shot in labelled
        )
        for miss_type in MISS_TYPES
    }
    counts["direction_unknown"] = sum(
        shot["outcome"] == "missed" and shot.get("miss_direction") not in MISS_TYPES
        for shot in labelled
    )
    profile = {
        "counts": counts,
        "note": "Short and long misses are told apart only in side-on clips.",
        "features": {},
        "likely_patterns": [],
    }

    tests = []
    for miss_type in MISS_TYPES:
        subset = [
            shot for shot in labelled
            if shot["outcome"] == "made" or shot.get("miss_direction") == miss_type
        ]
        for feature in FEATURES:
            values, is_made, sessions, _ = _feature_rows(subset, feature)
            comparison = _compare(values, is_made, sessions, rng)
            entry = {
                "n_made": int(sum(is_made)),
                f"n_{miss_type}": int(len(is_made) - sum(is_made)),
            }
            if comparison is None:
                entry["result"] = "insufficient_data"
            else:
                comparison[f"mean_{miss_type}"] = comparison.pop("mean_missed")
                comparison[f"difference_made_minus_{miss_type}"] = comparison.pop("difference_made_minus_missed")
                entry.update(comparison)
                tests.append((feature, miss_type, entry))
            profile["features"].setdefault(feature, {})[miss_type] = entry

    if not tests:
        profile["status"] = "insufficient_data"
        return profile

    adjusted = _holm(np.array([entry["p_value"] for _, _, entry in tests]))
    for (feature, miss_type, entry), p_adjusted in zip(tests, adjusted):
        entry["p_adjusted"] = round(float(p_adjusted), 4)
        adjusted_difference = entry["session_adjusted"]["difference_made_minus_missed"]
        raw_difference = entry[f"difference_made_minus_{miss_type}"]
        if p_adjusted < FAMILY_FALSE_ALARM_RATE and adjusted_difference * raw_difference > 0:
            entry["result"] = "likely_pattern"
            entry["direction"] = "higher_on_makes" if adjusted_difference > 0 else "lower_on_makes"
            profile["likely_patterns"].append(
                {"field": feature, "miss_type": miss_type, "direction": entry["direction"]}
            )
        else:
            entry["result"] = (
                "session_dependent" if p_adjusted < FAMILY_FALSE_ALARM_RATE else "no_clear_difference"
            )
            entry["direction"] = None

    profile["status"] = "ok"
    return profile


def _early_leads(labelled):
    """
    Measurements on which every one of a player's few makes (1 or 2) sits beyond most misses.

    Not a test: with so few makes this can easily be chance, so a lead is something to try on
    the next set, never a pattern. Uses only measurements that do not depend on the exact
    release frame. Strongest first, at most MAX_LEADS.
    """

    leads = []
    for feature in CONSISTENCY_FEATURES:
        values, is_made, _, _ = _feature_rows(labelled, feature)
        made = [value for value, made_shot in zip(values, is_made) if made_shot]
        missed = [value for value, made_shot in zip(values, is_made) if not made_shot]
        if not 1 <= len(made) < MIN_PER_OUTCOME or len(missed) < MIN_MISSES_FOR_LEAD:
            continue
        # Share of misses below the lowest make, and above the highest make.
        below = sum(value < min(made) for value in missed) / len(missed)
        above = sum(value > max(made) for value in missed) / len(missed)
        for share, direction, beyond in ((below, "higher_on_makes", above), (above, "lower_on_makes", below)):
            if share >= LEAD_SHARE:
                leads.append({
                    "field": feature,
                    "direction": direction,
                    "result": "early_lead",
                    "make_values": [round(value, 2) for value in made],
                    "median_missed": round(float(np.median(missed)), 2),
                    "n_made": len(made),
                    "n_missed": len(missed),
                    # Misses at least as far out as the makes: the fewer, the more the makes stand out.
                    "misses_as_far": len(missed) - round(share * len(missed)),
                    "share_of_misses_inside": round(share, 2),
                })
    leads.sort(key=lambda lead: -lead["share_of_misses_inside"])
    return leads[:MAX_LEADS]


def compute_form_profile(shots, seed=RANDOM_SEED):
    """
    Build a form profile from a list of shots.

    Each shot is a dict:
        {"outcome": "made" | "missed" | ...,
         "session_id": ...,                             (optional)
         "miss_direction": "short" | "long" | None,     (optional, misses only)
         "features": {feature_name: value, ...,
                      "knee_coverage_pct": ...,
                      "elbow_coverage_pct": ...}}

    Shots without a made/missed outcome are ignored.
    """

    labelled = [
        shot for shot in shots
        if shot.get("outcome") in ("made", "missed")
    ]

    made_count = sum(
        1 for shot in labelled if shot["outcome"] == "made"
    )
    missed_count = len(labelled) - made_count

    profile = {
        "method": "make_vs_miss_session_permutation_holm_v2",
        "alpha": FAMILY_FALSE_ALARM_RATE,
        "counts": {
            "total_shots": len(shots),
            "labelled_shots": len(labelled),
            "made": made_count,
            "missed": missed_count,
            "unlabelled_shots": len(shots) - len(labelled),
        },
        "requirements": {
            "min_labelled_shots": MIN_LABELLED_SHOTS,
            "min_made": MIN_PER_OUTCOME,
            "min_missed": MIN_PER_OUTCOME,
            "min_coverage_pct": MIN_COVERAGE_PCT,
        },
        "features": {},
        "caveats": [
            "Patterns describe this player's recorded shots, "
            "not universal ideal values.",
            "Angles are measured from 2D video and depend on "
            "camera position; each value is compared within its own session.",
            "Tests are corrected for asking several questions at once, but about "
            "1 in 20 players without a real pattern may still see one; patterns "
            "that hold across sessions are more trustworthy.",
        ],
    }

    if (
        len(labelled) < MIN_LABELLED_SHOTS
        or made_count < MIN_PER_OUTCOME
        or missed_count < MIN_PER_OUTCOME
    ):
        profile["status"] = "insufficient_data"
        profile["message"] = (
            f"A personal form profile needs at least "
            f"{MIN_LABELLED_SHOTS} shots with a known outcome, "
            f"including at least {MIN_PER_OUTCOME} makes and "
            f"{MIN_PER_OUTCOME} misses. Currently: "
            f"{made_count} made, {missed_count} missed."
        )
        profile["early_leads"] = _early_leads(labelled)
        return profile

    rng = np.random.default_rng(seed)

    # The 7 measurements share one false-alarm budget (Holm). Consistency is a
    # single, one-sided question decided in advance, so it has its own budget.
    tests = []
    for feature in FEATURES:
        values, is_made, sessions, _ = _feature_rows(labelled, feature)
        result = {"n_made": int(sum(is_made)), "n_missed": int(len(is_made) - sum(is_made))}
        comparison = _compare(values, is_made, sessions, rng)
        if comparison is None:
            result["result"] = "insufficient_data"
        else:
            result.update(comparison)
            tests.append(("feature", feature, result))
        profile["features"][feature] = result

    consistency = _consistency(labelled, rng)

    adjusted = list(_holm(np.array([result["p_value"] for _, _, result in tests]))) if tests else []
    if "p_value" in consistency:
        tests.append(("consistency", None, consistency))
        adjusted.append(consistency["p_value"])

    for (kind, feature, result), p_adjusted in zip(tests, adjusted):
        result["p_adjusted"] = round(float(p_adjusted), 4)
        significant = p_adjusted < FAMILY_FALSE_ALARM_RATE

        if kind == "consistency":
            result["result"] = "misses_further_from_makes" if significant else "no_clear_difference"
            continue

        adjusted_difference = result["session_adjusted"]["difference_made_minus_missed"]
        raw_difference = result["difference_made_minus_missed"]

        if significant and adjusted_difference * raw_difference <= 0:
            # The overall averages and the within-session comparison disagree,
            # so the difference comes from mixing sessions, not from the outcome.
            result["result"] = "no_clear_difference"
            result["reason"] = "session_dependent"
            result["direction"] = None
            continue

        if not significant:
            result["result"] = "no_clear_difference"
            result["direction"] = None
            continue

        result["result"] = "likely_pattern"
        result["direction"] = "higher_on_makes" if adjusted_difference > 0 else "lower_on_makes"

    profile["consistency"] = consistency
    profile["status"] = "ok"
    profile["likely_patterns"] = [
        feature
        for feature, result in profile["features"].items()
        if result.get("result") == "likely_pattern"
    ]

    if any("miss_direction" in shot for shot in labelled):
        profile["miss_direction"] = _miss_direction_profile(labelled, rng)

    profile["early_leads"] = _early_leads(labelled)
    return profile


def build_form_profile(player_name):
    """
    Build the personal form profile for a stored player, with the
    same reliability checks and shot matching the coach uses.
    """

    from backend.app.agent.evidence import load_shots
    from backend.app.agent.profile import personal_profile

    shots = [shot for shot in load_shots(player_name) if shot.player == player_name]
    profile = personal_profile(shots)
    profile["player"] = player_name

    return profile


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python -m backend.app.ml.form_profile "
            "<player_name>"
        )

    print(json.dumps(build_form_profile(sys.argv[1]), indent=2))
