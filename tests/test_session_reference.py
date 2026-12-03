"""
Questions about "my last session", "session 2" or "shot 2" use the
player's own numbering, and the local answer states the facts.
"""

import json
from dataclasses import replace

import httpx

from backend.app.agent.coaching_agent import coach
from backend.app.agent.evidence import number_clip_sessions
from backend.app.agent.memory import empty_memory
from backend.app.agent.session_reference import session_from_question
from evaluation.fixtures import synthetic_shot

PLAYER = "SessionReferencePlayer"


def shot(index, session_id, outcome, **changes):
    return synthetic_shot(index, player=PLAYER, outcome=outcome, session_id=session_id, **changes)


def two_sessions():
    """Session 1 (id 101): 2 made. Session 2 (id 102): 1 made, 2 missed; its shot 2 was not measurable."""

    not_measured = shot(5, 102, "missed")
    biomechanics = {**not_measured.analysis["biomechanics"], "measurement_quality": "not_measurable",
                    "release_elbow_angle": None, "min_knee_angle": None,
                    "measurement_note": "The video jumps at frame 32, during the shot."}
    not_measured = replace(not_measured, analysis={**not_measured.analysis, "biomechanics": biomechanics})
    shots = [shot(1, 101, "made"), shot(2, 101, "made"),
             shot(4, 102, "made"), not_measured, shot(6, 102, "missed")]
    return number_clip_sessions(shots)


def ask(question):
    return coach(PLAYER, question, shots=two_sessions(), persist=False, multimodal=False,
                 memory_state=("", empty_memory()))


def test_questions_name_the_players_own_sessions():
    numbers = {1: 101, 2: 102}

    assert session_from_question("How many did I make in my last session?", numbers) == 102
    assert session_from_question("How was my most recent session", numbers) == 102
    assert session_from_question("What were my angles in shot 2 of session 1", numbers) == 101
    assert session_from_question("Compare session 1 and session 2", numbers) is None
    assert session_from_question("Why do I miss?", numbers) is None
    assert session_from_question("How was session 7?", numbers) is None


def test_clip_sessions_are_numbered_in_saved_order():
    shots = two_sessions()

    assert [item.shot_number for item in shots] == [1, 2, 1, 2, 3]

    # Several attempts in one recording keep the numbers stored with them.
    recording = [replace(shot(index, 103, "made"), video_id="one_recording",
                         analysis={**shot(index, 103, "made").analysis, "shot_number": index})
                 for index in (7, 8)]
    assert [item.shot_number for item in number_clip_sessions(recording)] == [7, 8]


def test_last_session_question_answers_with_that_sessions_count():
    result = ask("How many shots did I make in my last session")

    assert result.message.startswith("I recorded 1 make out of 3 attempts")


def test_named_shot_that_was_not_measured_says_so():
    result = ask("What were my angles in shot 2 of session 2")

    assert result.message.startswith("Shot 2 (missed): its angles could not be measured.")
    assert "jumps at frame 32" in result.message


def test_named_measured_shot_states_its_stored_values():
    result = ask("What were my angles in shot 1 of session 2")

    assert result.message.startswith("Shot 1 (made): elbow angle at estimated release 120°")


def test_usage_limit_is_explained(monkeypatch):
    from backend.app.agent.gemini_provider import GeminiProvider

    monkeypatch.setenv("SHOTCOACH_PROVIDER", "gemini")

    def respond(request):
        return httpx.Response(429, json={"error": {"code": 429, "message": "Quota exceeded"}})

    with GeminiProvider("test-only", transport=httpx.MockTransport(respond), retry_delays=()) as client:
        result = coach(PLAYER, "How many shots did I make in my last session", shots=two_sessions(),
                       client=client, persist=False, multimodal=False, memory_state=("", empty_memory()))

    assert result.provenance["source"] == "fallback"
    assert result.guidance_note.startswith("The AI coach reached its usage limit")
    assert result.message.startswith("I recorded 1 make out of 3 attempts")


def gemini_answer(monkeypatch, question, message):
    """Ask with a Gemini stand-in that always replies with this message."""
    from backend.app.agent.gemini_provider import GeminiProvider

    monkeypatch.setenv("SHOTCOACH_PROVIDER", "gemini")

    def respond(request):
        part = {"text": json.dumps({"message": message})}
        return httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [part]}}]})

    with GeminiProvider("test-only", transport=httpx.MockTransport(respond), retry_delays=()) as client:
        return coach(PLAYER, question, shots=two_sessions(), client=client, persist=False,
                     multimodal=False, memory_state=("", empty_memory()))


def test_named_shot_and_session_numbers_are_names_not_measurements(monkeypatch):
    question = "What were my angles in shot 1 of session 2?"
    result = gemini_answer(monkeypatch, question,
                           "On shot 1 of session 2, your release elbow angle was 120°.")

    assert result.provenance["source"] == "gemini_authored"


def test_named_shot_angle_must_match_the_stored_value(monkeypatch):
    question = "What were my angles in shot 1 of session 2?"
    result = gemini_answer(monkeypatch, question,
                           "On shot 1 of session 2, your release elbow angle was 150°.")

    assert result.provenance["source"] == "fallback"


def test_shots_and_sessions_that_do_not_exist_are_rejected(monkeypatch):
    question = "What were my angles in shot 1 of session 2?"
    for message in ("On shot 30 of session 2, you kept a steady rise.",
                    "On shot 1 of session 9, you kept a steady rise."):
        assert gemini_answer(monkeypatch, question, message).provenance["source"] == "fallback"


def test_angles_and_timings_are_shown_rounded_with_a_unit():
    from backend.app.agent.coaching_narrative import format_fact

    knee = "measurements.min_knee_angle.value"
    assert format_fact(107.94, knee, ", and you rose.") == "108°"
    assert format_fact(107.94, knee, " degrees at the dip.") == "108"
    assert format_fact(161.39, "measurements.release_elbow_angle.value", "°.") == "161"
    assert format_fact(433.6, "measurements.shooting_motion_ms.value", ".") == "434 ms"
    # Counts and rates are shown as stored.
    assert format_fact(7, "made", " of 21") == "7"
    assert format_fact(33.3, "accuracy_pct", "%") == "33.3"


def test_shot_counts_of_a_measurement_have_no_unit():
    from backend.app.agent.coaching_narrative import format_fact

    assert format_fact(16, "features.knee_angle_range.n_made", " makes") == "16"
    assert format_fact(30, "features.shooting_motion_ms.n_missed", " misses") == "30"
    assert format_fact(71.2, "features.knee_angle_range.mean_made", " on makes") == "71°"


def test_elbow_accuracy_limit_may_be_stated(monkeypatch):
    question = "What were my angles in shot 1 of session 2?"
    message = ("On shot 1 of session 2, your release elbow angle was 120°. The elbow angle at release is only "
               "accurate to about 25 degrees with one camera.")
    assert gemini_answer(monkeypatch, question, message).provenance["source"] == "gemini_authored"

    # Any other unexplained 25 is still checked.
    assert gemini_answer(monkeypatch, question,
                         "On shot 1 of session 2, you rose for 25 degrees.").provenance["source"] == "fallback"


def test_make_rate_direction_between_sessions_is_checked():
    from backend.app.agent.coaching_narrative import wrong_direction

    rates = {1: 5 / 13, 2: 5 / 21, 3: 7 / 21}  # 38%, 24%, 33%
    # More makes (7 vs 5) but a lower rate (33% vs 38%): "increase" is wrong.
    assert wrong_direction("You went from 5 of 13 in Session 1 to 7 of 21 in Session 3, "
                           "a slight increase in your make rate.", rates)
    assert not wrong_direction("Your make rate went down from Session 1 to Session 3.", rates)
    assert not wrong_direction("Your make rate went up from Session 2 to Session 3.", rates)
    assert wrong_direction("Your accuracy dropped from Session 2 to Session 3.", rates)
    # Sentences about one session or without a rate word are not judged.
    assert not wrong_direction("Session 3 felt better than Session 1.", rates)
    assert not wrong_direction("Your make rate went up in Session 3.", rates)


def test_a_not_measured_shot_says_why_in_its_evidence():
    from backend.app.agent.evidence import shot_evidence

    shots = two_sessions()
    not_measured = next(shot for shot in shots if shot.shot_id == "fixture_shot_5")
    evidence = shot_evidence(not_measured)

    assert evidence["form_measurement"]["status"] == "not_measured"
    assert "jumps at frame 32" in evidence["form_measurement"]["reason"]
    assert "form_measurement" not in shot_evidence(shots[0])


def test_frames_are_not_described_when_no_images_were_sent(monkeypatch):
    from backend.app.agent.coaching_narrative import SEEN_IMAGE_CLAIM

    for claim in ("In your release frame and early follow-through frame, your arm extends.",
                  "The video shows your knees bending.",
                  "Here are your elbow angles from the video overlays on this shot.",
                  "Looking at your clip, the dip is smooth."):
        assert SEEN_IMAGE_CLAIM.search(claim), claim
    for fine in ("Video cannot measure release speed.", "Record a video from the side.",
                 "Your knee angle range averaged 71 degrees on makes.", "Keep the frame of your shot steady."):
        assert not SEEN_IMAGE_CLAIM.search(fine), fine

    question = "What were my angles in shot 1 of session 2?"
    message = "On shot 1 of session 2, your release elbow angle was 120°. In your release frame, your arm is high."
    assert gemini_answer(monkeypatch, question, message).provenance["source"] == "fallback"


def test_clear_pattern_claims_need_a_likely_pattern():
    from backend.app.agent.coaching_narrative import unsupported_clear_pattern

    assert unsupported_clear_pattern("A larger knee bend leaned higher on makes, showing a clear pattern.")
    assert unsupported_clear_pattern("Your elbow shows a strong difference between makes and misses.")
    for fine in ("Neither measurement shows a clear pattern yet.", "There is no clear difference.",
                 "Your release elbow doesn't show a clear pattern.", "This could still be chance."):
        assert unsupported_clear_pattern(fine) is None, fine


def test_progress_averages_and_rates_get_units():
    from backend.app.agent.coaching_narrative import format_fact

    # A progress record names its measurement once; its averages are just "mean".
    assert format_fact(62.02, "after.mean", " in Session 3", "knee_angle_range") == "62°"
    assert format_fact(33.3, "after.accuracy_pct", " make rate") == "33.3%"
    assert format_fact(33.3, "after.accuracy_pct", "% make rate") == "33.3"
    assert format_fact(7, "after.made", " of 21") == "7"


def test_other_shot_types_get_a_clear_local_answer():
    result = ask("How did my 3-pointers go?")

    assert result.message.startswith("I only have your free-throw recordings")
    assert result.practice is None


def test_made_counts_and_practice_numbers_are_read_correctly(monkeypatch):
    from backend.app.agent.coaching_narrative import PRACTICE_AFTER, PRACTICE_BEFORE, longitudinal_kind

    assert longitudinal_kind("you have made ", " shots in total") == "made"
    assert longitudinal_kind("you missed ", " shots overall") == "missed"
    assert longitudinal_kind("you made 17 of ", " shots") == "count"
    for before, after in (("take ", " free throws"), ("on your next ", " shots"), ("shoot another ", " reps")):
        assert PRACTICE_BEFORE.search(before) and PRACTICE_AFTER.match(after), before
    assert not PRACTICE_BEFORE.search("you made ")


def test_total_questions_get_all_time_counts():
    result = ask("How many shots have I made in total?")

    assert result.message.startswith("Across all your sessions you made 3 of 5 shots")


def test_profile_ranks_measurements_by_difference():
    from backend.app.agent.profile import personal_profile

    shots = [synthetic_shot(index, player=PLAYER, outcome="made" if index <= 6 else "missed",
                            knee=(100 if index <= 6 else 120) + index % 3, angle=120 + index % 2)
             for index in range(1, 13)]
    ranked = personal_profile(shots, shots[-1])["largest_differences"]

    assert ranked[0] == "min_knee_angle"


def test_angles_from_an_unreliable_release_or_pose_are_left_out():
    from backend.app.agent.evidence import measurement

    def with_values(**changes):
        base = synthetic_shot(1, player=PLAYER)
        events = {**base.analysis["shot_events"], **changes.pop("events", {})}
        return replace(base, analysis={**base.analysis, "shot_events": events,
                                       "biomechanics": {**base.analysis["biomechanics"], **changes}})

    normal = with_values(release_elbow_angle=150)
    assert measurement(normal, "release_elbow_angle")["value"] == 150

    # A release elbow below 90° is a wrong frame (the arm is not extending).
    folded = with_values(release_elbow_angle=36)
    assert measurement(folded, "release_elbow_angle")["status"] == "unreliable"
    assert measurement(folded, "elbow_extension_after_release")["status"] == "unreliable"
    assert measurement(folded, "shooting_motion_ms")["status"] == "unreliable"
    assert measurement(folded, "min_knee_angle")["status"] == "valid"  # the rest of the shot stays

    # A release found by the pose alone was wrong on every checked shot, even with a believable angle.
    unconfirmed = with_values(release_elbow_angle=110, events={"release_method": "pose_only_no_ball_evidence"})
    assert measurement(unconfirmed, "release_elbow_angle")["status"] == "unreliable"

    # A deepest knee of 48° is a pose error, not a free-throw dip.
    squat = with_values(min_knee_angle=48, knee_angle_range=129)
    assert measurement(squat, "min_knee_angle")["status"] == "unreliable"
    assert measurement(squat, "knee_angle_range")["status"] == "unreliable"
    assert measurement(squat, "release_elbow_angle")["status"] == "valid"


def test_answers_the_ai_did_not_write_are_labelled():
    from frontend.coaching import FALLBACK_LABEL, SAFETY_LABEL, answer_source_label

    assert answer_source_label({"source": "fallback", "reason": "provider_error"}) == FALLBACK_LABEL
    assert answer_source_label({"source": "fallback", "reason": "model_not_configured"}) == FALLBACK_LABEL
    assert answer_source_label({"source": "bypassed", "reason": "pain_safety_response"}) == SAFETY_LABEL
    # The AI's own answers, and "I couldn't open that recording" messages, get no label.
    assert answer_source_label({"source": "gemini_authored"}) is None
    assert answer_source_label({"source": "gemini_repaired"}) is None
    assert answer_source_label({"source": "bypassed", "reason": "selection_unavailable"}) is None
    assert answer_source_label(None) is None


def test_labels_are_shown_in_the_chat():
    from streamlit.testing.v1 import AppTest

    for question, label in (("How many shots have I made in total?", "⚠ The AI coach couldn't answer"),
                            ("My elbow hurts when I shoot.", "🛡 Safety answer")):
        result = coach(PLAYER, question, shots=two_sessions(), persist=False, multimodal=False,
                       memory_state=("", empty_memory()))
        app = AppTest.from_string(
            "from frontend.coaching import render_response\n"
            f"render_response({result.model_dump(mode='json')!r}, 'Fixture', 'unused', 'test')"
        ).run()
        assert not app.exception
        assert app.caption[0].value.startswith(label), question
