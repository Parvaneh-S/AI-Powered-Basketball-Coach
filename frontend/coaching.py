"""Render coaching responses and player-entered practice context."""

import base64
import math
from html import escape
from urllib.parse import urlencode

import requests
import streamlit as st

from frontend.service import session_label

PHASE_LABELS = {"preparation": "Preparation", "release": "Estimated release",
                "follow_through": "Early follow-through", "landing": "Landing",
                "knee_dip": "Deepest knee bend", "knee_max": "Straightest knee position",
                "knee_extension": "Knee extension after loading",
                "elbow_min": "Most bent elbow position", "elbow_max": "Peak elbow extension",
                "post_release_extension": "Peak early follow-through extension"}


def memory_request(api_url, player, method="GET", payload=None):
    response = requests.request(method, f"{api_url}/api/coach/memory", params={"player_name": player},
                                json=payload, timeout=10)
    response.raise_for_status()
    return response.json() if response.content else None


def render_frames(api_url, player, refs, key):
    if not refs:
        return
    groups = [refs]
    if len({ref["shot_id"] for ref in refs}) > 1:
        by_phase = {}
        for ref in refs:
            focus = (ref.get("annotation") or {}).get("focus")
            by_phase.setdefault((ref["phase"], focus), []).append(ref)
        groups = list(by_phase.values())
    multiple_videos = len({ref["video_id"] for ref in refs}) > 1
    with st.container(key=f"coach_visual_{key}"):
        for group in groups:
            for start in range(0, len(group), 2):
                row = group[start:start + 2]
                columns = st.columns(2) if len(row) == 2 else [st.container()]
                for column, ref in zip(columns, row):
                    with column:
                        render_frame(api_url, player, ref, key, multiple_videos)


@st.cache_data(ttl=600, max_entries=200, show_spinner=False)
def cached_frame(api_url, player, shot_id, reference_id):
    # Failures raise, so only successfully extracted frames are cached; every rerun redraws the chat.
    frame = requests.get(f"{api_url}/api/coach/frame", timeout=30, params={
        "player_name": player, "shot_id": shot_id, "reference_id": reference_id})
    frame.raise_for_status()
    return frame.content


def frame_image(api_url, player, shot_id, reference_id):
    """JPEG bytes of a saved annotated frame, or None when it can't be loaded."""
    try:
        return cached_frame(api_url, player, shot_id, reference_id)
    except requests.RequestException:
        return None


CUE_WIDTH = 240  # px; fixed so the arrow's path can be given in pixels
CUE_SECONDS = 2.2  # one loop of the arrow animation
CUE_DOT_SPACING = 9  # px between trail dots


def along(points, count):
    """count points spaced evenly along the polyline."""
    lengths = [math.dist(a, b) for a, b in zip(points, points[1:])]
    total = sum(lengths) or 1
    spaced = []
    for step in range(count):
        target, index = total * step / (count - 1), 0
        while index < len(lengths) - 1 and target > lengths[index]:
            target -= lengths[index]
            index += 1
        share = target / lengths[index] if lengths[index] else 0
        (x1, y1), (x2, y2) = points[index], points[index + 1]
        spaced.append((x1 + (x2 - x1) * share, y1 + (y2 - y1) * share))
    return spaced


def cue_html(visual, image):
    """The player's frame, zoomed to the player, with the takeaway's movement as an animated arrow.

    Plain HTML and CSS only (st.html removes SVG): a trail of dots lights up behind an arrowhead
    that travels along the movement's path. The keyframes live in shotcoach.css.
    """
    width, height = visual["image_size"]
    crop_x, crop_y, crop_w, crop_h = visual.get("crop") or (0, 0, 1, 1)
    scale = CUE_WIDTH / (crop_w * width)
    box_height = crop_h * height * scale
    points = [((x - crop_x) * width * scale, (y - crop_y) * height * scale) for x, y in visual["path"]]
    route = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in points)
    dot, head = 7, 22
    travel = CUE_SECONDS * 0.6  # the head reaches the end at 60% of the loop
    length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    count = min(max(round(length / CUE_DOT_SPACING) + 1, 3), 24)
    trail = "".join(
        f'<span class="sc-cue-dot" style="left:{x - dot / 2:.1f}px;top:{y - dot / 2:.1f}px;'
        f'width:{dot}px;height:{dot}px;animation-delay:{travel * step / (count - 1):.2f}s"></span>'
        for step, (x, y) in enumerate(along(points, count)))
    source = "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
    label = escape(visual.get("label", ""), quote=True)
    return (
        f'<div class="sc-cue" role="img" aria-label="{label}" '
        f'style="width:{CUE_WIDTH}px;height:{box_height:.0f}px">'
        f'<img src="{source}" alt="" style="width:{width * scale:.1f}px;'
        f'left:{-crop_x * width * scale:.1f}px;top:{-crop_y * height * scale:.1f}px">'
        f"{trail}"
        f'<span class="sc-cue-head" style="width:{head}px;height:{head}px;'
        f"offset-path:path('{route}')\"></span>"
        "</div>"
    )


def render_cue(api_url, player, visual):
    """Show the takeaway's movement on one of the player's own frames, when the frame loads."""
    image = frame_image(api_url, player, visual["shot_id"], visual["reference_id"])
    if image is None or len(visual.get("path") or []) < 2:
        return
    st.html(cue_html(visual, image))
    outcome = visual.get("outcome")
    where = [f"Shot {visual.get('shot_number', 1)}" + (f" ({outcome})" if outcome in ("made", "missed") else "")]
    if visual.get("session_id") is not None:
        where.append(session_label(visual["session_id"]))
    where.append(PHASE_LABELS.get(visual.get("phase"), visual.get("phase", "")))
    st.caption(visual["label"] + "  \n" + " · ".join(where))


def render_frame(api_url, player, ref, key, multiple_videos):
    params = {"player_name": player, "shot_id": ref["shot_id"]}
    image = frame_image(api_url, player, ref["shot_id"], ref["id"])
    if image is None:
        st.caption("This frame is unavailable.")
        return
    st.image(image, width="stretch")
    phase = PHASE_LABELS.get(ref["phase"], ref["phase"])
    label = f"Attempt {ref.get('shot_number', 1)}"
    if ref.get("outcome_source") == "manual" and ref.get("outcome") in ("made", "missed"):
        label += f" · {ref['outcome']} (player label)"
    st.caption(f"{label} · {phase} · {ref['timestamp_s']:.3f} s")
    if multiple_videos:
        session = ref.get("session_id")
        st.caption(f"{session_label(session)} · {ref['video_id']}" if session is not None else ref["video_id"])
    if annotation := ref.get("annotation"):
        marks = annotation["marks"]
        if annotation["angle_deg"] is not None:
            source = "from landmarks" if annotation.get("angle_source") == "saved_landmarks" else "saved angle"
            st.caption(f"{annotation['side'].title()} {annotation['focus']} · {annotation['angle_deg']:g}° (2D, {source})")
        if not marks:
            st.caption("Landmarks unavailable for this overlay.")
        elif "image_plane_displacement" in marks:
            origin = PHASE_LABELS.get(annotation["from_phase"], annotation["from_phase"]).lower()
            st.caption(f"Arrow shows 2D joint displacement from {origin}.")
    if st.toggle("Play from this moment", key=f"{key}_{ref['id']}"):
        url = f"{api_url}/api/coach/video?{urlencode(params)}#t={ref['timestamp_s']:.3f}"
        end = ref.get("playback_end_s")
        if end is not None and end > ref["timestamp_s"]:
            url += f",{end:.3f}"
        st.html(f'<video controls playsinline preload="metadata" src="{escape(url, quote=True)}" '
                f'aria-label="{escape(phase, quote=True)}" style="display:block;width:100%"></video>')
        st.caption(f"Frame {ref['frame']} · {ref['uncertainty']}")


def render_progress(progress):
    if not progress or progress["status"] != "available":
        return
    st.markdown("**Measured progress**")
    left, right = st.columns(2)
    sessions = progress.get("kind") == "sessions"
    field = progress.get("field")
    unit = " ms" if field == "shooting_motion_ms" else "°"
    unit_name = "ms" if field == "shooting_motion_ms" else "degrees"
    for column, title, side in ((left, "Earlier session" if sessions else "Before the focus", "before"),
                                 (right, "Later session" if sessions else "New shots", "after")):
        sample = progress[side]
        with column:
            session_id = progress.get(f"{side}_session_id") or sample.get("session_id")
            heading = sample.get("session_name") or session_label(session_id, default=None)
            st.markdown(f"**{heading or title}**")
            if heading:
                st.caption(title)
            # All made/missed labels first, the same count the coach's answer uses; the player's own labels
            # (which the accuracy judgement relies on) underneath, so the two never look contradictory.
            known = sample["made"] + sample["missed"]
            if known:
                st.write(f"{sample['made']} made of {known} labelled shots ({sample['made'] / known:.1%})")
            else:
                st.caption("No made/missed labels yet")
            if "manual_made" in sample:
                own = (f"Your own labels: {sample['manual_made']} made of {sample['manual_labels']} "
                       f"({sample['manual_made'] / sample['manual_labels']:.0%})"
                       if sample["manual_labels"] else "No labels of your own yet")
                st.caption(f"{own} · {known - sample['manual_labels']} by the detector · {sample['unknown']} unknown")
            else:
                st.caption(f"{sample['manual_labels']} player labels · {sample['unknown']} unknown outcomes")
            if field and sample.get("mean") is not None:
                st.write(f"{amount(sample['mean'], unit_name)}{unit} average")
                if sample.get("spread") is not None:
                    st.caption(f"{amount(sample['spread'], unit_name)}{unit} spread · "
                               f"{sample['measurement_count']} measured attempts")
                else:
                    st.caption(f"{sample['measurement_count']} measured attempts")
    assessment = progress.get("assessment") or {}
    if assessment.get("phase"):
        st.caption(f"{field.replace('_', ' ').capitalize()} · {assessment['phase']}" if field else assessment["phase"])
    for measure, label in (("accuracy", "Accuracy on your own labels"), ("consistency", "Movement repeatability")):
        direction = {"higher": "Higher", "lower": "Lower", "similar": "Similar", "mixed": "Mixed",
                     "insufficient": "Insufficient evidence", "camera_changed": "Camera changed"}.get(assessment.get(measure))
        if direction:
            st.caption(f"{label} · {direction}")
    if progress.get("intermediate"):
        samples = progress["intermediate"]
        labels = [session_label(sample["session_id"], default=None) for sample in samples]
        # The player's own session numbers; never the database id.
        reviewed = ", ".join(labels) if all(labels) else f"{len(samples)} session{'s' * (len(samples) > 1)}"
        st.caption(f"Intervening session reviewed · {reviewed}")
    if progress.get("completed") or progress.get("player_reported_effect"):
        st.markdown("**Player-reported**")
        if progress.get("completed"):
            st.caption("Practice completion was reported by the player.")
        if effect := progress.get("player_reported_effect"):
            st.caption(f"Player said the practice {'helped' if effect == 'helped' else 'didn’t help'}.")


def amount(value, unit):
    """Angles in whole degrees and timings in whole milliseconds; 2D pose has no finer precision."""
    return f"{value:.0f}" if unit in ("degrees", "ms") else f"{value:g}"


FALLBACK_LABEL = "⚠ The AI coach couldn't answer this time, so this is a basic answer from your saved data."
SAFETY_LABEL = ("🛡 Safety answer: for pain or discomfort, ShotCoach always gives this fixed advice "
                "instead of AI coaching.")


def answer_source_label(provenance):
    """A label for answers the AI did not write: a fallback, or the fixed safety answer for pain."""
    provenance = provenance or {}
    if provenance.get("source") == "fallback":
        return FALLBACK_LABEL
    if provenance.get("reason") == "pain_safety_response":
        return SAFETY_LABEL
    return None


def render_response(result, player, api_url, key, practice_link=None):
    """Render one coaching reply. With `practice_link`, a recommended practice is shown as a compact
    card with a link to the separate practice panel."""
    # Say plainly when the AI did not write this answer, so it is never mistaken for the AI coach's own.
    if label := answer_source_label(result.get("provenance")):
        st.caption(label)
    st.write(result["message"])
    observations = result.get("strengths", []) + result.get("observations", [])
    refs = {ref["id"]: ref for ref in result.get("video_references", [])}
    comparison = len({ref["shot_id"] for ref in refs.values()}) > 1
    shown = set()
    for index, observation in enumerate(observations):
        st.write(observation["text"])
        if visual_focus := observation.get("visual_focus"):
            st.write(visual_focus)
        attached = [] if comparison else [refs[ref_id] for ref_id in observation["video_reference_ids"]
                                          if ref_id in refs and ref_id not in shown]
        render_frames(api_url, player, attached, f"{key}_observation_{index}")
        shown.update(ref["id"] for ref in attached)
    render_frames(api_url, player, [ref for ref in refs.values() if ref["id"] not in shown], f"{key}_frames")
    if previous := result.get("previous_focus"):
        st.caption(f"Previous focus · {previous['title']}")
        if not result.get("authored_evidence"):
            st.write(previous["cue"])
        if instructions := previous.get("practice_instructions"):
            with st.expander("Previous exercise"):
                st.write(instructions)
                if dose := previous.get("prescribed_dose"):
                    st.caption(f"{dose['sets']} sets · {dose['repetitions']} repetitions per set")
    render_progress(result.get("progress"))
    if guidance := result.get("guidance_note"):
        st.caption(guidance)
    if explanation := result.get("explanation"):
        st.write(explanation)
    if cue := result.get("cue"):
        st.markdown(f"**{cue}**")
    if (practice := result.get("practice")) and practice_link:
        with st.container(key=f"{key}_practice_card"):
            st.caption(":material/assignment: Recommended practice")
            st.markdown(f"**{practice['title']}**")
            if dose := practice.get("dose"):
                st.caption(f"{dose['sets']} {'set' if dose['sets'] == 1 else 'sets'} × {dose['repetitions']} reps")
            spoken = " ".join(str(result.get(field) or "") for field in ("message", "cue", "explanation")).casefold()
            for detail in (practice.get("focus"), practice.get("evaluation") or practice.get("success_criteria")):
                if detail and detail.casefold() not in spoken:
                    st.write(detail)
                    spoken += " " + detail.casefold()
            practice_link()
    elif practice:
        with st.container(border=True):
            st.markdown(f"**{practice['title']}**")
            if practice.get("reason") and practice["reason"] != result.get("explanation"):
                st.write(practice["reason"])
            if practice.get("setup"):
                st.write(practice["setup"])
            if dose := practice.get("dose"):
                st.caption(f"Prescribed practice target: {dose['sets']} set(s) of {dose['repetitions']} repetitions; allow {dose['duration_seconds']} seconds including resets.")
            if practice.get("focus") and practice["focus"] != result.get("cue"):
                st.write(practice["focus"])
            st.write(practice["instructions"])
            st.write(practice["evaluation"])
            for field, label in (("success_criteria", "Success check"), ("easier_variation", "Easier option"),
                                 ("progression", "Progress when"), ("reconsider", "Reconsider when")):
                if practice.get(field) and practice[field] != practice["evaluation"]:
                    st.write(f"{label}: {practice[field]}")
            for assumption in practice.get("assumptions", []):
                st.caption(assumption)
            if practice.get("source_info"):
                st.caption("ShotCoach practice adaptation; the exercise prescription is not professionally validated.")
    if uncertainty := result.get("uncertainty"):
        st.caption(uncertainty)
    if clarification := result.get("clarification"):
        st.write(clarification)
    if next_step := result.get("next_step"):
        st.write(next_step)
    details = [item["technical"] for item in observations if item.get("technical")]
    shown_evidence = {evidence_id for item in observations for evidence_id in item.get("evidence_ids", [])}
    for evidence_id, item in (result.get("authored_evidence") or {}).get("observations", {}).items():
        if evidence_id not in shown_evidence and item.get("technical"):
            details.append(item["technical"])
    if details:
        with st.expander("Measurements", expanded=result.get("show_details", False)):
            for detail in details:
                unit = detail.get("unit")
                if "value" in detail:
                    st.write(f"{detail['name']} · {amount(detail['value'], unit)} {unit}")
                    st.caption(detail["provenance"])
                elif "first" in detail:
                    st.write(f"{amount(detail['first'], unit)} → {amount(detail['second'], unit)} {unit}")
                elif "mean_made" in detail:
                    st.write(f"Average on makes {amount(detail['mean_made'], unit)} {unit} · "
                             f"average on misses {amount(detail['mean_missed'], unit)} {unit}")
                elif detail.get("outcome_source"):
                    st.caption(detail["outcome_source"])
    if takeaway := result.get("key_takeaway"):
        # The plain-language answer closes the feedback, after the measurements and tips. A labelled
        # box sets it apart from the bold lead-ins the coach uses inside its paragraphs.
        with st.container(border=True, key=f"{key}_takeaway"):
            st.caption(":material/lightbulb: In short")
            st.markdown(f"**{takeaway}**")
            if visual := result.get("takeaway_visual"):
                render_cue(api_url, player, visual)
    resource = result.get("instructional_resource")
    resources = {}
    for item in [resource, *result.get("additional_resources", [])]:
        if item:
            resources.setdefault(item["url"], item)
    if resources:
        with st.container(key=f"{key}_resources"):
            for item in resources.values():
                render_resource(item)
    sources = [source for source in result.get("knowledge_references", []) if source["url"] not in resources]
    if sources:
        with st.expander("Supporting coaching sources"):
            for source in sources:
                if source["url"]:
                    st.markdown(f"[{source['source']}]({source['url']})")
                else:
                    st.caption(source["source"])


def render_resource(resource):
    """A recommended video or reading: what it is, why it matters for this player, and a direct link."""
    video = resource["kind"] == "video"
    with st.container():
        media, text = st.columns([1, 2]) if resource.get("thumbnail_url") else (None, st.container())
        if media is not None:
            # Thumbnails are only present when verified on the publisher's page.
            media.image(resource["thumbnail_url"], width="stretch")
        with text:
            st.markdown(f"[**{resource['title']}**]({resource['url']})")
            attribution = " · ".join(filter(None, (resource["organization"], resource.get("creator"))))
            st.caption(f"{'Instructional video' if video else 'Reading'} · {attribution}")
            if watch_for := resource.get("watch_for"):
                st.write(watch_for)
            if section := resource.get("section"):
                st.caption(section)
        if relevance := resource.get("relevance"):
            st.markdown(f"**What to watch for:** {relevance}")
        if video and resource.get("embed_url"):
            with st.expander("Play here"):
                st.video(resource["embed_url"])
        st.link_button("Watch video" if video else "Read article", resource["url"])
        if exercise := resource.get("exercise"):
            st.caption(exercise)


def render_memory(api_url, player, on_error):
    try:
        memory = memory_request(api_url, player)
    except requests.RequestException as error:
        on_error(error)
        return

    if focus := memory.get("focus"):
        with st.expander("My practice plan"):
            st.markdown(f"**Current focus · {focus['title']}**")
            st.write(focus["cue"])
            st.caption(focus["exercise"])
            render_progress(memory.get("progress"))
            reports = {"completed": "I completed the drill", "difficulty": "I found it difficult",
                       "helped": "It helped", "did_not_help": "It didn’t help"}
            with st.form(f"coach_feedback_{focus['id']}", clear_on_submit=True):
                kind = st.selectbox("Practice update", reports, format_func=reports.get)
                report = st.text_area("What happened?", max_chars=800)
                if st.form_submit_button("Save practice update"):
                    try:
                        memory_request(api_url, player, "PATCH", {
                            "focus_id": focus["id"], "report_kind": kind, "report": report,
                        })
                        st.rerun()
                    except requests.RequestException as error:
                        on_error(error)
            for report in [item for item in memory["reports"] if item["focus_id"] == focus["id"]][-3:]:
                st.caption(reports[report["kind"]] + (f" · {report['text']}" if report["text"] else ""))

    if any(memory.get(field) for field in ("goal", "experience", "preferences", "recommendations", "reports")):
        with st.sidebar.expander("Coaching history"):
            confirm = st.checkbox("Clear saved coaching for this player", key=f"confirm_reset_{player}")
            if st.button("Reset saved coaching", disabled=not confirm, key=f"reset_coaching_{player}"):
                try:
                    memory_request(api_url, player, "DELETE")
                    st.session_state.messages = []
                    st.rerun()
                except requests.RequestException as error:
                    on_error(error)
