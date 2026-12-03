import re
from pathlib import Path
from time import sleep

import requests
import streamlit as st

from frontend.coach_tabs import MIN_COMPARABLE, PANELS, accuracy_chart, chartable_sessions, render_coach_page
from frontend.service import (
    API_URL,
    create_player,
    error_text,
    fetch_job,
    fetch_player_jobs,
    fetch_players,
    fetch_recordings,
    fetch_sessions,
    player_url,
    save_player_profile,
    remove_session,
    show_request_error,
    update_outcome,
    upload_video,
)
from frontend.session_detail import render_form_analysis, render_recording


PAGES = {
    "home": ("Home", ":material/home:"),
    "sessions": ("Sessions", ":material/video_library:"),
    "coach": ("Coach", ":material/chat_bubble:"),
    "progress": ("Progress", ":material/monitoring:"),
}
NO_SESSION = 0
st.set_page_config(page_title="ShotCoach", page_icon="🏀", layout="wide", initial_sidebar_state="collapsed")
# None until the player list is loaded; main() then picks a default.
st.session_state.setdefault("player_name", st.query_params.get("player"))
st.session_state.setdefault("messages", [])
st.session_state.setdefault("coach_session", None)
st.session_state.setdefault("coach_recording", None)


def go(page, session=None, recording=None):
    st.session_state.pop("session_removal", None)
    # A practice-plan pop-up belongs to the page it was opened on.
    st.session_state.pop("practice_dialog", None)
    params = {"page": page}
    if session is not None:
        params["session"] = str(session)
    if recording is not None:
        params["recording"] = recording
    st.query_params.from_dict(params)


def continue_coaching():
    go("coach", st.session_state.coach_session, st.session_state.coach_recording)
    if attempt := st.session_state.get("coach_attempt"):
        st.query_params["attempt"] = attempt


def change_player(player):
    """Switch player and drop everything on screen that belonged to the previous one."""
    if player == st.session_state.player_name:
        return
    st.session_state.player_name = player
    st.session_state.player_switched = True
    st.session_state.messages = []
    st.session_state.pop("pending_question", None)
    st.session_state.coach_session = None
    st.session_state.coach_recording = None
    st.session_state.pop("coach_attempt", None)
    for key in (*PANELS.values(), "practice_saved", "practice_error"):
        st.session_state.pop(key, None)
    st.session_state.pop("upload_complete", None)
    st.session_state.pop("clip_results", None)
    current = st.query_params.get("page", "home")
    go("sessions" if current == "session" else current)


def pick_player(key):
    change_player(st.session_state[key])


def add_player(prefix):
    key = f"{prefix}_new_player"
    try:
        name = create_player(st.session_state.get(f"{key}_name", ""),
                             st.session_state.get(f"{key}_age"), st.session_state.get(f"{key}_sex") or None)
    except requests.RequestException as error:
        st.session_state.player_error = (prefix, error_text(error).removeprefix("API error: "))
        return
    st.session_state[f"{key}_name"] = ""
    st.session_state[f"{key}_age"] = None
    st.session_state[f"{key}_sex"] = ""
    st.session_state.player_added = name
    st.session_state[f"{prefix}_adding_player"] = False
    change_player(name)


def save_profile(prefix, key):
    player = st.session_state.player_name
    try:
        save_player_profile(player, st.session_state[f"{key}_age"], st.session_state[f"{key}_sex"] or None)
    except requests.RequestException as error:
        st.session_state.player_error = (prefix, error_text(error).removeprefix("API error: "))
        return
    st.session_state.profile_saved = player


SEXES = {"": "Prefer not to say", "female": "Female", "male": "Male"}
PROFILE_HELP = ("Age and gender are optional. Sharing them helps the AI coach give more accurate feedback, "
                "for example the right ball size, shooting range and practice load for you.")


def profile_fields(key, age=None, sex=None):
    st.number_input("Age (optional)", min_value=5, max_value=100, step=1, value=age, key=f"{key}_age",
                    placeholder="Not given")
    st.selectbox("Gender (optional)", list(SEXES), index=list(SEXES).index(sex or ""), format_func=SEXES.get,
                 key=f"{key}_sex")


def player_controls(players, prefix):
    """Choose an existing player, add one or edit their profile. Each player's history and coaching stay separate."""
    current = st.session_state.player_name
    names = [item["name"] for item in players]
    # A player opened from the address may not be saved yet; they are created on their first upload.
    options = names if not current or current in names else [current, *names]
    if options:
        key = f"{prefix}_player_selector"
        st.session_state[key] = current if current in options else None
        st.selectbox("Player", options, key=key, on_change=pick_player, args=(key,),
                     placeholder="Choose a player")
    if current:
        saved = next((item for item in players if item["name"] == current), {})
        age, sex = saved.get("age"), saved.get("sex")
        # The key follows the saved values, so the form always opens with what is stored.
        key = f"{prefix}_profile_{current}_{age}_{sex}"
        with st.expander(f"{current}'s profile", icon=":material/badge:"):
            with st.form(f"{key}_form", border=False):
                profile_fields(key, age, sex)
                st.caption(PROFILE_HELP)
                st.form_submit_button("Save profile", key=f"{prefix}_save_profile", icon=":material/save:",
                                      on_click=save_profile, args=(prefix, key))
    # With players to choose from, the add form stays folded behind a button; the first-run page
    # ("start") has no one to choose yet, so it shows the form straight away.
    adding = f"{prefix}_adding_player"
    if prefix != "start" and not st.session_state.get(adding):
        st.button("Add player", key=f"{prefix}_show_add_player", icon=":material/add:",
                  on_click=st.session_state.__setitem__, args=(adding, True))
    else:
        with st.form(f"{prefix}_new_player", border=True):
            st.markdown("**Add a player**")
            st.text_input("Name", max_chars=100, key=f"{prefix}_new_player_name")
            profile_fields(f"{prefix}_new_player")
            st.caption(PROFILE_HELP)
            add_column, cancel_column = st.columns(2)
            add_column.form_submit_button("Add player", key=f"{prefix}_add_player", icon=":material/person_add:",
                                          type="primary", on_click=add_player, args=(prefix,))
            if prefix != "start":
                cancel_column.form_submit_button("Cancel", key=f"{prefix}_cancel_add_player", type="tertiary",
                                                 on_click=st.session_state.__setitem__, args=(adding, False))
    error = st.session_state.get("player_error")
    if error and error[0] == prefix:
        st.error(st.session_state.pop("player_error")[1])
    st.caption("Each player has their own sessions, history and coaching.")


@st.dialog("Players")
def players_dialog(players):
    player_controls(players, "dialog")
    # Close the dialog and reload the page for the newly selected player or saved profile.
    if st.session_state.pop("player_switched", False) or "profile_saved" in st.session_state:
        st.rerun()


def session_name(session):
    if session.get("name"):
        return session["name"]
    # The player's own numbering (1, 2, ...), never the database id.
    number = session.get("session_number")
    if number is None:
        number = st.session_state.get("session_numbers", {}).get(session["session_id"])
    return f"Practice session {number}" if number is not None else "Practice session"


def date_label(session):
    return session["date"] or "Date unavailable"


def accuracy_label(session):
    value = session.get("accuracy_pct")
    return f"{value:g}%" if value is not None else "Unavailable"


def practice_totals(sessions):
    """Attempts, makes and misses summed over all of the player's sessions."""
    return {"attempts": sum(item.get("shot_count") or 0 for item in sessions),
            "made": sum(item.get("made") or 0 for item in sessions),
            "missed": sum(item.get("missed") or 0 for item in sessions)}


def overall_accuracy_label(totals):
    """Makes as a share of all detected attempts."""
    if not totals["attempts"]:
        return "Unavailable"
    return f"{round(100 * totals['made'] / totals['attempts'], 1):g}%"


def recording_label(recording):
    return recording["name"] or recording["video_id"]


def session_cards(sessions, key):
    with st.container(key=f"session_list_{key}"):
        for session in sessions:
            name_column, action_column = st.columns([3, 1.3], vertical_alignment="center")
            name = session_name(session)
            name_column.markdown("**" + name + "**")
            count = session["shot_count"]
            summary = f"{date_label(session)} · {count} {'attempt' if count == 1 else 'attempts'}"
            if count:
                made, missed, unknown = (session.get(field) for field in ("made", "missed", "unknown"))
                if None in (made, missed, unknown):
                    summary += " · Outcome counts unavailable"
                else:
                    summary += f" · {made} made · {missed} missed"
                    if unknown:
                        summary += f" · {unknown} unknown"
            name_column.caption(summary)
            action_column.button(f"Open {name}", key=f"{key}_{session['session_id']}", type="tertiary",
                                 icon=":material/arrow_forward:", icon_position="right",
                                 on_click=go, args=("session", session["session_id"]))


def home_page(sessions, players):
    name_column, switch_column = st.columns([3, 1.3], vertical_alignment="center")
    name_column.caption(f":material/person: Practicing as **{markdown_text(st.session_state.player_name)}**")
    if switch_column.button("Switch or add player", key="home_change_player", type="tertiary",
                            icon=":material/group:"):
        players_dialog(players)
    with st.container(key="practice_hero"):
        st.title("Ready for your next practice?", anchor=False)
        st.write("Upload a recording to review your shooting form and get feedback from your coach.")
        st.button("Upload video", type="primary", icon=":material/upload:", on_click=go, args=("upload",))

    st.subheader("Practice history")
    if sessions:
        with st.container(key="practice_overview"):
            totals = practice_totals(sessions)
            columns = st.columns(5)
            columns[0].metric("Sessions", len(sessions))
            columns[1].metric("Detected attempts", totals["attempts"])
            columns[2].metric("Makes", totals["made"])
            columns[3].metric("Misses", totals["missed"])
            columns[4].metric("Overall accuracy", overall_accuracy_label(totals),
                              help="Makes divided by all detected attempts, across every session. "
                                   "Attempts with an unknown result count as attempts.")
        st.subheader("Recent sessions")
        session_cards(sessions[:3], "recent")
        if len(sessions) > 3:
            st.button("View all sessions", on_click=go, args=("sessions",))
    else:
        st.info("Your practice sessions will appear here after your first analysis.")

    st.divider()
    st.button("Open AI coach", icon=":material/chat_bubble:", on_click=continue_coaching)


def upload_page(player, sessions):
    st.button("Back to sessions", type="tertiary", icon=":material/arrow_back:", on_click=go, args=("sessions",))
    st.title("New practice recording")
    # An analysis still running (just started, or picked up after visiting another page):
    # the form stays on screen, locked, with the spinner under it.
    job_id = st.query_params.get("job") or running_job(player)
    busy = job_id is not None
    with st.container(key="recording_upload"):
        file = st.file_uploader("Upload your basketball recording", type=["mp4", "mov"],
                                help="Drag and drop or browse for an MP4 or MOV. Maximum file size is 1 GB.",
                                key=f"upload_file_{player}_{st.session_state.get('upload_revision', 0)}",
                                disabled=busy)
    if file is not None:
        st.video(file, format="video/quicktime" if file.name.lower().endswith(".mov") else "video/mp4")
        if file.name.lower().endswith(".mov"):
            st.caption("MOV preview depends on your browser. ShotCoach checks and converts the file during analysis.")
    with st.container(key="recording_tips"):
        st.subheader("Recording tips")
        st.write("Use a stable side-view camera. Keep your whole body, the ball, and the hoop in frame.")

    names = {item["session_id"]: f"{session_name(item)} · {date_label(item)}" for item in sessions}
    target = st.selectbox("Practice session", [NO_SESSION, *names],
                          format_func=lambda value: names.get(value, "Start a new session"),
                          key=f"upload_session_{player}", disabled=busy) or None
    name = (st.text_input("Session name (optional)", max_chars=100, key=f"upload_name_{player}", disabled=busy)
            if target is None else None)
    arm = st.selectbox("Shooting arm", ["right", "left"], format_func=str.capitalize, disabled=busy)
    # "Full recording with session coaching" (mode "recording") is hidden here;
    # its backend endpoint is kept and can be offered again by adding it back.
    modes = {
        "single": "One shot",
        "multi": "Multi-shot (practice video)",
    }
    # No default: the player must choose, because each mode refuses the other kind of video.
    mode = st.radio("Analysis mode", list(modes), index=None, format_func=modes.__getitem__,
                    key=f"upload_mode_{player}", disabled=busy)
    if busy:
        st.button("Analyze recording", type="primary", icon=":material/play_arrow:", disabled=True)
        follow_upload_job(player, job_id)
        return
    if not st.button("Analyze recording", type="primary", icon=":material/play_arrow:"):
        return
    if file is None:
        st.warning("Select a video to analyze.")
        return
    if mode is None:
        st.warning("Choose an analysis mode: One shot or Multi-shot.")
        return
    if file.size > 1024 * 1024 * 1024:
        st.error("The maximum upload size is 1 GB.")
        return
    try:
        with st.spinner("Uploading your recording", show_time=True):
            result = upload_video(file, player, arm, target, name.strip() if name else None, mode)
        if "job_id" in result:
            st.query_params.from_dict({"page": "upload", "job": result["job_id"], "player": player})
            st.rerun()
        session_id, video_id = result["session_id"], result["video_id"]
    except requests.RequestException as error:
        show_request_error(error)
        return
    except (KeyError, TypeError, ValueError):
        st.error("The upload returned an unexpected result. Check Sessions for the recording.")
        return

    open_uploaded_session(player, session_id, video_id)


def open_uploaded_session(player, session_id, video_id):
    st.session_state.upload_revision = st.session_state.get("upload_revision", 0) + 1
    st.session_state.upload_complete = (player, session_id, video_id)
    go("session", session_id, video_id)
    st.rerun()


ACTIVE_JOB = ("queued", "running")


def running_job(player):
    """The player's analysis that is still running, if any."""
    try:
        return next((job["job_id"] for job in fetch_player_jobs(player) if job["status"] in ACTIVE_JOB), None)
    except requests.RequestException:
        return None


def job_progress(job):
    """Progress fraction and label for an analysis."""
    total = job.get("total") or 0
    done = job.get("done") or 0
    stage = job["stage"]
    if total and done < total:
        if job.get("mode") == "recording":
            stage = f"{stage} ({done:,} of {total:,} frames)"
        elif job.get("mode") == "single":
            stage = f"{stage} (step {done + 1} of {total})"
    return (min(done / total, 1.0) if total else 0), stage


def job_target(job):
    """(session_id, video_id) a completed analysis saved, or None when nothing was saved."""
    result = job.get("result") or {}
    if job.get("mode") in ("single", "recording"):
        return result["session_id"], result["video_id"]
    clip = next((shot["video_id"] for shot in result.get("shots", []) if shot["status"] == "success"), None)
    return (result["session_id"], clip) if result.get("shots_analysed") and clip else None


def open_job_session(player, job):
    st.session_state.get("watched_jobs", {}).pop(job["job_id"], None)
    if job.get("mode") == "multi":
        st.session_state.clip_results = (player, job["result"])
    open_uploaded_session(player, *job_target(job))


@st.fragment(run_every=3)
def analysis_status(player):
    """
    Show the player's running analyses on every page and
    announce the ones this browser saw finish.
    """
    try:
        jobs = fetch_player_jobs(player)
    except requests.RequestException:
        return
    watched = st.session_state.setdefault("watched_jobs", {})
    for job in jobs:
        job_id, status = job["job_id"], job["status"]
        name = markdown_text(job.get("original_filename") or "your video")
        if status in ACTIVE_JOB:
            watched[job_id] = status
            with st.container(border=True, key=f"job_status_{job_id}"):
                text, action = st.columns([3, 1.3], vertical_alignment="center")
                text.markdown(f":material/hourglass_top: **Analyzing {name}**")
                text.progress(*job_progress(job))
                if action.button("View progress", key=f"job_view_{job_id}", type="tertiary",
                                 icon=":material/arrow_forward:", icon_position="right"):
                    go("upload")
                    st.query_params["job"] = job_id
                    st.rerun()
            continue
        if job_id not in watched:
            continue
        if watched[job_id] in ACTIVE_JOB:
            # It just finished: reload the whole page so the new session is listed.
            watched[job_id] = status
            st.rerun()
        with st.container(border=True, key=f"job_status_{job_id}"):
            text, action = st.columns([3, 1.3], vertical_alignment="center")
            target = job_target(job) if status == "completed" else None
            if target:
                text.markdown(f":material/check_circle: **Finished analyzing {name}.**")
                if action.button("Open session", key=f"job_open_{job_id}", type="primary"):
                    open_job_session(player, job)
            else:
                text.markdown(f":material/error: **Could not analyze {name}.** "
                              + markdown_text(job.get("error") or "No shots could be analyzed."))
            if action.button("Dismiss", key=f"job_dismiss_{job_id}", type="tertiary"):
                watched.pop(job_id, None)
                st.rerun()


def upload_another():
    if st.button("Upload another video"):
        st.query_params.pop("job", None)
        st.rerun()


def follow_upload_job(player, job_id):
    """
    Wait for an analysis under a spinner with a running timer. Moving to
    another page stops only this wait; the analysis continues on the backend.
    """
    try:
        job = fetch_job(job_id)
        if job["player_name"] != player:
            st.info("This analysis belongs to another player.")
            return
        message = "Analyzing your shot" if job.get("mode") == "single" else "Analyzing your recording"
        with st.spinner(message, show_time=True):
            # A practice video also shows how many of its shots are done.
            progress = st.empty() if job.get("mode") != "single" else None
            while job["status"] in ACTIVE_JOB:
                if progress is not None:
                    progress.progress(*job_progress(job))
                sleep(2)
                job = fetch_job(job_id)
    except requests.RequestException as error:
        show_request_error(error)
        if error.response is not None and error.response.status_code == 404:
            upload_another()
        else:
            st.button("Retry progress")
        return
    if job["status"] == "completed" and job_target(job):
        open_job_session(player, job)
    st.session_state.get("watched_jobs", {}).pop(job_id, None)
    if job["status"] == "failed":
        st.error(job["error"])
    else:
        st.error("No shot clips could be analyzed.")
        st.dataframe(job["result"]["shots"], hide_index=True)
    upload_another()


def sessions_page(sessions):
    st.title("Practice sessions")
    if st.session_state.pop("session_removed", False):
        st.success("Practice session removed.")
    st.button("Upload video", type="primary", icon=":material/upload:", on_click=go, args=("upload",))
    if sessions:
        session_cards(sessions, "all")
    else:
        st.info("You have no saved practice sessions yet.")


def requested_session(sessions):
    value = st.query_params.get("session")
    return next((item for item in sessions if str(item["session_id"]) == value), None)


def change_recording(session_id, key):
    go("session", session_id, st.session_state[key])


def confirm_session_removal(player, session):
    session_id = session["session_id"]
    st.warning("This permanently removes the session and its shot results from your practice history. "
               "Video files stay on disk.")
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", key="cancel_remove_session", width="stretch"):
        st.session_state.pop("session_removal", None)
        st.rerun()
    if confirm.button("Confirm removal", key="confirm_remove_session", type="primary", width="stretch"):
        try:
            remove_session(player, session_id)
        except requests.RequestException as error:
            show_request_error(error)
            return
        if st.session_state.coach_session == session_id:
            st.session_state.coach_session = None
            st.session_state.coach_recording = None
            st.session_state.pop("coach_attempt", None)
        st.session_state.session_removed = True
        go("sessions")
        st.rerun()


def session_page(player, sessions):
    st.button("Back to sessions", type="tertiary", icon=":material/arrow_back:", on_click=go, args=("sessions",))
    session = requested_session(sessions)
    if not session:
        st.warning("This practice session is unavailable for the current player.")
        return
    session_id = session["session_id"]
    title, actions = st.columns([3, 1], vertical_alignment="center")
    title.title(session_name(session))
    title.caption(date_label(session))
    if actions.button("Remove session", key="remove_session", icon=":material/delete:", width="stretch"):
        st.session_state.session_removal = (player, session_id)
    if st.session_state.get("session_removal") == (player, session_id):
        with st.container(border=True):
            confirm_session_removal(player, session)
    clip_results = st.session_state.get("clip_results")
    if clip_results and clip_results[0] == player and clip_results[1]["session_id"] == session_id:
        result = clip_results[1]
        st.caption(f"{result['shots_analysed']} of {result['shots_found']} shot clips analyzed.")
        with st.expander("Practice video processing results"):
            st.dataframe(result["shots"], hide_index=True)
    recordings = {item["video_id"]: item for item in fetch_recordings(player) if item["session_id"] == session_id}
    if not recordings:
        st.info("There are no recordings available for this session.")
        st.button("Discuss with AI coach", type="primary", icon=":material/chat_bubble:",
                  on_click=go, args=("coach", session_id))
        return

    requested = st.query_params.get("recording")
    if requested is not None and requested not in recordings:
        st.warning("This recording is unavailable in the selected session.")
    video_id = requested if requested in recordings else next(iter(recordings))
    if len(recordings) > 1:
        key = f"detail_recording_{player}_{session_id}_{video_id}"
        st.selectbox("Recording", list(recordings), index=list(recordings).index(video_id),
                     format_func=lambda value: recording_label(recordings[value]), key=key,
                     on_change=change_recording, args=(session_id, key))
    if st.session_state.get("upload_complete") == (player, session_id, video_id):
        st.success("Recording analyzed and saved.")
        del st.session_state.upload_complete

    recording = fetch_recordings(player, video_id)
    st.button("Discuss with AI coach", type="primary", icon=":material/chat_bubble:",
              on_click=go, args=("coach", session_id, video_id))
    video_url = None
    if recording["video_available"]:
        video_url = f"{player_url(player)}/recordings/{video_id}/video"
        with st.container(key="primary_recording"):
            st.video(video_url)
    else:
        st.info("The original recording is unavailable. Saved analysis is shown below.")

    attempt = render_recording(recording, update_outcome, show_request_error, video_url)
    if attempt:
        render_form_analysis(attempt, video_id)


def coach_page(player, sessions):
    render_coach_page(player, sessions, requested_session(sessions))


def progress_page(sessions):
    st.title("Practice progress")
    if not sessions:
        st.info("Analyze a recording to start tracking your practice history.")
        st.button("Upload video", type="primary", icon=":material/upload:", on_click=go, args=("upload",))
        return

    st.subheader("Session history")
    st.caption("Accuracy uses every shot with a known outcome. Blank counts are unavailable.")
    st.dataframe([
        {"Session": session_name(item), "Date": date_label(item), "Attempts": item["shot_count"],
         "Makes": item.get("made"), "Misses": item.get("missed"), "Unknown": item.get("unknown"),
         "Accuracy": accuracy_label(item)}
        for item in sessions
    ], hide_index=True, width="stretch")

    st.subheader("Accuracy over time")
    # Sessions arrive newest first; the chart reads left to right, oldest to newest.
    charted = chartable_sessions(list(reversed([item for item in sessions if item.get("shot_count")])))
    if len(charted) >= 2:
        st.altair_chart(accuracy_chart(charted), width="stretch")
        skipped = sum(1 for item in sessions if item.get("shot_count")) - len(charted)
        note = (f" {skipped} {'session has' if skipped == 1 else 'sessions have'} fewer than "
                f"{MIN_COMPARABLE} known outcomes and {'is' if skipped == 1 else 'are'} left out of the chart."
                if skipped else "")
        st.caption("Each point is one session's make rate; the dashed line is your rate across these sessions. "
                   "Hover a point for its details." + note)
    else:
        st.caption(f"The chart appears once two sessions each have at least {MIN_COMPARABLE} shots with a "
                   "known outcome.")


def render_brand(key):
    # One brand mark for the desktop rail and the mobile header; CSS shows whichever fits the screen.
    with st.container(key=key, horizontal=True, vertical_alignment="center", gap="small"):
        st.markdown(":material/sports_basketball:", width="content")
        st.markdown("**ShotCoach**", width="content")


def markdown_text(value):
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|:~$])", r"\\\1", value or "")


def render_navigation(page, connected, players):
    active = "sessions" if page in ("upload", "session") else page
    with st.container(key="main_navigation"):
        render_brand("navigation_brand")
        for column, (slug, (label, icon)) in zip(st.columns(4), PAGES.items()):
            with column:
                options = {"on_click": continue_coaching} if slug == "coach" else {"on_click": go, "args": (slug,)}
                st.button(label, key=f"nav_{slug}", type="primary" if active == slug else "secondary",
                          icon=icon, width="stretch", **options)
        with st.container(key="navigation_player"):
            st.caption("Current player")
            name = markdown_text(st.session_state.player_name)
            st.markdown(f":material/person: **{name or 'No player selected'}**")
            if st.button("Change player", key="nav_change_player", type="tertiary", icon=":material/group:",
                         disabled=not connected):
                players_dialog(players)
            status = "connected" if connected else "disconnected"
            st.caption(f":{'green' if connected else 'red'}[:material/circle:] Backend {status}")


def render_styles():
    # Match native widgets and custom surfaces to the same Streamlit theme.
    tokens = {
        "text": "textColor",
        "muted": "grayTextColor",
        "page": "backgroundColor",
        "card": "secondaryBackgroundColor",
        "line": "borderColor",
        "accent": "primaryColor",
        "selection": "orangeBackgroundColor",
        "raised": "grayBackgroundColor",
    }
    declarations = "".join(f"--sc-{name}: {st.get_option(f'theme.{option}')};"
                           for name, option in tokens.items())
    st.html(f"<style>:root {{ {declarations} }}</style>")
    st.html(Path(__file__).with_name("shotcoach.css"))


def main():
    page = st.query_params.get("page", "home")
    if page not in (*PAGES, "upload", "session"):
        page = "home"
    render_styles()
    try:
        requests.get(f"{API_URL}/api/health", timeout=3).raise_for_status()
        connected = True
    except requests.RequestException:
        connected = False
    # Only a callback from a full run can be pending here; a dialog handles its own.
    st.session_state.pop("player_switched", None)
    players = []
    if connected:
        try:
            players = fetch_players()
        except requests.RequestException as error:
            show_request_error(error)
        if st.session_state.player_name is None:
            # First visit: the demo player if present, otherwise the first saved player.
            names = [item["name"] for item in players]
            st.session_state.player_name = "TestPlayer" if "TestPlayer" in names else next(iter(names), "")
    if added := st.session_state.pop("player_added", None):
        st.toast(f"Added {added}. Their uploads and coaching are saved separately.", icon=":material/person_add:")
    if saved := st.session_state.pop("profile_saved", None):
        st.toast(f"Saved {saved}'s profile. The coach will use it in its next answers.", icon=":material/save:")
    with st.sidebar:
        st.subheader("Players")
        if connected:
            player_controls(players, "sidebar")
        with st.container(key="sidebar_backend_status"):
            if connected:
                st.success("Backend connected")
            else:
                st.error("Backend disconnected")

    with st.container(key=f"shotcoach_header_{page}"):
        render_brand("header_brand")
    # Fixed-position navigation renders first so it stays visible during long coaching requests.
    render_navigation(page, connected, players)
    player = st.session_state.player_name
    # Keep the player in the address (?player=...) so a browser refresh
    # stays on the same player. Navigation rewrites the address without it.
    if player and st.query_params.get("player") != player:
        st.query_params["player"] = player
    elif not player:
        st.query_params.pop("player", None)
    try:
        if not player:
            if not connected:
                st.error("Cannot reach the backend. Start the FastAPI server, then refresh this page.")
                return
            st.title("Who is practicing?", anchor=False)
            st.write("Add a player to start uploading recordings. Each player gets their own history and coaching.")
            player_controls(players, "start")
            return
        if page != "upload":
            analysis_status(player)
        sessions = fetch_sessions(player)
        if page == "home":
            home_page(sessions, players)
        elif page == "upload":
            upload_page(player, sessions)
        elif page == "sessions":
            sessions_page(sessions)
        elif page == "session":
            session_page(player, sessions)
        elif page == "coach":
            coach_page(player, sessions)
        else:
            progress_page(sessions)
    except requests.RequestException as error:
        show_request_error(error)


main()
