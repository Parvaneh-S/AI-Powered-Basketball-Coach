"""Creating players and keeping each player's history separate."""

from uuid import uuid4

from fastapi.testclient import TestClient

from backend.app.api.main import app
from backend.app.database.recordings import save_recording
from tests.test_coaching_frontend import streamlit_app, use_player  # noqa: F401 (fixture)


client = TestClient(app)


def test_seed_player_is_listed():
    players = {item["name"]: item for item in client.get("/api/players").json()}
    assert players["TestPlayer"]["session_count"] >= 1
    assert players["TestPlayer"]["shot_count"] >= 1


def test_create_player_before_first_upload():
    name = "New " + uuid4().hex
    response = client.post("/api/players", json={"name": f"  {name}  "})
    assert response.status_code == 201
    assert response.json() == {"name": name}
    listed = next(item for item in client.get("/api/players").json() if item["name"] == name)
    assert listed == {"name": name, "age": None, "sex": None, "session_count": 0, "shot_count": 0}
    assert client.get(f"/api/players/{name}/sessions").json() == []


def test_player_names_are_unique_ignoring_case():
    name = "Case " + uuid4().hex
    assert client.post("/api/players", json={"name": name}).status_code == 201
    duplicate = client.post("/api/players", json={"name": name.upper()})
    assert duplicate.status_code == 409
    assert name in duplicate.json()["detail"]
    assert client.post("/api/players", json={"name": "   "}).status_code == 400
    assert client.post("/api/players", json={"name": "x" * 101}).status_code == 400


def test_each_player_only_sees_their_own_sessions():
    first, second = "Iso A " + uuid4().hex, "Iso B " + uuid4().hex
    for name in (first, second):
        client.post("/api/players", json={"name": name})
    session_id = save_recording("iso_" + uuid4().hex, first, None, uuid4().hex, "a.mp4", [], {})
    assert [item["session_id"] for item in client.get(f"/api/players/{first}/sessions").json()] == [session_id]
    assert client.get(f"/api/players/{second}/sessions").json() == []
    assert client.delete(f"/api/players/{second}/sessions/{session_id}").status_code == 404


def test_profile_is_optional_and_validated():
    name = "Profile " + uuid4().hex
    assert client.post("/api/players", json={"name": name, "age": 16, "sex": "Female"}).status_code == 201
    assert client.get(f"/api/players/{name}/profile").json() == {"age": 16, "sex": "female"}
    listed = next(item for item in client.get("/api/players").json() if item["name"] == name)
    assert (listed["age"], listed["sex"]) == (16, "female")

    assert client.put(f"/api/players/{name}/profile", json={"age": None, "sex": "male"}).json() == {
        "age": None, "sex": "male"}
    assert client.put(f"/api/players/{name}/profile", json={"age": 3}).status_code == 400
    assert client.put(f"/api/players/{name}/profile", json={"sex": "unknown"}).status_code == 400
    assert client.post("/api/players", json={"name": "Old " + uuid4().hex, "age": 101}).status_code == 400

    unknown = "Unsaved " + uuid4().hex
    assert client.get(f"/api/players/{unknown}/profile").json() == {"age": None, "sex": None}


def test_coach_receives_age_and_sex_only_when_given():
    from backend.app.agent.context import EvidenceContext
    from backend.app.agent.memory import empty_memory

    shared, private = "Shared " + uuid4().hex, "Private " + uuid4().hex
    client.post("/api/players", json={"name": shared, "age": 14, "sex": "male"})
    client.post("/api/players", json={"name": private})

    def player_context(name):
        return EvidenceContext(name, "How can I improve my shot?", None, (), [], empty_memory()).prompt_memory()

    context = player_context(shared)
    assert (context["age"], context["sex"]) == (14, "male")
    assert "age" not in player_context(private) and "sex" not in player_context(private)


def test_add_player_in_app_switches_to_them(streamlit_app):  # noqa: F811
    frontend, _ = streamlit_app
    frontend.run(timeout=20)
    assert frontend.session_state["player_name"] == "TestPlayer"
    assert "TestPlayer" in frontend.selectbox(key="sidebar_player_selector").options

    name = "Added " + uuid4().hex
    use_player(frontend, name)
    assert not frontend.exception
    assert frontend.session_state["player_name"] == name
    assert frontend.query_params["player"] in (name, [name])
    assert name in frontend.selectbox(key="sidebar_player_selector").options
    assert any("Your practice sessions will appear here" in item.value for item in frontend.info)

    # Adding the same name again is refused and keeps the current player.
    frontend.button(key="sidebar_show_add_player").click().run(timeout=20)
    frontend.text_input(key="sidebar_new_player_name").set_value(name.lower())
    frontend.button(key="sidebar_add_player").click().run(timeout=20)
    assert any("already exists" in item.value for item in frontend.error)

    use_player(frontend, "TestPlayer")
    assert frontend.session_state["player_name"] == "TestPlayer"
    assert not any("Your practice sessions will appear here" in item.value for item in frontend.info)


def test_add_player_with_profile_and_edit_it_in_app(streamlit_app):  # noqa: F811
    frontend, client = streamlit_app
    frontend.run(timeout=20)
    assert any("helps the AI coach give more accurate feedback" in item.value for item in frontend.caption)

    name = "Profiled " + uuid4().hex
    frontend.button(key="sidebar_show_add_player").click().run(timeout=20)
    frontend.text_input(key="sidebar_new_player_name").set_value(name)
    frontend.number_input(key="sidebar_new_player_age").set_value(17)
    frontend.selectbox(key="sidebar_new_player_sex").set_value("female")
    frontend.button(key="sidebar_add_player").click().run(timeout=20)
    assert not frontend.exception
    assert frontend.session_state["player_name"] == name
    assert client.get(f"/api/players/{name}/profile").json() == {"age": 17, "sex": "female"}
    # The add form folds away after adding, and opens empty for the next player.
    assert "sidebar_new_player_name" not in {item.key for item in frontend.text_input}
    frontend.button(key="sidebar_show_add_player").click().run(timeout=20)
    assert frontend.text_input(key="sidebar_new_player_name").value == ""
    assert frontend.number_input(key="sidebar_new_player_age").value is None
    assert frontend.selectbox(key="sidebar_new_player_sex").value == ""
    frontend.button(key="sidebar_cancel_add_player").click().run(timeout=20)

    key = f"sidebar_profile_{name}_17_female"
    assert frontend.number_input(key=f"{key}_age").value == 17
    frontend.number_input(key=f"{key}_age").set_value(18)
    frontend.selectbox(key=f"{key}_sex").set_value("")
    frontend.button(key="sidebar_save_profile").click().run(timeout=20)
    assert not frontend.exception
    assert client.get(f"/api/players/{name}/profile").json() == {"age": 18, "sex": None}
    assert frontend.number_input(key=f"sidebar_profile_{name}_18_None_age").value == 18


def test_backend_start_clears_saved_coaching_memory_but_keeps_sessions(monkeypatch):
    from uuid import uuid4

    from fastapi.testclient import TestClient

    from backend.app.agent.memory import empty_memory, read_memory, save_memory
    from backend.app.api.main import app
    from backend.app.database.recordings import save_recording

    player = "memory_reset_" + uuid4().hex
    video = "memory_video_" + uuid4().hex
    save_recording(video, player, None, uuid4().hex, "clip.mp4",
                   [{"shot_id": f"{video}_shot_1", "shot_outcome": {"prediction": "made"}}], {})
    assert save_memory(player, "", {**empty_memory(), "goal": "make 7 of 10"})
    assert read_memory(player)[1]["goal"] == "make 7 of 10"

    monkeypatch.setenv("SHOTCOACH_RESET_MEMORY_ON_START", "0")
    with TestClient(app):
        pass
    assert read_memory(player)[1]["goal"] == "make 7 of 10"  # switched off: memory kept

    monkeypatch.delenv("SHOTCOACH_RESET_MEMORY_ON_START")
    with TestClient(app) as client:
        assert read_memory(player) == ("", empty_memory())  # default during testing: cleared on start
        sessions = client.get(f"/api/players/{player}/sessions")
        assert sessions.status_code == 200 and len(sessions.json()) == 1  # practice data is kept


def test_add_player_form_opens_from_its_button_and_cancel_folds_it(streamlit_app):  # noqa: F811
    frontend, _ = streamlit_app
    frontend.run(timeout=20)
    names = lambda: {item.key for item in frontend.text_input}  # noqa: E731
    assert "sidebar_new_player_name" not in names()
    assert frontend.button(key="sidebar_show_add_player").label == "Add player"

    frontend.button(key="sidebar_show_add_player").click().run(timeout=20)
    assert "sidebar_new_player_name" in names()
    frontend.button(key="sidebar_cancel_add_player").click().run(timeout=20)
    assert "sidebar_new_player_name" not in names()
    assert not frontend.exception
