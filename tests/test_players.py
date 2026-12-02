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
    assert listed == {"name": name, "session_count": 0, "shot_count": 0}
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
    frontend.text_input(key="sidebar_new_player_name").set_value(name.lower())
    frontend.button(key="sidebar_add_player").click().run(timeout=20)
    assert any("already exists" in item.value for item in frontend.error)

    use_player(frontend, "TestPlayer")
    assert frontend.session_state["player_name"] == "TestPlayer"
    assert not any("Your practice sessions will appear here" in item.value for item in frontend.info)
