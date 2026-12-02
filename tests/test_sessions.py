"""
Each player sees their own session numbers (1, 2, ...), even
though the database numbers sessions across all players.
"""

from datetime import datetime, timedelta, timezone

from backend.app.database.models import (
    Player,
    PracticeSession,
    SessionLocal,
)
from backend.app.database.sessions import list_player_sessions


def add_player_with_sessions(name, count):
    start = datetime.now(timezone.utc) - timedelta(days=count)

    with SessionLocal.begin() as db:
        player = Player(name=name)
        db.add(player)
        db.flush()

        for day in range(count):
            db.add(PracticeSession(
                player_id=player.id,
                created_at=start + timedelta(days=day),
            ))


def test_session_numbers_count_per_player():
    add_player_with_sessions("NumberingA", 2)
    add_player_with_sessions("NumberingB", 3)

    for name, count in (("NumberingA", 2), ("NumberingB", 3)):
        sessions = list_player_sessions(name)

        # Newest first: the newest has the highest number,
        # the oldest is 1.
        assert [s["session_number"] for s in sessions] == list(
            range(count, 0, -1)
        )

    # The database IDs are still unique across players.
    ids = [s["session_id"] for s in list_player_sessions("NumberingA")]
    ids += [s["session_id"] for s in list_player_sessions("NumberingB")]
    assert len(set(ids)) == 5


def test_shots_in_a_session_are_listed_in_upload_order():
    from backend.app.database.models import Shot
    from backend.app.database.recordings import list_recordings

    add_player_with_sessions("OrderingA", 1)
    session_id = list_player_sessions("OrderingA")[0]["session_id"]
    start = datetime.now(timezone.utc)

    # Saved as shot 1, 2, 3 with ids chosen so that sorting by
    # id would give a different (wrong) order.
    with SessionLocal.begin() as db:
        for number, video_id in enumerate(("shot_ccc", "shot_aaa", "shot_bbb"), start=1):
            db.add(Shot(
                session_id=session_id, shot_id=f"order_{video_id}", video_id=video_id,
                outcome="unknown", outcome_source="auto", analysis_json="{}",
                original_filename=f"practice.mov (shot {number}, 0:0{number})",
                uploaded_at=start + timedelta(seconds=number),
            ))

    names = [row["name"] for row in list_recordings("OrderingA")]
    assert names == [f"practice.mov (shot {n}, 0:0{n})" for n in (1, 2, 3)]
