"""Players: list them and create one before their first upload.

Every session, recording, shot and coaching record belongs to one
player, so each player's history and coaching stay separate.
"""

from sqlalchemy import func, select

from backend.app.database.models import Player, PracticeSession, SessionLocal, Shot


MAX_NAME_LENGTH = 100


class PlayerExistsError(ValueError):
    def __init__(self, name):
        super().__init__(f"A player named '{name}' already exists.")
        self.name = name


def clean_name(name):
    """Trim the name and collapse repeated spaces."""
    name = " ".join((name or "").split())
    if not name:
        raise ValueError("Player name cannot be empty.")
    if len(name) > MAX_NAME_LENGTH:
        raise ValueError(f"Player name must be at most {MAX_NAME_LENGTH} characters.")
    return name


def list_players():
    """Every player with their session and attempt counts, sorted by name."""
    with SessionLocal() as db:
        active = PracticeSession.removed_at.is_(None)
        sessions = (select(PracticeSession.player_id, func.count(PracticeSession.id).label("count"))
                    .where(active).group_by(PracticeSession.player_id).subquery())
        shots = (select(PracticeSession.player_id, func.count(Shot.id).label("count"))
                 .join(Shot, Shot.session_id == PracticeSession.id)
                 .where(active).group_by(PracticeSession.player_id).subquery())
        rows = db.execute(
            select(Player.name, func.coalesce(sessions.c.count, 0), func.coalesce(shots.c.count, 0))
            .outerjoin(sessions, sessions.c.player_id == Player.id)
            .outerjoin(shots, shots.c.player_id == Player.id)
        ).all()
    # Older databases may hold the same name twice; list each name once.
    players = {}
    for name, session_count, shot_count in rows:
        entry = players.setdefault(name, {"name": name, "session_count": 0, "shot_count": 0})
        entry["session_count"] += session_count
        entry["shot_count"] += shot_count
    return sorted(players.values(), key=lambda item: item["name"].casefold())


def create_player(name):
    """
    Create a player and return their name. Names are unique
    ignoring case, so "alice" cannot be added next to "Alice".
    """
    name = clean_name(name)
    with SessionLocal() as db:
        for existing in db.scalars(select(Player.name)):
            if existing.casefold() == name.casefold():
                raise PlayerExistsError(existing)
        db.add(Player(name=name))
        db.commit()
    return name
