"""Players: list them, create one before their first upload, and keep their profile.

Every session, recording, shot and coaching record belongs to one
player, so each player's history and coaching stay separate.
Age and sex are optional; the coach uses them to tailor feedback.
"""

from sqlalchemy import func, select

from backend.app.database.models import Player, PracticeSession, SessionLocal, Shot


MAX_NAME_LENGTH = 100
MIN_AGE, MAX_AGE = 5, 100
SEXES = ("female", "male")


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


def clean_profile(age=None, sex=None):
    """Validate the optional profile fields; None means not given."""
    if age is not None and not (isinstance(age, int) and MIN_AGE <= age <= MAX_AGE):
        raise ValueError(f"Age must be a whole number from {MIN_AGE} to {MAX_AGE}.")
    sex = (sex or "").strip().lower() or None
    if sex is not None and sex not in SEXES:
        raise ValueError("Sex must be female or male, or left empty.")
    return {"age": age, "sex": sex}


def find_player(db, name):
    return db.scalar(select(Player).where(Player.name == name).order_by(Player.id))


def player_profile(name):
    """The player's stated age and sex; empty when unknown."""
    with SessionLocal() as db:
        player = find_player(db, name)
        return {"age": player.age, "sex": player.sex} if player else {"age": None, "sex": None}


def list_players():
    """Every player with their profile and session and attempt counts, sorted by name."""
    with SessionLocal() as db:
        active = PracticeSession.removed_at.is_(None)
        sessions = (select(PracticeSession.player_id, func.count(PracticeSession.id).label("count"))
                    .where(active).group_by(PracticeSession.player_id).subquery())
        shots = (select(PracticeSession.player_id, func.count(Shot.id).label("count"))
                 .join(Shot, Shot.session_id == PracticeSession.id)
                 .where(active).group_by(PracticeSession.player_id).subquery())
        rows = db.execute(
            select(Player.name, Player.age, Player.sex,
                   func.coalesce(sessions.c.count, 0), func.coalesce(shots.c.count, 0))
            .outerjoin(sessions, sessions.c.player_id == Player.id)
            .outerjoin(shots, shots.c.player_id == Player.id)
            .order_by(Player.id)
        ).all()
    # Older databases may hold the same name twice; list each name once.
    players = {}
    for name, age, sex, session_count, shot_count in rows:
        entry = players.setdefault(name, {"name": name, "age": age, "sex": sex, "session_count": 0, "shot_count": 0})
        entry["session_count"] += session_count
        entry["shot_count"] += shot_count
    return sorted(players.values(), key=lambda item: item["name"].casefold())


def create_player(name, age=None, sex=None):
    """
    Create a player and return their name. Names are unique
    ignoring case, so "alice" cannot be added next to "Alice".
    """
    name = clean_name(name)
    profile = clean_profile(age, sex)
    with SessionLocal() as db:
        for existing in db.scalars(select(Player.name)):
            if existing.casefold() == name.casefold():
                raise PlayerExistsError(existing)
        db.add(Player(name=name, **profile))
        db.commit()
    return name


def update_profile(name, age=None, sex=None):
    """
    Save the player's age and sex (None clears a field). A player
    not saved yet (no uploads) is created, as an upload would.
    """
    profile = clean_profile(age, sex)
    with SessionLocal() as db:
        player = find_player(db, name)
        if player is None:
            player = Player(name=clean_name(name))
            db.add(player)
        player.age, player.sex = profile["age"], profile["sex"]
        db.commit()
    return profile
