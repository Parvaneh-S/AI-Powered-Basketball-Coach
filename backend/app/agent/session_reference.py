"""
Understand which practice session a question is about.

Players see their own session numbers (Session 1, 2, ...), while the
database numbers sessions across all players. A question such as
"How many shots did I make in my last session?" or "What were my angles
in session 2?" is resolved here to the player's own session.
"""

import re

from backend.app.database.sessions import list_player_sessions


LATEST_SESSION = re.compile(
    r"\b(?:last|latest|most recent|newest|today'?s)\s+(?:practice\s+)?session\b",
    re.I,
)
NUMBERED_SESSION = re.compile(r"\bsession\s*#?(\d+)\b", re.I)


def player_session_numbers(player, shots=()):
    """
    Map the player's own session numbers to database ids: {1: id, 2: id}.

    Uses the saved sessions; if there are none (e.g. a test with shots
    that are not in the database), numbers the sessions of the given
    shots in the order they were recorded.
    """

    numbers = {
        item["session_number"]: item["session_id"]
        for item in list_player_sessions(player)
    }

    if not numbers:
        ordered = list(dict.fromkeys(shot.session_id for shot in shots))
        numbers = {index: session_id for index, session_id in enumerate(ordered, start=1)}

    return numbers


def session_from_question(question, numbers):
    """
    The database id of the one session the question names, or None.

    "last / latest / most recent / newest / today's session" means the
    newest session; "session 2" means the player's own Session 2. A
    question naming several sessions (a comparison) returns None.
    """

    named = {int(value) for value in NUMBERED_SESSION.findall(question)}
    latest = bool(LATEST_SESSION.search(question))

    if latest and not named and numbers:
        return numbers[max(numbers)]

    if len(named) == 1 and not latest:
        return numbers.get(named.pop())

    return None


def session_id_for_number(value, numbers):
    """The database id of the player's Session <value>; the value itself if unknown."""

    return numbers.get(int(value), int(value))
