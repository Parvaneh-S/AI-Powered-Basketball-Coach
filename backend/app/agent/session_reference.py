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
NUMBERED_SESSIONS = re.compile(
    r"\bsessions?\s*#?(\d+)\b(?:\s+(?:and|vs\.?|versus|&)\s*#?(\d+)\b)?", re.I,
)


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


def player_session_names(player):
    """The names the player gave their sessions: {"Multi Shots 2": id}."""

    return {
        item["name"].strip(): item["session_id"]
        for item in list_player_sessions(player)
        if (item.get("name") or "").strip()
    }


def named_session_spans(question, names=None):
    """
    [(start, session_id)] for each session name in the question, and the
    question with those names blanked out (same length).

    Longest name first, so "Multi Session 1" is not also read as "Session 1".
    The blanked text keeps "Multi Shots 2" from being read as shot 2.
    """

    text = question
    found = []

    for name, session_id in sorted((names or {}).items(), key=lambda item: -len(item[0])):
        pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, name.split())) + r"(?!\w)"
        for match in list(re.finditer(pattern, text, re.I)):
            found.append((match.start(), session_id))
            text = text[:match.start()] + " " * (match.end() - match.start()) + text[match.end():]

    return found, text


def sessions_in_question(question, numbers, names=None):
    """
    Database ids of the sessions the question names, in the order named.

    A session's own name ("Multi Shots 2") is matched first. "session 2"
    (or "sessions 2 and 3") in the rest of the question means the player's
    own Session 2. Numbers the player has no session for are left out.
    """

    found, text = named_session_spans(question, names)

    for match in NUMBERED_SESSIONS.finditer(text):
        for group in (1, 2):
            value = match.group(group)
            if value and int(value) in numbers:
                found.append((match.start(group), numbers[int(value)]))

    return list(dict.fromkeys(session_id for _, session_id in sorted(found)))


def session_from_question(question, numbers, names=None):
    """
    The database id of the one session the question names, or None.

    "last / latest / most recent / newest / today's session" means the
    newest session; "session 2" means the player's own Session 2, and a
    session's own name means that session. A question naming several
    sessions (a comparison) returns None.
    """

    named = sessions_in_question(question, numbers, names)
    latest = bool(LATEST_SESSION.search(question))

    if latest and not named and numbers:
        return numbers[max(numbers)]

    if len(named) == 1 and not latest:
        return named[0]

    return None


def session_id_for_number(value, numbers):
    """The database id of the player's Session <value>; the value itself if unknown."""

    return numbers.get(int(value), int(value))
