"""
Stable team per tracked ID, with hysteresis.

The shirt-colour classifier is right most of the time but not every frame:
shade, a teammate in front, motion blur. Deciding each frame on its own makes
players blink between teams. A majority over the whole life of an ID fixes the
blinking but never lets go: after an ID swap (two players crossing) the ID now
follows a player of the other team and keeps the old colour for good.

`TeamVoter` keeps the last `window` votes of each ID. The team changes only when
the other team holds at least `switch_share` of a full enough window, that is,
when the classifier has disagreed for a sustained stretch (an ID swap), not for
one bad frame.
"""
from collections import Counter, deque
from typing import Deque, Dict, Hashable, Iterable, List, Optional


class TeamVoter:
    """
    Example:
        ```python
        voter = TeamVoter(window=25)          # ~1 s at 25 fps
        teams = voter.update(players.tracker_id, classifier.predict(crops))
        ```
    """

    def __init__(self, window: int = 25, switch_share: float = 0.7,
                 min_votes: int = 8) -> None:
        """
        Args:
            window: Recent votes kept per ID (frames).
            switch_share: Share of the window the other team needs to take
                over an ID that already has a team.
            min_votes: Votes needed in the window before a switch is allowed.
        """
        self.window = window
        self.switch_share = switch_share
        self.min_votes = min_votes
        self.votes: Dict[Hashable, Deque[int]] = {}
        self.team: Dict[Hashable, int] = {}
        self.switches = 0

    def vote(self, track_id: Hashable, team: int) -> int:
        """Adds one vote and returns the team now assigned to the ID."""
        q = self.votes.setdefault(track_id, deque(maxlen=self.window))
        q.append(int(team))
        counts = Counter(q)
        current = self.team.get(track_id)
        if current is None:
            self.team[track_id] = counts.most_common(1)[0][0]
        else:
            best, n = counts.most_common(1)[0]
            if best != current and len(q) >= self.min_votes and n >= self.switch_share * len(q):
                self.team[track_id] = best
                self.switches += 1
        return self.team[track_id]

    def update(self, track_ids: Iterable[Hashable], teams: Iterable[int]) -> List[int]:
        """Votes for several IDs at once; returns their assigned teams."""
        return [self.vote(t, k) for t, k in zip(track_ids, teams)]

    def get(self, track_id: Hashable) -> Optional[int]:
        return self.team.get(track_id)
