"""A look-ahead "expert" that cheats by peeking at the future.

Obstacles in this game don't depend on what the player does, so we can run a
copy of the game a couple of seconds ahead, record where every obstacle will
be, and then search over the dino's own moves for a way through. The expert
goes with a preferred action (normally the rule bot's) whenever that still
survives the whole horizon, and otherwise picks one that does.

It's slow (a search every step) and it uses information the agent doesn't
get, so it's only used as a teacher; the trained network sees nothing but
the normal observation.
"""

import common  # noqa: F401
import pygame
from main import DUCK, JUMP, RUN, Dinosaur

HORIZON = 40  # steps, a bit more than a full jump


class _Ghost:
    """Stands in for the dino while we record obstacle positions."""

    rect = pygame.Rect(-10_000, -10_000, 1, 1)

    def update(self, action):
        pass


def future_obstacles(game, horizon=HORIZON):
    """Obstacle rects for each of the next `horizon` steps."""
    twin = game.clone()
    twin.player = _Ghost()
    track = []
    for _ in range(horizon):
        twin.update(RUN)
        track.append([o.rect.copy() for o in twin.obstacles])
    return track


def _copy(dino):
    twin = Dinosaur.__new__(Dinosaur)
    twin.__dict__.update(dino.__dict__)
    twin.rect = dino.rect.copy()
    return twin


def _key(dino, t):
    # Coarse on purpose: merges near-identical states so the search stays
    # small. Every path we actually return is simulated exactly.
    return t, dino.rect.y // 3, round(dino.jump_vel / 0.4), dino.dino_jump, dino.dino_duck


def _survives(dino, t, track, seen):
    if t == len(track):
        return True
    key = _key(dino, t)
    if key in seen:
        return False
    seen.add(key)
    for action in (RUN, DUCK, JUMP):
        nxt = _copy(dino)
        nxt.update(action)
        if any(nxt.rect.colliderect(r) for r in track[t]):
            continue
        if _survives(nxt, t + 1, track, seen):
            return True
    return False


def expert_action(game, preferred=RUN, horizon=HORIZON):
    """Action for `game` right now that survives the whole horizon.

    `preferred` is tried first (the rule bot's choice works well: its timing
    is easy for a network to copy), then the others. Falls back to RUN if
    nothing survives.
    """
    track = future_obstacles(game, horizon)
    seen = set()
    for action in (preferred,) + tuple(a for a in (RUN, DUCK, JUMP) if a != preferred):
        dino = _copy(game.player)
        dino.update(action)
        if any(dino.rect.colliderect(r) for r in track[0]):
            continue
        if _survives(dino, 1, track, seen):
            return action
    return RUN
