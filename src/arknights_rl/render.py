from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from arknights_rl.game import Game


def render_ascii(game: Game) -> str:
    rows = [list(r) for r in game.board.to_ascii()]
    on_tile: dict[tuple[int, int], list[bool]] = {}
    for enemy in game.enemies.values():
        if game.board.in_bounds(enemy.tile):
            on_tile.setdefault(enemy.tile, []).append(enemy.spec.flying)
    for (r, c), flying in on_tile.items():
        if len(flying) == 1:
            rows[r][c] = "f" if flying[0] else "e"
        else:
            rows[r][c] = str(min(len(flying), 9))
    for op in game.operators.values():
        rows[op.pos[0]][op.pos[1]] = str(op.card_index % 10)
    header = (
        f"t={game.seconds:6.1f}s  DP={game.dp_whole:2d}  LP={game.life_points}  "
        f"enemies={len(game.enemies)}  spawns left={game.spawns_remaining}  "
        f"{game.outcome.name}"
    )
    return "\n".join([header, *("".join(r) for r in rows)])
