"""A small local web tool over the game's own code: ship tuning charts and a hit range.
`python -m bnb.tool` (needs the `tools` extra); see src/bnb/tool/NOTES.md."""

import os

from bnb.game import core

# The game's rules as the tool flies and charts them (one source for the hit range, the
# flown checks and the charts): a fixed arena (no shrinking zone, no clock); BNB_POST_STALL=0 in the
# server's environment turns the post-stall regime off (GameConfig.post_stall), BNB_FIELDS=0
# removes the fields (the hit range has none).
CONFIG_SETTINGS = {
    "zone_shrink_speed": 0.0,
    "post_stall": os.environ.get("BNB_POST_STALL", "1") != "0",
    **({"field_count": 0} if os.environ.get("BNB_FIELDS", "1") == "0" else {}),
}


def flight_config() -> core.GameConfig:
    """The GameConfig the tool flies and charts (CONFIG_SETTINGS)."""
    return core.GameConfig(**CONFIG_SETTINGS)
