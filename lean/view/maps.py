"""Maps: matches to start by name, saved as files.

A map is the part of a match that is the place and the fleets (`Map`): ships per team and the
game settings a map sets (`lean.view.match.MAP_SETTINGS`: the arena and its boundary, the
fields, the spawn rule, the lineup, the fog) where they differ from the game's own. A match
is a map with a seed and each team's agent (`Map.match`), and a map is made from a match by
leaving those out (`Map.of_match`), so every way of starting a match reads and writes the one
description, `MatchSettings`.

There are three places a map comes from (`Map.place`):

- "code": the game's own map, `DEFAULT` (GameConfig() as it is, 4 against 4), read-only;
- "user": the player's own, one JSON file each in the user's configuration directory (`USER`);
- "project": one JSON file each in the repository (`PROJECT`), for maps worth keeping with
  the code.

A saved map's name is lowercase words joined by hyphens ("big-sky"), unique over both places,
so a name always means one map. A file holds `ships_per_team` and `game`: a setting the game
gains later (a mode, fixed spawn points) becomes one more `game` field, and the files written
before it keep reading. A map that tunes the ships also holds `card`, the description's ship
card (`lean.view.match.map_card`: by ship type, the card fields that differ from the game's
own), inline; it is not a game setting and no row of the map form edits it (the live window's
Ships panel does).
"""

import dataclasses
import json
import pathlib
import re

import platformdirs

from .match import SCRIPTED, MatchSettings, map_card, map_game

USER = pathlib.Path(platformdirs.user_config_dir("boost-and-broadside")) / "maps"
PROJECT = pathlib.Path(__file__).resolve().parent / "data" / "maps"
NAME = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
PLACES = ("user", "project")
PLACE_LABELS = {"code": "the game's own", "user": "yours", "project": "in the project"}


@dataclasses.dataclass(frozen=True)
class Map:
    """A map: its name, ships per team, its game settings (as MatchSettings.game), where it
    comes from and its ship card (as MatchSettings.card; {}: the game's own ships)."""

    name: str
    ships_per_team: tuple[int, int] = (4, 4)
    game: dict = dataclasses.field(default_factory=dict)
    place: str = "user"
    card: dict = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        checked = self.match()  # MatchSettings' checks and forms, at the map's making
        object.__setattr__(self, "ships_per_team", checked.ships_per_team)
        object.__setattr__(self, "game", checked.game)
        object.__setattr__(self, "card", checked.card)

    @property
    def saved(self) -> bool:
        """Whether the map is a file (the game's own is not)."""
        return self.place in PLACES

    def match(self, seed: int = 0, agents: tuple[str, str] = (SCRIPTED, SCRIPTED)) -> MatchSettings:
        """A match on this map."""
        return MatchSettings(tuple(self.ships_per_team), seed, agents, dict(self.game), self.card)

    @classmethod
    def of_match(cls, name: str, settings: MatchSettings, place: str = "user") -> Map:
        """The map a match is played on, under a name."""
        return cls(name, settings.ships_per_team, dict(settings.game), place, settings.card)

    def renamed(self, name: str, place: str | None = None) -> Map:
        """The same map under another name (and in another place)."""
        return dataclasses.replace(self, name=name, place=self.place if place is None else place)


DEFAULT = Map("default", place="code")
RESERVED = {DEFAULT.name}


def to_json(game_map: Map) -> dict:
    """A map's file: its fleets, its game settings (a lineup as a list) and, when it tunes
    the ships, its card."""
    game = {
        name: list(value) if isinstance(value, tuple) else value
        for name, value in game_map.game.items()
    }
    data = {"ships_per_team": list(game_map.ships_per_team), "game": game}
    if game_map.card:
        data["card"] = {name: dict(fields) for name, fields in game_map.card.items()}
    return data


def from_json(name: str, data: dict, place: str) -> Map:
    """The map of a file's contents; fails saying what is wrong with them."""
    unknown = sorted(set(data) - {"ships_per_team", "game", "card"})
    if unknown:
        raise ValueError(f"unknown entries {unknown}: a map holds ships_per_team, game and card")
    sizes = data["ships_per_team"]
    if not (isinstance(sizes, list) and all(type(size) is int for size in sizes)):
        raise ValueError(f"ships_per_team {sizes!r}: two whole numbers")
    game, card = map_game(data.get("game", {})), map_card(data.get("card", {}))
    return Map(name, tuple(sizes), game, place, card)


class Maps:
    """The maps by name: the game's own and the saved ones in `user` and `project` (the
    directories of the user's and the project's files)."""

    def __init__(
        self, user: str | pathlib.Path = USER, project: str | pathlib.Path = PROJECT
    ) -> None:
        self.directories = {"user": pathlib.Path(user), "project": pathlib.Path(project)}

    def saved(self) -> list[Map]:
        """The saved maps, the project's last, each place's by name. A file that does not
        read is left out (`problems` names it)."""
        found = []
        for place in PLACES:
            for path in self._files(place):
                try:
                    found.append(self._read(path, place))
                except ValueError, KeyError, TypeError, OSError:
                    continue
        return found

    def problems(self) -> list[str]:
        """Why each saved map file that does not read does not."""
        found = []
        for place in PLACES:
            for path in self._files(place):
                try:
                    self._read(path, place)
                except (ValueError, KeyError, TypeError, OSError) as error:
                    found.append(f"{path}: {error}")
        return found

    def names(self) -> list[str]:
        """Every name `find` takes: the game's own map, then the saved ones."""
        return [DEFAULT.name, *(game_map.name for game_map in self.saved())]

    def find(self, name: str) -> Map:
        """The map of this name; fails listing the names."""
        if name == DEFAULT.name:
            return DEFAULT
        place = self.place_of(name)
        if place is None:
            raise ValueError(f"no map {name!r}; one of {self.names()}")
        return self._read(self.path(name, place), place)

    def place_of(self, name: str) -> str | None:
        """Where a saved map of this name is ("user" or "project"), or None."""
        if NAME.fullmatch(name) is None or name in RESERVED:
            return None
        for place in PLACES:
            if self.path(name, place).is_file():
                return place
        return None

    def path(self, name: str, place: str) -> pathlib.Path:
        """Where the saved map of this name lives in `place`; fails for a name that is not
        lowercase words joined by hyphens, or that is the game's own map's."""
        if NAME.fullmatch(name) is None:
            raise ValueError(f"map name {name!r}: use lowercase words joined by hyphens")
        if name in RESERVED:
            raise ValueError(f"{name!r} is the game's own map; choose another name")
        return self.directories[place] / f"{name}.json"

    def save(self, game_map: Map, replacing: str | None = None) -> pathlib.Path:
        """Write a map to its place. It may replace only the saved map `replacing` (the one
        being edited, which moves when the name or the place changes); any other saved map
        of that name stays and the save fails."""
        path = self.path(game_map.name, game_map.place)
        place = self.place_of(game_map.name)
        if place is not None and game_map.name != replacing:
            raise ValueError(f"a map {game_map.name!r} is saved already ({PLACE_LABELS[place]})")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(to_json(game_map), indent=2) + "\n")
        if replacing is not None:  # the edited map's old file, when it moved
            for where in PLACES:
                stale = self.path(replacing, where)
                if stale != path and stale.is_file():
                    stale.unlink()
        return path

    def rename(self, name: str, new: str) -> pathlib.Path:
        """Give a saved map another name, in its place."""
        game_map = self.find(name)
        if not game_map.saved:
            raise ValueError(f"{name} is the game's own map; save a copy under another name")
        if new == name:
            return self.path(name, game_map.place)
        return self.save(game_map.renamed(new), replacing=name)

    def delete(self, name: str) -> None:
        """Delete a saved map's file."""
        place = self.place_of(name)
        if place is None:
            raise ValueError(f"no saved map {name!r}")
        self.path(name, place).unlink()

    def _files(self, place: str) -> list[pathlib.Path]:
        directory = self.directories[place]
        if not directory.is_dir():
            return []
        return sorted(
            path for path in directory.glob("*.json") if NAME.fullmatch(path.stem) is not None
        )

    def _read(self, path: pathlib.Path, place: str) -> Map:
        return from_json(path.stem, json.loads(path.read_text()), place)
