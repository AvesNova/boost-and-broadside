"""Theme files (bnb.view.play.themes): what is saved is read again, and a file from before a
colour or a choice went still opens."""

import dataclasses
import tomllib

import pytest

from bnb.view.play import themes
from bnb.view.play.themes import Library, Theme


def test_the_shipped_themes_name_only_what_a_theme_has():
    """`parse` leaves an unknown value out, so a misspelt look setting shows only here."""
    names = {field.name for field in dataclasses.fields(Theme)}
    for name in themes.shipped_names():
        values = tomllib.loads((themes.SHIPPED / f"{name}.toml").read_text())
        assert values.keys() <= names, name
        assert themes.load(name).name == name
        for field, choices in themes.LOOK_CHOICES.items():
            assert values.get(field, choices[0]) in choices, (name, field)


def test_a_theme_saved_before_a_value_went_still_opens(tmp_path):
    library = Library(tmp_path)
    mine = dataclasses.replace(themes.load(themes.DEFAULT), name="mine", grid_pattern="hex")
    path = library.save(mine)
    assert library.load("mine") == mine
    text = path.read_text()
    old = text.replace('contour_shapes = "fields+edge"', 'contour_shapes = "fields+edge+zones"')
    assert old != text
    path.write_text(old + 'neutral = "#D8D8D8"\n')
    assert library.load("mine") == mine
    path.write_text(text.replace("sky = ", "skies = "))
    with pytest.raises(ValueError, match="missing \\['sky'\\]"):
        library.load("mine")
