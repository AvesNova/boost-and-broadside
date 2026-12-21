"""Every public module of the code and the scripts has a docstring: the reference's page of
a package opens with it. Classes, functions and methods are reported, not held
(`python -m toolbox.tests.docs.docstrings`)."""

from . import docstrings


def test_every_public_module_has_a_docstring():
    missing = [name for _, name in docstrings.missing("module")]
    assert not missing, "\n".join(missing)
