"""Paired-seed experiments: a committed spec of arms and seeds (spec), its runs and rating
(runner), and the analysis of the ratings (analysis). Command line: python -m bnb.experiment."""

from bnb.experiment.spec import Spec, SpecError, parse

__all__ = ["Spec", "SpecError", "parse"]
