"""Plot style for the heavy-ion samples.

Registers the lhcHI truth/generated entries in the upstream plot_utils
dictionaries, so the vendored _upstream/plot_utils.py stays unmodified.
Import plot_utils from here, not from _upstream, so the entries are present.

Provenance: thesis team (moved out of scripts/plot_utils.py, commit f06621f).
"""
from ._upstream import plot_utils

plot_utils.line_style.update({
    "lhcHI_truth": "-",
    "lhcHI_gen": "dotted",
})

plot_utils.colors.update({
    "lhcHI_truth": "black",
    "lhcHI_gen": "#d95f02",
})

plot_utils.name_translate.update({
    "lhcHI_truth": "Truth",
    "lhcHI_gen": "Generated",
})

__all__ = ["plot_utils"]
