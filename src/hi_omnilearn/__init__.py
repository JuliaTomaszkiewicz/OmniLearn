"""hi_omnilearn: OmniLearn/PET diffusion model for heavy-ion (O-O, Pb-Pb) event generation.

Layout
  _upstream/   unmodified OmniLearn code (Mikuni & Nachman), see _upstream/UPSTREAM.md
  data/        preprocessing of ALICE trees and the heavy-ion data loader
  model/       PET_lhcHI diffusion model
  train.py     training
  evaluate.py  generation and validation
  validation/  plots, metrics and classifier test
  style.py     plot style for heavy-ion samples

Baseline: everything up to commit ff911ea (R. Sadek) is previous work;
`git diff ff911ea` on the main branch shows the thesis-team additions.
"""
