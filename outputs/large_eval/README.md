## Large-scale evaluation artifacts (supporting material)

This folder contains **optional** supporting artifacts from the 10,000-sample evaluations mentioned in the notebook.

These files are included for transparency and to back up the headline claims, but the main capstone deliverable is still the demo notebook + its local outputs.

### Contents

- `adaptive_results_10k.json`
  - Multi-domain 10K adaptive-vs-fixed results (aggregated per sample).
- `cometkiwi_scores_10k.json`
  - Multi-domain 10K COMETKiwi scores (per sample, per variant).
- `adaptive_results_10k_taskmaster_en_strict.json` / `.csv`
  - Taskmaster 10K strict-English adaptive-vs-fixed results.
- `cometkiwi_scores_10k_taskmaster_en_strict.json`
  - Taskmaster 10K strict-English COMETKiwi scores.

### Not included (by design)

- 10K input datasets (`validation_set_10k*.json`)
- Large translation dumps (`validation_set_*_with_translations.json`)

