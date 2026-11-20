### 4.0 Validation-only experiment ladder (our sweeps)

Before this notebook was run, we explored imputation methods and training settings with scripts that `exec` **the protocol cells of this notebook verbatim** (setup, Cora/LCC loader, fixed splits and nested masks, `get_input_features()`, `fit_one_gcn()`), so every sweep used the same features, initialisation, training loop and Validation-based checkpoint rule as the cells below. **Only Validation Accuracy was used; Test labels were never read.** The score of a variant is the mean Best Validation Accuracy over seeds 42/43/44, separately for each missing rate; a change was kept only if it raised that score. All results are in `results/ladder/` (CSV) and in the repository's `results/stages/` (one JSON line per fit).

The table shows the ladder step by step (each row adds one kind of change to the previous winner, per missing rate); the plot shows how Validation Accuracy moved at each missing rate.
