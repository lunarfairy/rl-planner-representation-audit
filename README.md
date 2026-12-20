# External Representation Audit of a Reinforcement-Learning Social Planner

Analysis, activation-matched surrogate modelling, figure generation, and numerical verification code for *"An external audit of the released internal representations of a reinforcement-learning social planner"*, auditing the public GraphNet planner representations released by McKee et al. (*Nature Human Behaviour* **7**, 1787–1796, 2023; https://osf.io/8ahkg).

## Repository structure

- `code/`: core analysis, surrogate training, summary, plotting, and numerical verification scripts (`panel.py`, `gn.py`, `analysis.py`, `surrogate.py`, `summaries.py`, `figures.py`, `verify_numbers.py`, `run_pipeline.sh`, `requirements.txt`).
- `derived_data/`: JSON and CSV outputs produced by the full pipeline from the public OSF evaluation files (see `derived_data/README.md`).
- `source_data/`: Source Data workbooks (`Fig1_source_data.xlsx`–`Fig5_source_data.xlsx`, corresponding to main Figs. 2–6, and `ExtendedDataFig1_source_data.xlsx`).

## System requirements and installation

- **Operating systems**: Tested on Linux (full analysis and surrogate training) and macOS (figure regeneration and verification).
- **Software**: Python 3.11; pinned package versions are listed in `code/requirements.txt` (`numpy`, `pandas`, `scipy`, `scikit-learn`, `networkx`, `torch`, `joblib`, `matplotlib`).
- **Hardware**: No non-standard hardware is required to regenerate figures or verify numbers. Re-running the full surrogate training pipeline benefits from a CUDA-capable GPU (CPU execution is supported but slower).
- **Installation**: Typically completes in under 2 minutes on a standard desktop computer:

```bash
pip install -r code/requirements.txt
```

For regenerating figures only from the bundled `derived_data/`, `numpy`, `pandas`, and `matplotlib` suffice. `code/verify_numbers.py` uses the Python standard library only.

## Demo: reproducing figures and verifying numbers (< 5 s)

To regenerate all data-driven manuscript figures (main Figs. 2–6; main Fig. 1 is the conceptual audit overview diagram) and Extended Data Fig. 1 (300 dpi PNG and vector PDF) from the bundled `derived_data/` (expected runtime < 5 seconds on a standard desktop):

```bash
python3 code/figures.py derived_data figures_out
```

| Manuscript figure | Script | Inputs in `derived_data/` | Outputs in `figures_out/` |
|---|---|---|---|
| Fig. 2 | `code/figures.py` | `results_analysis.json` | `fig1_temporal_audit.{png,pdf}` |
| Fig. 3 | `code/figures.py` | `results_analysis.json`, `group_profile_corr.csv` | `fig2_two_codes.{png,pdf}` |
| Fig. 4 | `code/figures.py` | `results_analysis.json`, `results_surrogate.json` | `fig3_surrogate.{png,pdf}` |
| Fig. 5 | `code/figures.py` | `results_analysis.json`, `atlas.csv` | `fig4_knowledge.{png,pdf}` |
| Fig. 6 | `code/figures.py` | `results_analysis.json`, `results_summaries.json`, `pair_recs.csv` | `fig5_clock.{png,pdf}` |
| Extended Data Fig. 1 | `code/figures.py` | `results_analysis.json`, `pca_scores_codeA.csv`, `crosstemporal_auc.csv` | `edfig1_geometry.{png,pdf}` |

To verify all 114 quoted manuscript values in context against `derived_data/` (< 1 second):

```bash
python3 code/verify_numbers.py path/to/manuscript.md derived_data
```

## Re-running the full pipeline from primary OSF data

Download the three public evaluation files from https://osf.io/8ahkg and place them alongside the scripts in `code/`. `panel.py` verifies row alignment and records SHA-256 checksums in `results_analysis.json` (`audit.validation`):

| File | SHA-256 |
|---|---|
| `evaluation_node_representation_data.csv` | `49fc3884d9cdf3fff0d77f74c293420952c70d48e398905dfdd4aa74808008c6` |
| `evaluation_cooperation_data.csv` | `25cb1d934b60e1f03c476fff674a3066d0d89fbafdcb18e701585a6bda5ca6b8` |
| `evaluation_graph_struct_data.csv` | `fd25e5f1b63714424d988d34748addf980ad971fc6f9229aec463ab95248fa07` |

From the directory containing the scripts and the three CSV files:

```bash
bash run_pipeline.sh          # full run (~2.5 h on GPU; slower on CPU)
bash run_pipeline.sh --quick  # smoke test (~20 min on GPU; fewer bootstrap/refit draws, 1,500 steps, 1 restart)
```

`run_pipeline.sh` executes `analysis.py`, nine leave-one-session-out surrogate cross-validations (`surrogate.py cv`), the final five-member surrogate ensembles and counterfactuals (`surrogate.py final`), and the unified sweep/counterfactual/support summaries (`summaries.py`). Random seeds are fixed throughout; GPU floating-point non-determinism can affect surrogate metrics in the third decimal place.

## Licence

MIT License. See [LICENSE](LICENSE).
