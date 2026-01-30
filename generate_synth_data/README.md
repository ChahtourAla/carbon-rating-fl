# Generate Synthetic Tabular Data

This project trains a **REaLTabFormer** model on a tabular CSV and generates synthetic rows, then writes both the synthetic dataset and a real+synthetic combined dataset to disk.

## What it does
- Loads `projects_modeling_dataset.csv`
- Drops a set of text-heavy columns (see `DROP_COLS` in `generate_synth.py`)
- Trains a REaLTabFormer tabular model (includes the label column so it is generated too)
- Samples synthetic rows
- Saves:
  - `synthetic_1000.csv` (synthetic rows only)
  - `real_plus_synth.csv` (original + synthetic)
  - `rtf_model/` (saved model artifacts)

## Files
- `generate_synth.py` — main script
- `projects_modeling_dataset.csv` — input dataset
- `synthetic_1000.csv` — output synthetic dataset (generated)
- `real_plus_synth.csv` — output combined dataset (generated)
- `rtf_model/` — saved model directory (generated)

## Requirements
- Python 3.9+ recommended
- Packages:
  - `pandas`
  - `realtabformer`
  - `torch` (dependency of `realtabformer`)

Install:
```bash
pip install pandas realtabformer torch
```

## How to run
From the project folder:
```bash
python generate_synth.py
```

You should see confirmation messages and the output CSVs will be updated.

## Configuration
Edit the **SETTINGS** section in `generate_synth.py`:
- `INPUT_CSV`: input file name
- `OUTPUT_SYNTH`: synthetic output file name
- `OUTPUT_COMBINED`: combined output file name
- `N_SYNTH`: number of synthetic rows to generate
- `DEVICE`: `"cpu"` or `"cuda"` (if you have a GPU)
- `LABEL_COL`: label/target column that must exist in the input
- `DROP_COLS`: list of columns to remove before training

## Notes
- The label column **must** exist in the input CSV; otherwise the script raises an error.
- If you change column names or the dataset schema, update `DROP_COLS` and `LABEL_COL` accordingly.

