import pandas as pd
from realtabformer import REaLTabFormer
import inspect

# =========================
# SETTINGS (edit if needed)
# =========================
INPUT_CSV = "projects_modeling_dataset.csv"
OUTPUT_SYNTH = "synthetic_1000.csv"
OUTPUT_COMBINED = "real_plus_synth.csv"

N_SYNTH = 1000 
DEVICE = "cpu"

LABEL_COL = "final_rating"

# ✅ Columns to drop (tailored from your dataset)
DROP_COLS = [
    "project_name_canonical",
    "cadt_projectname",
    "cadt_name_clean",
    "calyx_project_name",
    "bezero_name",
    "calyx_proponent_display_name",
    "calyx_proponent_name",
    "bezero_description",
    "bezero_summary_analysis",
]

def main():
    # 1) Load
    df = pd.read_csv(INPUT_CSV)

    # 2) Drop columns (ignore if missing)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

    # 3) Basic sanity check
    if LABEL_COL not in df.columns:
        raise ValueError(f"Label column '{LABEL_COL}' not found. Available: {list(df.columns)}")

    # 4) Train REaLTabFormer (tabular)
    rtf = REaLTabFormer(
        model_type="tabular",
        epochs=30,
        gradient_accumulation_steps=4,
        logging_steps=100,
    )

    # Train on the full dataset (includes label so generated rows include label too)
    rtf.fit(df, device=DEVICE, qt_max="compute", num_bootstrap=10)

    # 5) Save model (optional but recommended)
    rtf.save("rtf_model/")

    # 6) Generate synthetic rows
    synth = rtf.sample(
        n_samples=N_SYNTH,
        gen_batch=64,
        device=DEVICE
    )

    # 7) Save synthetic + combined
    synth.to_csv(OUTPUT_SYNTH, index=False)
    combined = pd.concat([df, synth], ignore_index=True)
    combined.to_csv(OUTPUT_COMBINED, index=False)

    print(f"✅ Saved synthetic: {OUTPUT_SYNTH} ({len(synth)} rows)")
    print(f"✅ Saved combined : {OUTPUT_COMBINED} ({len(combined)} rows)")

if __name__ == "__main__":
    main()
