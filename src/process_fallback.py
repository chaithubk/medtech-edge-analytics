#!/usr/bin/env python3
"""
Generated Sample Data Processor

Reads generated PSV files (PhysioNet 2019 column layout, no PhysioNet data) and harmonizes them to the
internal data contract for model training. This ensures the model always
trains with realistic sepsis and non-sepsis cases.

Sample data location: data/physionet_sample/training_setA/
- 5 healthy patient records (sepsis = 0)
- 5 sepsis patient records (sepsis = 1)
- Format: Pipe-separated values (PSV) with realistic vital signs
- Generated via: scripts/generate_sample_data.py

Output: data/processed/dataset.csv, one row per patient time step
(patient_id, timestamp), merged with Synthea snapshot rows if available
"""

import sys
from pathlib import Path

import pandas as pd


def compute_sirs(row):
    """Compute SIRS score (0-4) from vital measurements."""
    score = 0
    temp = row.get("temperature")
    if temp is not None and (temp > 38.0 or temp < 36.0):
        score += 1
    hr = row.get("hr")
    if hr is not None and hr > 90:
        score += 1
    rr = row.get("respiratory_rate")
    if rr is not None and rr > 20:
        score += 1
    wbc = row.get("wbc")
    if wbc is not None and (wbc > 12.0 or wbc < 4.0):
        score += 1
    return score


def compute_qsofa(row):
    """Compute qSOFA score (0-2) from vital measurements."""
    score = 0
    rr = row.get("respiratory_rate")
    if rr is not None and rr >= 22:
        score += 1
    sbp = row.get("bp_sys")
    if sbp is not None and sbp <= 100:
        score += 1
    return score


def process_sample_data():
    """Read and harmonize the generated sample data."""

    sample_dir = Path("data/physionet_sample/training_setA")

    if not sample_dir.exists():
        print(f"ERROR: Sample data directory not found: {sample_dir}")
        print("Run: python scripts/generate_sample_data.py")
        return None

    # Find all PSV files
    psv_files = sorted(sample_dir.glob("*.psv"))

    if not psv_files:
        print(f"ERROR: No PSV files found in {sample_dir}")
        return None

    print(f"Processing {len(psv_files)} sample patient records...")

    records = []
    sepsis_positive = 0
    sepsis_negative = 0

    for filepath in psv_files:
        try:
            # Read PSV file (pipe-separated)
            df = pd.read_csv(filepath, sep="|")

            if df.empty:
                continue

            # Keep the full time series: one row per monitoring step, keyed by
            # patient_id + timestamp, so train_and_convert.load_dataset() can
            # compute the same rolling-window features VitalBuffer produces at
            # runtime. Per-patient medians collapse the series and force the
            # legacy 11-feature snapshot path, which the runtime cannot feed.
            patient_rows = []
            for step, row in enumerate(df.itertuples(index=False)):
                record = {
                    "patient_id": filepath.stem,
                    "timestamp": step,
                    "hr": row.HR,
                    "bp_sys": row.SBP,
                    "bp_dia": row.DBP,
                    "o2_sat": row.O2Sat,
                    "temperature": row.Temp,
                    "respiratory_rate": row.Resp,
                    "wbc": row.WBC,
                    "lactate": row.Lactate,
                    "creatinine": row.Creatinine,
                    "sepsis": int(row.SepsisLabel),
                }
                record["sirs_score"] = compute_sirs(record)
                record["qsofa_score"] = compute_qsofa(record)
                patient_rows.append(record)

            records.extend(patient_rows)

            if (df["SepsisLabel"] == 1).any():
                sepsis_positive += 1
            else:
                sepsis_negative += 1

        except Exception as e:
            print(f"  Warning: Failed to parse {filepath.name}: {e}")
            continue

    if not records:
        print("ERROR: No valid records extracted from sample data")
        return None

    df_sample = pd.DataFrame(records)

    patients = sepsis_positive + sepsis_negative
    print(f"✓ Extracted {len(records)} time steps from {patients} patients")
    print(f"  Sepsis positive patients: {sepsis_positive}")
    print(f"  Sepsis negative patients: {sepsis_negative}")

    return df_sample


def merge_with_synthea(df_sample):
    """Merge sample data with existing Synthea data if available."""

    synthea_path = Path("data/processed/dataset.csv")

    if not synthea_path.exists():
        print("No existing Synthea data found. Using sample data only.")
        return df_sample

    try:
        df_synthea = pd.read_csv(synthea_path)
        print(f"Merging with existing Synthea data ({len(df_synthea)} records)...")

        # flatten_fhir.py emits one StandardScaled snapshot row per patient with
        # no patient_id/timestamp. Those rows cannot form rolling windows and are
        # in z-score units, not the physical units the runtime sees, so mixing
        # them in would teach the model that all-zero vitals are healthy.
        if not {"patient_id", "timestamp"}.issubset(df_synthea.columns):
            print(
                "Skipping Synthea merge: snapshot rows (no patient_id/timestamp) "
                "cannot feed the 20-feature rolling-window model."
            )
            return df_sample
        # Drop rows from a previous run of this script so reruns stay idempotent.
        df_synthea = df_synthea[~df_synthea["patient_id"].isin(set(df_sample["patient_id"]))]

        # Ensure same columns
        for col in df_sample.columns:
            if col not in df_synthea.columns:
                df_synthea[col] = 0

        df_synthea = df_synthea[df_sample.columns]

        # Concatenate
        df_merged = pd.concat([df_synthea, df_sample], ignore_index=True)
        print(f"✓ Merged dataset: {len(df_merged)} total records")

        return df_merged

    except Exception as e:
        print(f"Warning: Could not merge Synthea data: {e}")
        return df_sample


def main():
    """Main processor."""

    print("=" * 70)
    print("Generated Sample Data Processor")
    print("=" * 70)
    print()

    # Process sample data
    df_sample = process_sample_data()
    if df_sample is None:
        return False

    print()

    # Merge with Synthea if available
    df_final = merge_with_synthea(df_sample)

    # Handle missing values
    print("Applying missing value imputation...")
    numeric_cols = df_final.select_dtypes(include=["float64", "int64"]).columns
    for col in numeric_cols:
        if df_final[col].isna().any():
            df_final[col] = df_final[col].fillna(df_final[col].median())

    # Export
    output_path = Path("data/processed/dataset.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(output_path, index=False)

    print(f"✓ Dataset exported to {output_path}")
    print()

    # Final statistics
    positive_count = int((df_final["sepsis"] == 1).sum())
    negative_count = len(df_final) - positive_count

    print("Final Dataset Statistics:")
    print(f"  Total rows: {len(df_final)} ({df_final['patient_id'].nunique()} patients)")
    print(f"  Sepsis positive rows: {positive_count}")
    print(f"  Sepsis negative rows: {negative_count}")
    print(f"  Prevalence: {positive_count/len(df_final)*100:.1f}%")
    print()
    print("=" * 70)
    print("Ready for model training!")
    print("=" * 70)

    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
