import os
import numpy as np
import pandas as pd

PARAMETERS = ["X0", "Xf", "Alpha", "Tau_Min", "F_ratio", "Phi", "Delta", "R"]


def _series_to_row(section_name, file_name, values):
    row = {"Section": section_name, "File": file_name}
    for col in PARAMETERS:
        row[col] = values.get(col, float("nan"))
    return row


def weighted_var(values, weights):
    """מחשב שונות ממושקלת (ddof=0) כדי שסכום הרכיבים יהיה שווה בדיוק לשונות הכוללת."""
    valid = ~np.isnan(values) & ~np.isnan(weights) & (weights > 0)
    if not np.any(valid):
        return float("nan")
    v = values[valid]
    w = weights[valid]
    mean = np.average(v, weights=w)
    return float(np.average((v - mean) ** 2, weights=w))


def process_cycles_summary(folder_path):
    cycle_files = sorted(
        [
            filename
            for filename in os.listdir(folder_path)
            if filename.endswith("_cycles.csv.csv")
        ]
    )

    if not cycle_files:
        raise ValueError("No _cycles.csv.csv files were found in the selected folder")

    all_cycle_values = []
    all_delta_x = []
    pair_means_list = []
    pair_weights_list = []
    within_pair_diffs_list = []
    within_pair_weights_list = []

    for filename in cycle_files:
        file_path = os.path.join(folder_path, filename)
        df = pd.read_csv(file_path)

        missing_columns = [col for col in (["Side"] + PARAMETERS) if col not in df.columns]
        if missing_columns:
            print(f"Skipping {filename}: missing columns {missing_columns}")
            continue

        side_norm = df["Side"].astype(str).str.strip().str.lower()
        cycle_df = df[side_norm.isin(["left", "right"])].copy()

        if cycle_df.empty:
            print(f"Skipping {filename}: no Left/Right cycle rows found")
            continue

        for col in PARAMETERS:
            cycle_df[col] = pd.to_numeric(cycle_df[col], errors="coerce")

        all_cycle_values.append(cycle_df[PARAMETERS])

        # חישוב ממוצע הזוג (כלל המחזורים בקובץ)
        pair_mean = cycle_df[PARAMETERS].mean()
        pair_count = cycle_df[PARAMETERS].count()
        pair_means_list.append(pair_mean)
        pair_weights_list.append(pair_count)

        # חישוב עבור כל צד בנפרד (Left / Right)
        for side in ["left", "right"]:
            side_cycles = cycle_df[side_norm[cycle_df.index] == side][PARAMETERS]
            if side_cycles.empty:
                continue

            side_mean = side_cycles.mean()
            side_count = side_cycles.count()

            # 1. הפרש ממוצע התא מממוצע הזוג (Delta_x)
            within_pair_diffs_list.append(side_mean - pair_mean)
            within_pair_weights_list.append(side_count)

            # 2. תנודות רגעיות של כל מחזור סביב ממוצע התא (delta_x)
            delta_x_df = side_cycles - side_mean
            all_delta_x.append(delta_x_df)

    if not all_cycle_values:
        raise ValueError("No valid cycle data found in _cycles.csv.csv files")

    all_values_df = pd.concat(all_cycle_values, ignore_index=True)
    all_delta_x_df = pd.concat(all_delta_x, ignore_index=True)
    pair_means_df = pd.DataFrame(pair_means_list)
    pair_weights_df = pd.DataFrame(pair_weights_list)
    within_diffs_df = pd.DataFrame(within_pair_diffs_list)
    within_weights_df = pd.DataFrame(within_pair_weights_list)

    # חישוב 4 השונויות (ddof=0 להתאמה מתמטית מלאה)
    var_total = all_values_df[PARAMETERS].var(ddof=0)
    var_delta_x = all_delta_x_df[PARAMETERS].var(ddof=0)

    var_between_pairs = pd.Series(
        {
            col: weighted_var(pair_means_df[col].values, pair_weights_df[col].values)
            for col in PARAMETERS
        }
    )

    var_within_pairs = pd.Series(
        {
            col: weighted_var(within_diffs_df[col].values, within_weights_df[col].values)
            for col in PARAMETERS
        }
    )

    # בדיקת סכום הרכיבים וחישוב אחוזים
    var_sum_check = var_between_pairs + var_within_pairs + var_delta_x
    pct_between_pairs = (var_between_pairs / var_total) * 100
    pct_within_pairs = (var_within_pairs / var_total) * 100
    pct_delta_x = (var_delta_x / var_total) * 100

    summary_rows = [
        _series_to_row("1_Total_Variance_Sigma2_X", "ALL_FILES", var_total),
        _series_to_row("2_Var_Between_Pairs_Sigma2_MeanX", "ALL_FILES", var_between_pairs),
        _series_to_row("3_Var_Within_Pairs_Sigma2_DeltaX", "ALL_FILES", var_within_pairs),
        _series_to_row("4_Var_Cycle_Fluctuations_Sigma2_deltaX", "ALL_FILES", var_delta_x),
        _series_to_row("5_Sum_Of_Components_Check", "ALL_FILES", var_sum_check),
        _series_to_row("6_Pct_Between_Pairs (%)", "ALL_FILES", pct_between_pairs),
        _series_to_row("7_Pct_Within_Pairs (%)", "ALL_FILES", pct_within_pairs),
        _series_to_row("8_Pct_Cycle_Fluctuations (%)", "ALL_FILES", pct_delta_x),
    ]

    final_df = pd.DataFrame(summary_rows)
    output_file = os.path.join(folder_path, "cycles_summary_statistics.csv")
    final_df.to_csv(output_file, index=False)

    print(f"Saved summary statistics: {output_file}")
    return output_file


if __name__ == "__main__":
    from tkinter import filedialog

    analysis_dir = filedialog.askdirectory(title="Select folder containing _cycles.csv.csv files")
    if analysis_dir:
        process_cycles_summary(analysis_dir)
