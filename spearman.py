import os
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import os

def evaluate_spearman(pseudotime_path, true_data_path, output_directory):
    # Step 1: Load pseudotime and true stage data 
    pseudotime_df = pd.read_csv(pseudotime_path, index_col=0)
    real_data = pd.read_csv(true_data_path, index_col=0)

    # Extract the true stage column
    if "Stage" not in real_data.columns:
        raise ValueError("The file chu2016Data.csv must contain a column named 'Stage'.")

    true_time_df = real_data[["Stage"]].copy()
    true_time_df.rename(columns={"Stage": "RealTime"}, inplace=True)

    # Merge both datasets to ensure alignment by cell ID
    data = pseudotime_df.merge(true_time_df, left_index=True, right_index=True)
    print(f"Loaded {len(data)} cells for evaluation.")

    # Convert categorical Stage labels to numeric ranks (if needed)
    if not np.issubdtype(data["RealTime"].dtype, np.number):
        data["RealTime"] = data["RealTime"].astype("category").cat.codes
        print("Converted categorical 'Stage' values to numeric codes for correlation analysis.")

    t_inferred = data["Pseudotime"].values
    t_real = data["RealTime"].values

    # Step 2: Spearman Correlation 
    rho, pval = spearmanr(t_inferred, t_real)
    print(f"\nSpearman Correlation Coefficient (ρ): {rho:.4f}")
    print(f"p-value: {pval:.4e}")
    if rho > 0.8:
        print("Strong correlation — pseudotime inference is accurate.")
    elif rho > 0.5:
        print("Moderate correlation — pseudotime shows reasonable trend.")
    else:
        print("Weak correlation — pseudotime may not reflect true progression well.")


    # Step 4: Save summary 
    os.makedirs(output_directory, exist_ok=True)

    summary = pd.DataFrame({
        "Spearman_rho": [rho],
        "Spearman_pval": [pval]
    })
    summary.to_csv(f"{output_directory}/spearman_summary.csv", index=False)

    print("\nEvaluation summary saved to", f"{output_directory}/spearman_summary.csv")
