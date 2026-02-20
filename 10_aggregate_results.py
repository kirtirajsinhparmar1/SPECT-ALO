import os
import pandas as pd
import glob

# --- SETTINGS ---
RESULTS_DIR = "/vscratch/grp-rutaoyao/Kirtiraj/ALO/results"
OUTPUT_FILE = os.path.join(RESULTS_DIR, "FINAL_SUMMARY_RANKING.csv")

def parse_cnr_file(filepath):
    """Parses the text file to extract Mean CNR."""
    try:
        with open(filepath, "r") as f:
            for line in f:
                if "Mean CNR:" in line:
                    return float(line.split(":")[-1].strip())
    except Exception:
        return 0.0
    return 0.0

def main():
    print(f"--- Aggregating Results from: {RESULTS_DIR} ---")
    
    data_records = []
    
    # Find all subdirectories (configs)
    subdirs = [d for d in os.listdir(RESULTS_DIR) if os.path.isdir(os.path.join(RESULTS_DIR, d))]
    
    for config_name in subdirs:
        config_path = os.path.join(RESULTS_DIR, config_name)
        
        # Paths to specific metric files
        ji_file = os.path.join(config_path, "metrics_ji.csv")
        cnr_file = os.path.join(config_path, "metrics_cnr.txt")
        
        # Skip if files don't exist (e.g., job failed or logs folder)
        if not os.path.exists(ji_file) or not os.path.exists(cnr_file):
            continue
            
        # 1. Read JI metrics (CSV)
        # Columns: fwhm_mean, sensitivity_total, sensitivity_mean, asci_pct, JI, config
        try:
            df_ji = pd.read_csv(ji_file)
            row = df_ji.iloc[0].to_dict()
        except Exception as e:
            print(f"Skipping {config_name}: Error reading CSV")
            continue
            
        # 2. Read CNR metrics (Text Parse)
        cnr_val = parse_cnr_file(cnr_file)
        row["CNR_Mean"] = cnr_val
        
        # 3. Add explicit Diameter/Displacement for easier plotting later
        # Config name format: "d3.0_disp20.0"
        try:
            parts = config_name.split("_")
            diam = float(parts[0].replace("d", ""))
            disp = float(parts[1].replace("disp", ""))
            row["Diameter_mm"] = diam
            row["Displacement_mm"] = disp
        except:
            row["Diameter_mm"] = 0.0
            row["Displacement_mm"] = 0.0
            
        data_records.append(row)

    # --- Create DataFrame and Sort ---
    if not data_records:
        print("No valid results found! Check your jobs.")
        return

    final_df = pd.DataFrame(data_records)
    
    # Sort by Joint Index (Descending) - The Winner is at the top
    final_df = final_df.sort_values(by="JI", ascending=False)
    
    # Reorder columns for readability
    cols = ["config", "JI", "CNR_Mean", "fwhm_mean", "asci_pct", "sensitivity_mean", "Diameter_mm", "Displacement_mm"]
    # Only use columns that exist
    cols = [c for c in cols if c in final_df.columns]
    final_df = final_df[cols]

    # Save
    final_df.to_csv(OUTPUT_FILE, index=False)
    
    print("\n" + "="*60)
    print(f"      TOP 5 CONFIGURATIONS (Sorted by Joint Index)")
    print("="*60)
    print(final_df.head(5).to_string(index=False))
    print("="*60)
    print(f"\nFull results saved to:\n{OUTPUT_FILE}")

if __name__ == "__main__":
    main()