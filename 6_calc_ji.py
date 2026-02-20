import argparse
import os
import h5py
import numpy as np
import pandas as pd
import torch

# --- CONSTANTS ---
NUM_LAYOUTS = 15
TOTAL_ASCI_BINS = (280 * 280) * 360
ASCI_TARGET = 100.0  # % coverage
EPS = 1e-12

def compute_sensitivity_total(ppdf_path):
    """
    Computes total sensitivity by summing PPDFs across all 15 layouts.
    Same logic as your plotting scripts.
    """
    aggregated_ppdfs = None
    successful = 0

    for idx in range(NUM_LAYOUTS):
        l_str = f"{idx:03d}"
        ppdf_file = os.path.join(ppdf_path, f"scanner_layouts_step0x0_layout_{l_str}_3x3_subvoxels.hdf5")
        
        if not os.path.exists(ppdf_file):
            continue

        with h5py.File(ppdf_file, "r") as f:
            ppdfs = f["ppdfs"][:] # Load dense matrix

        if aggregated_ppdfs is None:
            aggregated_ppdfs = ppdfs
        else:
            aggregated_ppdfs += ppdfs
        successful += 1

    if aggregated_ppdfs is None:
        return np.nan, np.nan

    # Sum over crystals (axis 0) to get sensitivity per pixel
    per_pixel_sum = np.sum(aggregated_ppdfs, axis=0)
    sensitivity_total = float(np.mean(per_pixel_sum))
    sensitivity_mean = sensitivity_total / successful if successful > 0 else 0
    
    return sensitivity_total, sensitivity_mean

def get_multi_layout_metrics(work_dir):
    """
    Aggregates FWHM, ASCI, and Sensitivity to compute JI.
    """
    # 1. Sensitivity
    sens_total, sens_mean = compute_sensitivity_total(work_dir)

    # 2. FWHM & ASCI
    all_fwhm_values = []
    combined_asci_hist = None

    for i in range(NUM_LAYOUTS):
        l_str = f"{i:03d}"
        prop_file = os.path.join(work_dir, f"beams_properties_configuration_{l_str}.hdf5")
        asci_file = os.path.join(work_dir, f"asci_histogram_{l_str}.hdf5")

        # FWHM
        if os.path.exists(prop_file):
            with h5py.File(prop_file, "r") as f:
                # Column 4 is usually FWHM in your extraction script
                # layout_beams_properties: [layout, det, beam, angle, width, size, rel_sens, abs_sens]
                data = f["beam_properties"][:]
                if data.shape[0] > 0:
                    fwhm_data = data[:, 4] 
                    all_fwhm_values.extend(fwhm_data[~np.isnan(fwhm_data)].tolist())

        # ASCI Histogram
        if os.path.exists(asci_file):
            with h5py.File(asci_file, "r") as f:
                hist = f["asci_histogram"][:]
                if combined_asci_hist is None:
                    combined_asci_hist = hist.astype(np.int64)
                else:
                    combined_asci_hist += hist

    # 3. Calculate Averages
    avg_fwhm = np.mean(all_fwhm_values) if all_fwhm_values else np.nan
    
    if combined_asci_hist is not None:
        asci_total_counts = np.count_nonzero(combined_asci_hist)
        asci_pct = (asci_total_counts / TOTAL_ASCI_BINS) * 100.0
    else:
        asci_pct = np.nan

    # 4. Joint Index Formula
    # JI = (Sensitivity * ASCI) / (FWHM^2)
    j_phys = np.nan
    if not np.isnan(avg_fwhm) and avg_fwhm > 0 and not np.isnan(asci_pct):
        # Using Sensitivity Mean per layout to keep scale reasonable, 
        # or Total if that's what the paper implies. Usually Total.
        # Adjusted formula based on your jphys_v2.py:
        j_phys = ((sens_mean / (avg_fwhm**2)) * asci_pct) / 100.0

    return {
        "fwhm_mean": avg_fwhm,
        "sensitivity_total": sens_total,
        "sensitivity_mean": sens_mean,
        "asci_pct": asci_pct,
        "JI": j_phys
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", type=str, required=True)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--conf_name", type=str, default="Config")
    args = parser.parse_args()

    results = get_multi_layout_metrics(args.work_dir)
    results["config"] = args.conf_name
    
    # Save to CSV
    df = pd.DataFrame([results])
    df.to_csv(args.out_csv, index=False)
    
    print(f"JI Metrics: FWHM={results['fwhm_mean']:.2f}, ASCI={results['asci_pct']:.1f}%, JI={results['JI']:.4e}")