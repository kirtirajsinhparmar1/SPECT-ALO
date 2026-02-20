import torch
import h5py
import os
import sys
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout_idx", type=int, required=True)
    parser.add_argument("--work_dir", type=str, required=True)
    args = parser.parse_args()

    n_bins = 360
    angular_bin_boundaries = torch.arange(n_bins + 1) / 180 * torch.pi
    
    # [cite_start]Logic from arg_analyze_extracted_properties.py [cite: 1]
    beams_properties_hdf5_filename = f"beams_properties_configuration_{args.layout_idx:03d}.hdf5"
    with h5py.File(os.path.join(args.work_dir, beams_properties_hdf5_filename), "r") as f:
        layout_beams_properties = torch.from_numpy(f["beam_properties"][:])

    beams_masks_hdf5_filename = f"beams_masks_configuration_{args.layout_idx:03d}.hdf5"
    with h5py.File(os.path.join(args.work_dir, beams_masks_hdf5_filename), "r") as beams_masks_hdf5:
        beams_masks = torch.from_numpy(beams_masks_hdf5["beam_mask"][:])

    digitized_angles = torch.bucketize(layout_beams_properties[:, 3], angular_bin_boundaries, right=False)
    layout_beams_properties = torch.cat((layout_beams_properties, (digitized_angles - 1).unsqueeze(1).float()), dim=1)
    
    layout_beams_properties_filtered = layout_beams_properties[torch.isnan(layout_beams_properties[:, 3]) == False]

    if layout_beams_properties_filtered[:, 7].numel() > 0:
        beams_sensitivity_max = layout_beams_properties_filtered[:, 7].max()
        layout_beams_properties_filtered = layout_beams_properties_filtered[layout_beams_properties_filtered[:, 7] > beams_sensitivity_max * 0.01]

    asci_histogram = torch.zeros((280 * 280, n_bins), dtype=torch.int32)

    for beam_props in layout_beams_properties_filtered:
        detector_idx, beam_idx, angle_bin_idx = int(beam_props[1]), int(beam_props[2]), int(beam_props[-1])
        if 0 <= angle_bin_idx < n_bins:
            asci_histogram[beams_masks[detector_idx] == beam_idx, angle_bin_idx] += 1

    out_path = os.path.join(args.work_dir, f"asci_histogram_{args.layout_idx:03d}.hdf5")
    with h5py.File(out_path, "w") as f:
        f.create_dataset("asci_histogram", data=asci_histogram.numpy())