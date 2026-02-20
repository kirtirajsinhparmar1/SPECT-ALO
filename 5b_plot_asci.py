#!/usr/bin/env python3
import os
import h5py
import torch
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="Folder containing asci_histogram_XXX.hdf5")
    ap.add_argument("--out_dir", required=True, help="Where to save asci_map.png")
    ap.add_argument("--num_layouts", type=int, default=15, help="Number of layouts to sum")
    ap.add_argument("--n_bins", type=int, default=360)
    ap.add_argument("--fov_side_mm", type=float, default=10.0)  # matches original FOV_SIDE
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    asci_hist = torch.zeros(280 * 280, args.n_bins, dtype=torch.int32)

    for idx in range(args.num_layouts):
        path = os.path.join(args.input_dir, f"asci_histogram_{idx:03d}.hdf5")
        with h5py.File(path, "r") as f:
            asci_hist += torch.from_numpy(f["asci_histogram"][...])

    asci_map = torch.count_nonzero(asci_hist, dim=1) / args.n_bins  # 0-1

    # ---- plot (WORD-FOR-WORD logic) ----
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")

    im = ax.imshow(
        asci_map.view(280, 280).T,
        extent=(-args.fov_side_mm / 2, args.fov_side_mm / 2, -args.fov_side_mm / 2, args.fov_side_mm / 2),
        origin="lower",
        cmap="viridis",
    )
    cbar = fig.colorbar(im, ax=ax, label="ASCI")
    cbar.formatter = PercentFormatter(xmax=1.0, decimals=1)
    cbar.update_ticks()

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title(f"max {asci_map.max():.2%}, min {asci_map.min():.2%}")

    fig.savefig(os.path.join(args.out_dir, "asci_map.png"), dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    main()
