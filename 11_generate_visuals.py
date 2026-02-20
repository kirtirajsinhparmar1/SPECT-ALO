#!/usr/bin/env python3
import os
import glob
import argparse
import h5py
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
#python 11_generate_visuals.py --make_recon_visuals
# -------------------------------
# Helpers
# -------------------------------

def ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p

def read_header_and_data(h5_path: str, dset: str = "beam_properties"):
    with h5py.File(h5_path, "r") as f:
        header_raw = f[dset].attrs["Header"]
        header = [h.decode("utf-8") if isinstance(h, (bytes, np.bytes_)) else h for h in header_raw]
        data = f[dset][:]
    return header, data

def infer_ppdf_dir_from_flist(flist_path: str):
    if not os.path.exists(flist_path):
        return None
    with open(flist_path, "r") as f:
        lines = [x.strip() for x in f.readlines() if x.strip()]
    if not lines:
        return None
    return os.path.dirname(lines[0])

def infer_num_layouts_from_pattern(work_dir: str, pattern: str) -> int:
    files = sorted(glob.glob(os.path.join(work_dir, pattern)))
    return len(files)

def list_config_dirs(results_root: str):
    # config dirs are immediate children of results/, e.g. results/d3.0_disp20.0
    cand = sorted([p for p in glob.glob(os.path.join(results_root, "*")) if os.path.isdir(p)])
    good = []
    for d in cand:
        # heuristic: has at least one of these
        if (glob.glob(os.path.join(d, "asci_histogram_*.hdf5")) or
            os.path.exists(os.path.join(d, "flist.txt")) or
            glob.glob(os.path.join(d, "scanner_layouts_step0x0_layout_*_3x3_subvoxels.hdf5"))):
            good.append(d)
    return good if good else cand

# -------------------------------
# Plot 1: ASCI map (original asci_plot_generation.py)
# -------------------------------

def plot_asci_map(
    work_dir: str,
    out_dir: str,
    num_layouts: int = 15,
    n_bins: int = 360,
    fov_side_mm: float = 10.0
):
    asci_hist = torch.zeros(280 * 280, n_bins, dtype=torch.int32)

    for idx in range(num_layouts):
        fn = os.path.join(work_dir, f"asci_histogram_{idx:03d}.hdf5")
        if not os.path.exists(fn):
            continue
        with h5py.File(fn, "r") as f:
            asci_hist += torch.from_numpy(f["asci_histogram"][...])

    asci_map = torch.count_nonzero(asci_hist, dim=1) / n_bins  # 0-1

    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    im = ax.imshow(
        asci_map.view(280, 280).T,
        extent=(-fov_side_mm / 2, fov_side_mm / 2, -fov_side_mm / 2, fov_side_mm / 2),
        origin="lower",
        cmap="viridis",
    )
    cbar = fig.colorbar(im, ax=ax, label="ASCI")
    cbar.formatter = PercentFormatter(xmax=1.0, decimals=1)
    cbar.update_ticks()

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title(f"max {asci_map.max():.2%}, min {asci_map.min():.2%}")

    out_path = os.path.join(out_dir, "asci_map.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

# -------------------------------
# Recon visuals (original-style)
# -------------------------------

def generate_recon_visuals_original_style(work_dir: str, save_every: int = 5):
    """
    Replicates the original recon visualization script behavior, but uses work_dir:
      - loads work_dir/recon.npz
      - saves into work_dir/plots/recon_outputs/
        * final_reconstructions18.png
        * comparison_reconstruction18.png
        * reconstruction_progress.gif

    save_every: the iteration stride used when saving frames in MLEM (default 5).
               used ONLY for labeling titles.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import os

    npz_file_path = os.path.join(work_dir, "recon.npz")
    output_dir = os.path.join(work_dir, "plots", "recon_outputs")
    os.makedirs(output_dir, exist_ok=True)
    print(f"[Recon visuals] Will save output images to: {output_dir}")

    try:
        data = np.load(npz_file_path)
    except FileNotFoundError:
        print(f"[Recon visuals] ERROR: recon.npz not found at {npz_file_path}")
        print("[Recon visuals] Skipping recon plots.")
        return

    print(f"[Recon visuals] Keys found in the .npz file: {data.files}")
    if "estimates" not in data.files:
        print("[Recon visuals] ERROR: 'estimates' key not found in recon.npz. Skipping recon plots.")
        return

    reconstructions = data["estimates"]
    print(f"[Recon visuals] Shape of reconstructions array: {reconstructions.shape}")

    if reconstructions.ndim != 3 or reconstructions.shape[0] == 0:
        print("[Recon visuals] ERROR: reconstructions array is empty or has wrong shape. Skipping.")
        return

    # --- Final reconstructed image ---
    final_recon = reconstructions[-1]
    plt.figure(figsize=(8, 8))
    plt.imshow(final_recon, cmap="gray_r")
    plt.colorbar(label="Image Intensity")
    plt.title("Final Reconstructed Image")
    plt.xlabel("Pixel")
    plt.ylabel("Pixel")

    final_image_path = os.path.join(output_dir, "final_reconstructions18.png")
    plt.savefig(final_image_path, dpi=300, bbox_inches="tight")
    print(f"[Recon visuals] Saved final reconstruction to: {final_image_path}")
    plt.close()

    # --- First / middle / last comparison ---
    num_saved_estimates = reconstructions.shape[0]
    indices_to_show = [0, num_saved_estimates // 2, -1]
    iteration_numbers = [idx * save_every for idx in indices_to_show]

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle("Reconstruction Progress", fontsize=16)

    for i, (ax, idx) in enumerate(zip(axes, indices_to_show)):
        ax.imshow(reconstructions[idx], cmap="gray_r")
        ax.set_title(f"After ~Iteration {iteration_numbers[i]}")
        ax.set_xlabel("Pixel")
        ax.set_ylabel("Pixel")

    comparison_image_path = os.path.join(output_dir, "comparison_reconstruction18.png")
    plt.savefig(comparison_image_path, dpi=300, bbox_inches="tight")
    print(f"[Recon visuals] Saved comparison image to: {comparison_image_path}")
    plt.close(fig)

    # --- Animated GIF ---
    print("[Recon visuals] Attempting to create an animation...")
    try:
        from matplotlib.animation import FuncAnimation

        fig_anim, ax_anim = plt.subplots(figsize=(7, 7))
        plt.close(fig_anim)

        im = ax_anim.imshow(reconstructions[0], cmap="gray_r", animated=True)
        ax_anim.set_xlabel("Pixel")
        ax_anim.set_ylabel("Pixel")
        fig_anim.colorbar(im, ax=ax_anim, label="Image Intensity")

        def update(frame):
            image_data = reconstructions[frame]
            im.set_array(image_data)
            # keep original behavior: dynamic scaling each frame
            im.set_clim(vmin=image_data.min(), vmax=image_data.max())
            ax_anim.set_title(f"Reconstruction after ~Iteration {frame * save_every}")
            return (im,)

        ani = FuncAnimation(
            fig=fig_anim,
            func=update,
            frames=len(reconstructions),
            interval=100,
            blit=True,
        )

        gif_path = os.path.join(output_dir, "reconstruction_progress.gif")
        ani.save(gif_path, writer="pillow", fps=10)
        print(f"[Recon visuals] Successfully saved animation to: {gif_path}")

    except ImportError:
        print("[Recon visuals] Could not import FuncAnimation / pillow writer. Skipping animation.")
        print("[Recon visuals] If needed: pip install Pillow")
    except Exception as e:
        print(f"[Recon visuals] An error occurred during animation creation: {e}")

# -------------------------------
# Plot 2: Sensitivity map + histogram (original plot_sensitivity_map.py)
# -------------------------------

def load_ppdfs_for_layout(ppdf_dir: str, layout_idx: int, n_xtals_to_load: int = -1):
    ppdf_filename = os.path.join(ppdf_dir, f"scanner_layouts_step0x0_layout_{layout_idx:03d}_3x3_subvoxels.hdf5")
    if not os.path.exists(ppdf_filename):
        return None
    with h5py.File(ppdf_filename, "r") as f:
        return f["ppdfs"][:n_xtals_to_load] if n_xtals_to_load != -1 else f["ppdfs"][:]

def plot_sensitivity_map_and_hist(
    ppdf_dir: str,
    out_dir: str,
    num_layouts: int = 15,
    mm_per_pixel: float = 0.25,
    n_xtals_to_sum: int = -1
):
    FOV_PIXELS_X, FOV_PIXELS_Y = 280, 280

    aggregated_ppdfs = None
    successful_loads = 0

    for idx in range(num_layouts):
        ppdfs_for_layout = load_ppdfs_for_layout(ppdf_dir, idx, n_xtals_to_sum)
        if ppdfs_for_layout is None:
            continue

        if aggregated_ppdfs is None:
            aggregated_ppdfs = ppdfs_for_layout.astype(np.float32)
        else:
            aggregated_ppdfs += ppdfs_for_layout

        successful_loads += 1

    if aggregated_ppdfs is None or successful_loads == 0:
        return

    sensitivity_map_1d = np.sum(aggregated_ppdfs, axis=0) / successful_loads
    sensitivity_map_2d = sensitivity_map_1d.reshape((FOV_PIXELS_Y, FOV_PIXELS_X))

    extent = [
        -(mm_per_pixel * FOV_PIXELS_X / 2), (mm_per_pixel * FOV_PIXELS_X / 2),
        -(mm_per_pixel * FOV_PIXELS_Y / 2), (mm_per_pixel * FOV_PIXELS_Y / 2),
    ]

    layouts_str_fname = f"aggregated_{successful_loads}layouts_normalized"
    layouts_str_title = f"Normalized Sensitivity Map ({successful_loads} Layouts)"

    plt.figure(figsize=(8, 7))
    plt.imshow(sensitivity_map_2d, cmap="viridis", origin="lower", extent=extent)
    plt.colorbar(label="Average Sensitivity (Normalized)")
    plt.title(layouts_str_title)
    plt.xlabel("X (mm)")
    plt.ylabel("Y (mm)")
    plt.axhline(0, color="white", linestyle=":", lw=0.5)
    plt.axvline(0, color="white", linestyle=":", lw=0.5)
    plt.tight_layout()

    map_filename = os.path.join(out_dir, f"sensitivity_map_{layouts_str_fname}.png")
    plt.savefig(map_filename, dpi=300)
    plt.close()

    fov_values = sensitivity_map_2d[sensitivity_map_2d > 0].flatten()
    if fov_values.size == 0:
        return

    plt.figure(figsize=(10, 6))
    plt.hist(fov_values, bins=100, color="royalblue", alpha=0.75)
    plt.title(f"Histogram of Sensitivity Values - {layouts_str_title}")
    plt.xlabel("Sensitivity")
    plt.ylabel("Number of Pixels (Frequency)")
    plt.grid(True, linestyle="--", alpha=0.6)

    mean_sensitivity = np.mean(fov_values)
    plt.axvline(mean_sensitivity, color="red", linestyle="dashed", linewidth=2, label=f"Mean: {mean_sensitivity:.4f}")
    plt.legend()
    plt.tight_layout()

    hist_filename = os.path.join(out_dir, f"sensitivity_histogram_{layouts_str_fname}.png")
    plt.savefig(hist_filename, dpi=300)
    plt.close()

# -------------------------------
# Plot 3: Cumulative beam width histogram (original check_cumulative_beam_widths.py)
# -------------------------------

def plot_cumulative_beam_widths(work_dir: str, out_dir: str):
    property_files = sorted(glob.glob(os.path.join(work_dir, "beams_properties_configuration_*.hdf5")))
    if not property_files:
        return

    all_fwhm_values = []
    total_beams_read = 0

    for file_path in property_files:
        try:
            header, data = read_header_and_data(file_path, dset="beam_properties")
            if "FWHM (mm)" not in header:
                continue
            col_index = header.index("FWHM (mm)")
            fwhm_raw = data[:, col_index]
            total_beams_read += len(fwhm_raw)
            valid = fwhm_raw[~np.isnan(fwhm_raw)]
            all_fwhm_values.extend(valid.tolist())
        except Exception:
            pass

    cumulative_fwhm = np.array(all_fwhm_values, dtype=np.float32)
    if len(cumulative_fwhm) == 0:
        return

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.hist(cumulative_fwhm, bins=50, color="#4c72b0", alpha=0.9, label=f"{len(cumulative_fwhm)} total beams")

    mean_v = cumulative_fwhm.mean()
    med_v = np.median(cumulative_fwhm)

    ax.axvline(mean_v, color="#d62728", ls="--", lw=2, label=f"Mean: {mean_v:.2f} mm")
    ax.axvline(med_v,  color="#2ca02c", ls=":",  lw=2, label=f"Median: {med_v:.2f} mm")

    ax.legend()
    ax.set_xlabel("Beam FWHM (mm)")
    ax.set_ylabel("Number of Beams")
    ax.set_title(f"Cumulative Beam Width Distribution ({len(property_files)} Rotations)")
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    out_path = os.path.join(out_dir, "cumulative_beam_width_histogram.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

# -------------------------------
# Plot 4: Beam multiplexing (original check_beam_multiplexing.py logic)
# -------------------------------

def plot_beam_multiplexing(work_dir: str, out_dir: str, layout_idx: int = 0):
    props = os.path.join(work_dir, f"beams_properties_configuration_{layout_idx:03d}.hdf5")
    masks = os.path.join(work_dir, f"beams_masks_configuration_{layout_idx:03d}.hdf5")
    if not os.path.exists(props) or not os.path.exists(masks):
        return

    header, data = read_header_and_data(props, dset="beam_properties")
    if "FWHM (mm)" not in header or "detector unit id" not in header:
        return

    fwhm_raw = data[:, header.index("FWHM (mm)")]
    valid_mask = ~np.isnan(fwhm_raw)
    fwhm = fwhm_raw[valid_mask]

    fig1, ax1 = plt.subplots(figsize=(7, 4), layout="constrained")
    if len(fwhm) > 0:
        ax1.hist(fwhm, bins=200, color="#4c72b0", alpha=0.85)
        mean_v, med_v = float(np.mean(fwhm)), float(np.median(fwhm))
        ax1.axvline(mean_v, color="red",   ls="--", lw=1.5, label=f"Mean {mean_v:.2f} mm")
        ax1.axvline(med_v,  color="green", ls=":",  lw=1.5, label=f"Median {med_v:.2f} mm")
        ax1.legend()
    else:
        ax1.text(0.5, 0.5, "No valid FWHM data to plot", ha="center", va="center")

    ax1.set_xlabel("Beam FWHM (mm)")
    ax1.set_ylabel("Number of beams")
    ax1.set_title("Distribution of Beam Widths (all valid beams)")
    out1 = os.path.join(out_dir, "beam_width_histogram.png")
    fig1.savefig(out1, dpi=300)
    plt.close(fig1)

    with h5py.File(masks, "r") as f:
        masks_arr = torch.from_numpy(f["beam_mask"][:])

    counts = torch.tensor([(row.unique().numel() - 1) for row in masks_arr])

    if counts.numel() > 0 and counts.max() > 0:
        max_k = int(counts.max().item())
        det_per_k = torch.bincount(counts, minlength=max_k + 1)[1:]
        ks = np.arange(1, max_k + 1)

        fig2, ax2 = plt.subplots(figsize=(6, 4), layout="constrained")
        bars = ax2.bar(ks, det_per_k.numpy(), color="#55a868", alpha=0.9)
        for bar, val in zip(bars, det_per_k.tolist()):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                str(val),
                ha="center",
                va="bottom",
                fontsize=9
            )

        ax2.set_xlabel("Number of beams per detector (k)")
        ax2.set_ylabel("Number of detectors")
        ax2.set_title("Beam Multiplicity Distribution")
        ax2.set_xticks(ks if max_k < 10 else np.arange(1, max_k + 1, 2))

        out2 = os.path.join(out_dir, "detector_beam_counts.png")
        fig2.savefig(out2, dpi=300)
        plt.close(fig2)

# -------------------------------
# Runner for one config
# -------------------------------

def run_for_one_config(
    work_dir: str,
    conf_name: str,
    num_layouts: int,
    n_bins: int,
    fov_side_mm: float,
    mm_per_pixel: float,
    layout_for_multiplexing: int,
    make_recon_visuals: bool,
    recon_save_every: int
):
    plots_dir = ensure_dir(os.path.join(work_dir, "plots"))

    flist_path = os.path.join(work_dir, "flist.txt")
    ppdf_dir = infer_ppdf_dir_from_flist(flist_path)
    if ppdf_dir is None:
        # fallback
        ppdf_dir = work_dir

    detected_asci = infer_num_layouts_from_pattern(work_dir, "asci_histogram_*.hdf5")
    if detected_asci > 0:
        num_layouts = min(num_layouts, detected_asci)

    print(f"\n[CONFIG] {conf_name}")
    print(f"  work_dir: {work_dir}")
    print(f"  ppdf_dir: {ppdf_dir}")
    print(f"  plots:    {plots_dir}")
    print(f"  layouts:  {num_layouts}")

    plot_asci_map(work_dir, plots_dir, num_layouts=num_layouts, n_bins=n_bins, fov_side_mm=fov_side_mm)
    plot_sensitivity_map_and_hist(ppdf_dir, plots_dir, num_layouts=num_layouts, mm_per_pixel=mm_per_pixel, n_xtals_to_sum=-1)
    plot_cumulative_beam_widths(work_dir, plots_dir)
    plot_beam_multiplexing(work_dir, plots_dir, layout_idx=layout_for_multiplexing)

    if make_recon_visuals:
        generate_recon_visuals_original_style(work_dir, save_every=recon_save_every)

    print(f"[DONE] Plots written to {plots_dir}")

# -------------------------------
# Main (batch or single)
# -------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default=None, help="If set: run for this one config directory.")
    ap.add_argument("--results_root", default="/vscratch/grp-rutaoyao/Kirtiraj/ALO/results",
                    help="If --work_dir not set: search configs under this folder.")
    ap.add_argument("--num_layouts", type=int, default=15)
    ap.add_argument("--n_bins", type=int, default=360)
    ap.add_argument("--fov_side_mm", type=float, default=10.0)
    ap.add_argument("--mm_per_pixel", type=float, default=0.25)
    ap.add_argument("--layout_for_multiplexing", type=int, default=0)

    # Recon visuals controls
    ap.add_argument("--make_recon_visuals", action="store_true",
                    help="If set, generate recon PNGs + GIF from recon.npz (if present).")
    ap.add_argument("--recon_save_every", type=int, default=5,
                    help="Stride used when saving recon frames in MLEM (for labeling only). Default=5.")

    args = ap.parse_args()

    if args.work_dir is not None:
        conf_name = os.path.basename(os.path.normpath(args.work_dir))
        run_for_one_config(
            args.work_dir, conf_name, args.num_layouts, args.n_bins, args.fov_side_mm,
            args.mm_per_pixel, args.layout_for_multiplexing, args.make_recon_visuals, args.recon_save_every
        )
        return

    results_root = args.results_root
    configs = list_config_dirs(results_root)
    if not configs:
        print(f"[ERROR] No config folders found under: {results_root}")
        return

    print(f"[BATCH] Found {len(configs)} config folders under {results_root}")
    for d in configs:
        conf_name = os.path.basename(os.path.normpath(d))
        run_for_one_config(
            d, conf_name, args.num_layouts, args.n_bins, args.fov_side_mm,
            args.mm_per_pixel, args.layout_for_multiplexing, args.make_recon_visuals, args.recon_save_every
        )

if __name__ == "__main__":
    main()
