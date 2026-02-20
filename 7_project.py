#!/usr/bin/env python3
import numpy as np
import torch
import os
import h5py
import argparse
from rich.progress import Progress, TimeElapsedColumn, BarColumn, TextColumn, MofNCompleteColumn

def get_flist(input_file: str) -> list:
    with open(input_file, "r") as f:
        flist = f.readlines()
        return [x.strip() for x in flist]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flist", required=True, help="Text/CSV file containing one PPDF HDF5 path per line")
    ap.add_argument("--phantom", required=True, help="Phantom .pt path (expects dict with key 'Phantom tensor')")
    ap.add_argument("--out", required=True, help="Output .npy filename")
    ap.add_argument("--sfov", type=int, default=280*280)
    ap.add_argument("--sproj", type=int, default=1366)
    args = ap.parse_args()

    device = torch.device("cpu")

    flist = get_flist(args.flist)

    phantom_data = torch.load(args.phantom)
    phantom_tensor = phantom_data["Phantom tensor"]
    phantom_flat = phantom_tensor.view(-1)

    all_projs = []

    progress = Progress(
        TextColumn("[bold blue]{task.description}", justify="right"),
        BarColumn(bar_width=None),
        "[progress.percentage]{task.percentage:>3.0f}%",
        MofNCompleteColumn(),
        TimeElapsedColumn(),
    )

    with progress:
        task = progress.add_task("[green]Projecting...", total=len(flist))
        for fname in flist:
            with h5py.File(fname, "r") as h5f:
                matrix_chunk = torch.tensor(h5f["ppdfs"][:]).view(1, args.sproj, args.sfov)

                proj_chunk = torch.matmul(matrix_chunk, phantom_flat)
                all_projs.append(proj_chunk)

            progress.update(task, advance=1)

    final_projs = torch.cat(all_projs, dim=0)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.save(args.out, final_projs.numpy())

    print("\nProjection complete!")
    print(f"Final projection shape: {final_projs.shape}")
    print(f"Saved projections to: {args.out}")

if __name__ == "__main__":
    main()
