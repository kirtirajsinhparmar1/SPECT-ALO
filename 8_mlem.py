#!/usr/bin/env python3
import numpy as np
import time
import torch
import os
import h5py
import argparse
from rich.progress import Progress, TimeElapsedColumn, BarColumn, TextColumn, MofNCompleteColumn

CACHE_DATA = True

def get_flist(input_file: str) -> list:
    with open(input_file, "r") as f:
        return [x.strip() for x in f.readlines()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flist", required=True)
    ap.add_argument("--projs", required=True)
    ap.add_argument("--out", required=True, help="Output .npz file")
    ap.add_argument("--img_dim", type=int, default=280)
    ap.add_argument("--sproj", type=int, default=1366)
    ap.add_argument("--n_iter", type=int, default=150)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--cache", type=int, default=1, help="1 enables caching, 0 disables")
    args = ap.parse_args()

    global CACHE_DATA
    CACHE_DATA = bool(args.cache)

    IMG_DIM = args.img_dim
    SFOV = IMG_DIM * IMG_DIM
    SPROJ = args.sproj
    N_ITERATIONS = args.n_iter
    CONVERGENCE_TOLERANCE = args.tol

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if CACHE_DATA:
        print("WARNING: Data Caching Enabled. Ensure you have ~32GB RAM available.")

    print("Loading file list and projection data...")
    flist = get_flist(args.flist)
    pdata_full = torch.from_numpy(np.load(args.projs)).to(device)

    estimate = torch.ones(SFOV, device=device, dtype=torch.float32)
    sensitivity_map = torch.zeros(SFOV, device=device, dtype=torch.float32)
    cached_matrices = []

    print("Pre-calculating sensitivity map and caching data...")
    with torch.no_grad():
        for i, fname in enumerate(flist):
            with h5py.File(fname, "r") as h5f:
                data_numpy = h5f["ppdfs"][:]

            if CACHE_DATA:
                m_chunk_cpu = torch.from_numpy(data_numpy).view(1, SPROJ, SFOV)
                cached_matrices.append(m_chunk_cpu)
                m_chunk = m_chunk_cpu.to(device)
            else:
                m_chunk = torch.from_numpy(data_numpy).view(1, SPROJ, SFOV).to(device)

            sensitivity_map += torch.sum(m_chunk, dim=1).squeeze()

            if not CACHE_DATA:
                del m_chunk
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            print(f"  Processed {i+1}/{len(flist)} files for setup.")

    sensitivity_map[sensitivity_map == 0] = 1.0

    estimates_history = []
    times_history = []

    progress = Progress(
        TextColumn("[bold blue]{task.description}", justify="right"),
        BarColumn(), "[progress.percentage]{task.percentage:>3.0f}%",
        MofNCompleteColumn(), TimeElapsedColumn(),
    )

    print("\nStarting Iterations...")
    with progress, torch.no_grad():
        main_task = progress.add_task("[green]MLEM Iterations", total=N_ITERATIONS)

        for it in range(N_ITERATIONS):
            iteration_start_time = time.time()
            estimate_prev = estimate.clone()

            back_projection = torch.zeros(SFOV, device=device, dtype=torch.float32)

            for i in range(len(flist)):
                if CACHE_DATA:
                    m_chunk = cached_matrices[i].to(device)
                else:
                    with h5py.File(flist[i], "r") as h5f:
                        m_chunk = torch.from_numpy(h5f["ppdfs"][:]).view(1, SPROJ, SFOV).to(device)

                p_chunk = pdata_full[i]

                y_chunk = torch.matmul(m_chunk, estimate)
                y_chunk[y_chunk == 0] = 1.0
                r_chunk = p_chunk.view(1, -1) / y_chunk

                r_chunk_vec = r_chunk.unsqueeze(-1)
                bp_chunk = torch.matmul(m_chunk.transpose(1, 2), r_chunk_vec)
                back_projection += bp_chunk.squeeze()

                if not CACHE_DATA:
                    del m_chunk

            estimate = estimate * (back_projection / sensitivity_map)

            iteration_time = time.time() - iteration_start_time
            times_history.append(iteration_time)

            if it % 5 == 0:
                estimates_history.append(estimate.view(IMG_DIM, IMG_DIM).cpu().numpy())

            diff = torch.norm(estimate - estimate_prev) / torch.norm(estimate_prev)

            if diff < CONVERGENCE_TOLERANCE:
                print(f"\nConvergence reached at iter {it+1}. Stopping.")
                progress.update(main_task, completed=N_ITERATIONS)
                break

            progress.update(main_task, advance=1, description=f"[green]MLEM (diff: {diff:.2e})")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, estimates=np.array(estimates_history), times=np.array(times_history))
    print(f"\nResults saved to: {args.out}")

if __name__ == "__main__":
    main()
