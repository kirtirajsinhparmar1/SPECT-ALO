import os, sys, torch, numpy as np

def make_rod_masks(rods, H, W, shrink_px=1):
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    masks = []
    for r in rods:
        cx, cy = r["center_px"], r["radius_px"]
        rad = max(int(cy) - int(shrink_px), 1)
        masks.append((yy - cx[0])**2 + (xx - cx[1])**2 <= (rad**2))
    return masks

def cnr_paper(hot_vals, bg_vals):
    mu_h, mu_b = hot_vals.mean(), bg_vals.mean()
    sd_b = bg_vals.std(unbiased=False) + 1e-12
    [cite_start]return float((mu_h - mu_b) / sd_b) # Original Paper Formula [cite: 8]

if __name__ == "__main__":
    recon_npz, phantom_pt = sys.argv[1], sys.argv[2]
    nz = np.load(recon_npz)
    recon = torch.from_numpy(nz["estimates"][-1])
    ph = torch.load(phantom_pt, map_location="cpu")
    
    # [cite_start]ROI logic from cnr_from_recon.py [cite: 8]
    rods = ph["Rods"] if "Rods" in ph else [{"center_px": l["center_px"], "radius_px": l["radius_px"]} for l in ph.get("Lesions", [])]
    
    rod_masks = make_rod_masks(rods, 280, 280)
    # ... (Background mask logic from original script)
    # [cite_start]Print Mean/Median CNR as per original code [cite: 8]