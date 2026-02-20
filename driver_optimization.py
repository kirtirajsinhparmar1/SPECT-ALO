import os
import subprocess
import numpy as np

# --- 1. SETTINGS ---
# The 25 Configurations (5x5 Grid)

DIAMETERS = [1.0,2.0,3.0,4.0,5.0] 
DISPLACEMENTS = [0.0,10.0,20.0,30.0,40.0]

# --- 2. PATHS ---
# Code is here
CODE_DIR = "/vscratch/grp-rutaoyao/Kirtiraj/ALO"

# Results will go here
BASE_WORK_DIR = "/vscratch/grp-rutaoyao/Kirtiraj/ALO/results"

# Phantom is here (Adjust if your 'recon' folder is named differently)
#PHANTOM_PATH = "/vscratch/grp-rutaoyao/Kirtiraj/recon/hot_rods_phantom_70.0_mm_x_70.0_mm.pt"
PHANTOM_PATH = "/vscratch/grp-rutaoyao/Kirtiraj/SURC/recon/hot_rods_phantom_70.0_mm_x_70.0_mm.pt"

def main():
    # Create the results directory
    os.makedirs(BASE_WORK_DIR, exist_ok=True)
    manifest_path = os.path.join(BASE_WORK_DIR, "experiment_manifest.csv")
    
    print(f"--- Initializing Campaign ---")
    print(f"Code Dir:    {CODE_DIR}")
    print(f"Results Dir: {BASE_WORK_DIR}")
    
    configs = []
    config_idx = 0
    
    # Open the manifest file to write the job list
    with open(manifest_path, "w") as f:
        f.write("idx,config_name,diam,disp,work_dir\n")
        
        for diam in DIAMETERS:
            for disp in DISPLACEMENTS:
                config_name = f"d{diam:.1f}_disp{disp:.1f}"
                work_dir = os.path.join(BASE_WORK_DIR, config_name)
                os.makedirs(work_dir, exist_ok=True)
                
                print(f"[{config_idx}] Generating Geometry: {config_name}")
                
                # Run Step 1: Generate Geometry
                cmd = [
                    "python", os.path.join(CODE_DIR, "1_generate_geometry.py"),
                    "--diam", str(diam),
                    "--disp", str(disp),
                    "--out_dir", work_dir
                ]
                subprocess.run(cmd, check=True)
                
                # Add to manifest
                f.write(f"{config_idx},{config_name},{diam},{disp},{work_dir}\n")
                configs.append(config_idx)
                config_idx += 1

    print(f"\nManifest created with {len(configs)} configurations.")
    
    # --- Submit the Job Array ---
    slurm_script = os.path.join(CODE_DIR, "run_config_pipeline.sh")
    
    # Pass variables to Slurm
    env_vars = f"ALL,MANIFEST={manifest_path},CODE_DIR={CODE_DIR},PHANTOM={PHANTOM_PATH}"
    
    print(f"Submitting Slurm Job Array (0-{len(configs)-1})...")
    subprocess.run([
        "sbatch", 
        f"--array=0-{len(configs)-1}", 
        "--export", env_vars,
        slurm_script
    ])

if __name__ == "__main__":
    main()