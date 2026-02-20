#!/bin/bash
#SBATCH --job-name=SPECT_Pipeline
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/vscratch/grp-rutaoyao/Kirtiraj/ALO/results/logs/job_%a.out
#SBATCH --error=/vscratch/grp-rutaoyao/Kirtiraj/ALO/results/logs/job_%a.err

# ------------------------------------------------------------
# Safety: fail fast if anything errors (prevents false "COMPLETE")
# ------------------------------------------------------------
set -euo pipefail

# --- 1. ENVIRONMENT SETUP ---
module load intel gcccore/11.2.0 hdf5/1.14.1
source /user/kmparmar/venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE

# Create logs directory if it doesn't exist
mkdir -p /vscratch/grp-rutaoyao/Kirtiraj/ALO/results/logs

# --- 2. READ CONFIGURATION ---
# The manifest path is passed from the python driver
LINE_NUM=$(($SLURM_ARRAY_TASK_ID + 2))
LINE=$(sed -n "${LINE_NUM}p" "$MANIFEST")

CONFIG_NAME=$(echo "$LINE" | cut -d',' -f2)
WORK_DIR=$(echo "$LINE" | cut -d',' -f5)
TENSOR_FILE="$WORK_DIR/scanner_conf_${CONFIG_NAME}.tensor"

echo "=================================================="
echo "Job ID: $SLURM_ARRAY_JOB_ID Task: $SLURM_ARRAY_TASK_ID"
echo "Config: $CONFIG_NAME"
echo "Work Dir: $WORK_DIR"
echo "Tensor: $TENSOR_FILE"
echo "=================================================="

cd "$WORK_DIR"

# ------------------------------------------------------------
# --- 3. EXECUTE PIPELINE ---
# ------------------------------------------------------------

# Step 1: PPDF (15 Rotations)
echo "[1/7] Calculating PPDFs..."
for rot in {0..14}; do
  python "$CODE_DIR/2_ppdf_calc.py" \
    --layout_file "$TENSOR_FILE" \
    --layout_idx "$rot" \
    --out_dir "$WORK_DIR"
done

# Step 2: Extract Beams + ASCI histogram
echo "[2/7] Extracting Beams..."
for rot in {0..14}; do
  python "$CODE_DIR/3_extract_masks.py" --layout_idx "$rot" --work_dir "$WORK_DIR" --tensor_file "$TENSOR_FILE"
  python "$CODE_DIR/4_extract_props.py" --layout_idx "$rot" --work_dir "$WORK_DIR" --tensor_file "$TENSOR_FILE"
  python "$CODE_DIR/5_analyze_asci.py"  --layout_idx "$rot" --work_dir "$WORK_DIR"
done

# Step 3: Plot ASCI Heatmap

echo "[3/7] Generating ASCI Plot..."
python "$CODE_DIR/5b_plot_asci.py" \
  --input_dir "$WORK_DIR" \
  --out_dir "$WORK_DIR/plots" \
  --num_layouts 15 \
  --n_bins 360 \
  --fov_side_mm 10

# Step 4: Calculate Joint Index
echo "[4/7] Calculating Joint Index..."
python "$CODE_DIR/6_calc_ji.py" --work_dir "$WORK_DIR" --out_csv "$WORK_DIR/metrics_ji.csv" --conf_name "$CONFIG_NAME"

# Step 5: Forward Projection
echo "[5/7] Forward Projection..."

# Robust flist generation (fail if none found)
shopt -s nullglob
FILES=("$WORK_DIR"/*_subvoxels.hdf5)
if [ ${#FILES[@]} -eq 0 ]; then
  echo "[ERROR] No *_subvoxels.hdf5 files found in $WORK_DIR"
  exit 1
fi
printf "%s\n" "${FILES[@]}" > "$WORK_DIR/flist.txt"
echo "[INFO] Wrote $(wc -l < "$WORK_DIR/flist.txt") entries to $WORK_DIR/flist.txt"

python "$CODE_DIR/7_project.py" \
  --flist "$WORK_DIR/flist.txt" \
  --phantom "$PHANTOM" \
  --out "$WORK_DIR/projections.npy"

# Step 6: Reconstruction (MLEM)
echo "[6/7] MLEM Reconstruction..."
python "$CODE_DIR/8_mlem.py" \
  --projs "$WORK_DIR/projections.npy" \
  --flist "$WORK_DIR/flist.txt" \
  --out "$WORK_DIR/recon.npz"

# Step 7: Calculate CNR
echo "[7/7] Calculating CNR..."
python "$CODE_DIR/9_cnr.py" "$WORK_DIR/recon.npz" "$PHANTOM" > "$WORK_DIR/metrics_cnr.txt"

echo "PIPELINE COMPLETE."
