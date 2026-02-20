import argparse, os, torch
from torch import save as torch_save
from helper import (generate_mph_spect_geometry, generate_md5_from_tensors, 
                    positions_parameters, transform_to_positions_2d_batch)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--diam", type=float, required=True)
    parser.add_argument("--disp", type=float, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    # Define Constants
    cfg_n_pinholes = 24
    cfg_collimator_ring_radius_mm = 215.0
    cfg_pinhole_to_detector_distance_mm = 542.0
    cfg_scint_tangential_mm = 3.5
    cfg_scint_radial_thickness_mm = 6.0
    cfg_pinhole_channel_length_mm = 20.0
    cfg_detector_outward_ratio = 0.2
    cfg_detector_outward_seed = 123

    # Generate Base Geometry
    base_detectors, base_collimator = generate_mph_spect_geometry(
        pinhole_diameter_mm=args.diam,
        n_pinholes=cfg_n_pinholes,
        collimator_ring_radius_mm=cfg_collimator_ring_radius_mm,
        pinhole_to_detector_distance_mm=cfg_pinhole_to_detector_distance_mm,
        scint_tangential_mm=cfg_scint_tangential_mm,
        scint_radial_thickness_mm=cfg_scint_radial_thickness_mm,
        pinhole_channel_length_mm=cfg_pinhole_channel_length_mm,
        detector_outward_ratio=cfg_detector_outward_ratio,
        detector_outward_displacement_mm=args.disp,
        detector_outward_seed=cfg_detector_outward_seed,
    )
    
    md5 = generate_md5_from_tensors(base_detectors, base_collimator)

    # Transform (15 Rotations)
    n_rotations = 15
    motion_positions = positions_parameters(n_rotations, 15.0/n_rotations, [1, 1], [0, 0])
    
    all_verts = torch.cat((base_detectors.reshape(-1, 2), base_collimator.reshape(-1, 2)), dim=0)
    transformed_batch = transform_to_positions_2d_batch(motion_positions, all_verts)

    out_data = {"scanner MD5": md5, "layouts": {}}
    num_det_verts = base_detectors.numel() // 2
    
    for i in range(n_rotations):
        curr = transformed_batch[i]
        out_data["layouts"][f"position {i:03d}"] = {
            "detector units": curr[:num_det_verts].reshape(base_detectors.shape),
            "plate segments": curr[num_det_verts:].reshape(base_collimator.shape)
        }

    fname = f"scanner_conf_d{args.diam:.1f}_disp{args.disp:.1f}.tensor"
    torch_save(out_data, os.path.join(args.out_dir, fname))