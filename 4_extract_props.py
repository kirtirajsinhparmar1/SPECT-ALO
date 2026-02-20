# Similar imports to 3_extract_masks.py
import argparse, os, torch
from torch import cat, tensor, arange
from beam_property_extract import * # Import all property functions
from convex_hull_helper import *
from geometry_2d_io import *
from geometry_2d_utils import *
from ppdf_io import *
from beam_property_io import initialize_beam_properties_hdf5, append_to_hdf5_dataset, stack_beams_properties

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout_idx", type=int, required=True)
    parser.add_argument("--work_dir", type=str, required=True)
    parser.add_argument("--tensor_file", type=str, required=True)
    args = parser.parse_args()

    layouts, _ = load_scanner_layouts(os.path.dirname(args.tensor_file), os.path.basename(args.tensor_file))
    fov_dict = fov_tensor_dict((280, 280), (0.25, 0.25), (0.0, 0.0))

    out_name = f"beams_properties_configuration_{args.layout_idx:03d}.hdf5"
    out_file, dset = initialize_beam_properties_hdf5(out_name, args.work_dir)

    plates_verts, det_verts = load_scanner_layout_geometries(args.layout_idx, layouts)
    ppdfs_name = f"scanner_layouts_step0x0_layout_{args.layout_idx:03d}_3x3_subvoxels.hdf5"
    ppdfs = load_ppdfs_data_from_hdf5(args.work_dir, ppdfs_name, fov_dict)

    det_centers = det_verts.mean(dim=1)
    fov_corners = tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * fov_dict["size in mm"] * 0.5
    hull_points = sort_points_for_hull_batch_2d(cat((fov_corners.unsqueeze(0).expand(det_verts.shape[0], -1, -1), det_centers.unsqueeze(1)), dim=1))

    for i in range(det_verts.shape[0]):
        ppdf_2d = ppdfs[i].view(280, 280)
        hull = convex_hull_2d(hull_points[i])
        sampled, rads, _ = sample_ppdf_on_arc_2d_local(ppdf_2d, det_centers[i], hull, fov_dict)
        bounds = beams_boundaries_radians(sampled, rads, threshold=0.01)
        fov_xy = pixels_coordinates(fov_dict)
        fov_rads = pixels_to_detector_unit_rads(fov_xy, det_centers[i])
        masks = get_beams_masks(fov_rads, bounds)
        
        if masks.shape[0] == 0: continue

        weighted_centers = get_beams_weighted_center(masks, fov_xy, ppdf_2d)
        fwhm, _, _, _ = get_beam_width(weighted_centers, det_centers[i], masks, ppdf_2d, fov_dict)
        angles = get_beams_angle_radian(weighted_centers, det_centers[i])
        sizes, rel_sens, abs_sens = get_beams_basic_properties(masks, ppdf_2d, fov_xy)

        stacked = stack_beams_properties(args.layout_idx, i, angles, fwhm, sizes, rel_sens, abs_sens, weighted_centers)
        if stacked.numel(): append_to_hdf5_dataset(dset, stacked)

    out_file.close()