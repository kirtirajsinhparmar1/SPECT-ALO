# import argparse, os, torch, h5py, time
# from torch import tensor
# from scanner_modeling._raytracer_2d._local_functions import (ppdf_2d_local, reduced_edges_2d_local, 
#     sfov_properties, subdivision_grid_rectangle)
# from scanner_modeling.geometry_2d import fov_tensor_dict, load_scanner_geometry_from_layout, load_scanner_layouts

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--layout_file", type=str, required=True)
#     parser.add_argument("--layout_idx", type=int, required=True)
#     parser.add_argument("--out_dir", type=str, required=True)
#     args = parser.parse_args()

#     # Load Layout
#     layouts, _ = load_scanner_layouts(os.path.dirname(args.layout_file), os.path.basename(args.layout_file))
    
#     # Physics Settings
#     device = torch.device("cpu")
#     mu_dict = tensor([3.5, 0.475], device=device)
#     fov_dict = fov_tensor_dict((280, 280), (70, 70), (0.0, 0.0), (3, 3))
#     sfov_pxs_ids, sfov_pixels_batch, sfov_corners_batch = sfov_properties(fov_dict)
#     subdivision_grid = subdivision_grid_rectangle((3, 3))

#     # Get Geometry for this specific rotation
#     (plate_verts, crystal_verts, plate_edges, crystal_edges) = load_scanner_geometry_from_layout(args.layout_idx, layouts)
    
#     n_crystals = crystal_verts.shape[0]
#     n_sfov = int(fov_dict["n subdivisions"].prod())
#     fov_n_pxs = int(fov_dict["n pixels"].prod())
#     sfov_pxs_ids_1d = (sfov_pxs_ids[:, :, 0] * fov_dict["n pixels"][0] + sfov_pxs_ids[:, :, 1])

#     # Save
#     out_name = f"scanner_layouts_step0x0_layout_{args.layout_idx:03d}_3x3_subvoxels.hdf5"
#     out_path = os.path.join(args.out_dir, out_name)
    
#     with h5py.File(out_path, "w") as h5file:
#         dset = h5file.create_dataset("ppdfs", (n_crystals, fov_n_pxs), dtype="f")
        
#         for idx in range(n_crystals):
#             reduced_plate_sfovs = []
#             reduced_crystal_sfovs = []
            
#             # Reduce Edges
#             for s in range(n_sfov):
#                 rp, rc = reduced_edges_2d_local(s, idx, sfov_corners_batch, plate_verts, plate_edges, crystal_verts, crystal_edges, device)
#                 reduced_plate_sfovs.append(rp)
#                 reduced_crystal_sfovs.append(rc)
            
#             # Raytrace
#             for s in range(n_sfov):
#                 ppdf = ppdf_2d_local(s, idx, sfov_pixels_batch, crystal_verts, reduced_plate_sfovs[s], reduced_crystal_sfovs[s], subdivision_grid, mu_dict, device)
#                 dset[idx, sfov_pxs_ids_1d[s]] = ppdf.cpu().numpy()

import argparse, os, torch, h5py, time
from torch import tensor
from scanner_modeling._raytracer_2d._local_functions import (ppdf_2d_local, reduced_edges_2d_local, 
    sfov_properties, subdivision_grid_rectangle)
from scanner_modeling.geometry_2d import fov_tensor_dict, load_scanner_geometry_from_layout, load_scanner_layouts

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout_file", type=str, required=True)
    parser.add_argument("--layout_idx", type=int, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    # Load Layout
    layouts, _ = load_scanner_layouts(os.path.dirname(args.layout_file), os.path.basename(args.layout_file))
    
    # Physics Settings - AUTO-DETECT GPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    mu_dict = tensor([3.5, 0.475], device=device)
    fov_dict = fov_tensor_dict((280, 280), (70, 70), (0.0, 0.0), (3, 3))
    sfov_pxs_ids, sfov_pixels_batch, sfov_corners_batch = sfov_properties(fov_dict)
    subdivision_grid = subdivision_grid_rectangle((3, 3))

    # Get Geometry for this specific rotation
    (plate_verts, crystal_verts, plate_edges, crystal_edges) = load_scanner_geometry_from_layout(args.layout_idx, layouts)
    
    # Move to device
    plate_verts = plate_verts.to(device)
    crystal_verts = crystal_verts.to(device)
    plate_edges = plate_edges.to(device)
    crystal_edges = crystal_edges.to(device)
    sfov_corners_batch = sfov_corners_batch.to(device)
    sfov_pixels_batch = sfov_pixels_batch.to(device)
    subdivision_grid = subdivision_grid.to(device)
    
    n_crystals = crystal_verts.shape[0]
    n_sfov = int(fov_dict["n subdivisions"].prod())
    fov_n_pxs = int(fov_dict["n pixels"].prod())
    sfov_pxs_ids_1d = (sfov_pxs_ids[:, :, 0] * fov_dict["n pixels"][0] + sfov_pxs_ids[:, :, 1])

    # Save - EXACT SAME FILENAME FORMAT
    out_name = f"scanner_layouts_step0x0_layout_{args.layout_idx:03d}_3x3_subvoxels.hdf5"
    out_path = os.path.join(args.out_dir, out_name)
    
    with h5py.File(out_path, "w") as h5file:
        dset = h5file.create_dataset("ppdfs", (n_crystals, fov_n_pxs), dtype="f")
        
        # Buffered processing for efficiency
        write_interval = 100
        buffer = torch.zeros((write_interval, fov_n_pxs), dtype=torch.float64, device=device)
        buffer_idx = 0
        last_write = 0
        
        for idx in range(n_crystals):
            reduced_plate_sfovs = []
            reduced_crystal_sfovs = []
            
            # Reduce Edges
            for s in range(n_sfov):
                rp, rc = reduced_edges_2d_local(s, idx, sfov_corners_batch, plate_verts, plate_edges, crystal_verts, crystal_edges, device)
                reduced_plate_sfovs.append(rp)
                reduced_crystal_sfovs.append(rc)
            
            # Raytrace
            for s in range(n_sfov):
                ppdf = ppdf_2d_local(s, idx, sfov_pixels_batch, crystal_verts, reduced_plate_sfovs[s], reduced_crystal_sfovs[s], subdivision_grid, mu_dict, device)
                buffer[buffer_idx, sfov_pxs_ids_1d[s]] = ppdf
            
            buffer_idx += 1
            
            # Write to disk when buffer is full or at the end
            if buffer_idx == write_interval or idx == n_crystals - 1:
                dset[last_write:last_write + buffer_idx, :] = buffer[:buffer_idx].cpu().numpy()
                last_write += buffer_idx
                buffer_idx = 0
                buffer.zero_()
                
                # Clear GPU cache if using GPU
                if device.type == "cuda":
                    torch.cuda.empty_cache()