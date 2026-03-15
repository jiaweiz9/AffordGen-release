import h5py
import zarr
import argparse
import numpy as np

parser = argparse.ArgumentParser(description="Print object poses from an HDF5 file.")
parser.add_argument(
    "--h5_path",
    "-p",
    type=str,
    required=True,
    help="Path to the HDF5 file containing object poses."
)
parser.add_argument(
    "--traj_id",
    "-t",
    type=int,
    default=0,
    help="Trajectory ID to extract poses from the HDF5 file."
)
parser.add_argument(
    "--two",
    action="store_true",
    default=False
)
args = parser.parse_args()

# load the h5 file
if args.h5_path.endswith(".h5"):
    data = h5py.File(args.h5_path, "r")
    print(f"Object poses in {args.h5_path} for trajectory ID {args.traj_id}:")
    print("--------------------------------------------------")
    if args.two:
        print(f"Left: {data[f'traj_{args.traj_id}/obs/extra/obj_left_pose'][10]}")
        print(f"Right: {data[f'traj_{args.traj_id}/obs/extra/obj_right_pose'][10]}")
    else:
        print(data[f"traj_{args.traj_id}/obs/extra/obj_pose"][10])

    # show the bbox of pcd sequence
    pcd_seq = data[f"traj_{args.traj_id}/obs/pointcloud/xyzw"]
    print(f"Pointcloud sequence length: {pcd_seq.shape[0]}")
    all_points = []
    for i in range(pcd_seq.shape[0]):
        all_points.append(pcd_seq[i])
    all_points = np.concatenate(all_points, axis=0)
    print(f"Pointcloud shape: {all_points.shape}")
    print(f"Pointcloud bbox: min {all_points.min(axis=0)}, max {all_points.max(axis=0)}")
    print("--------------------------------------------------")
else:
    data = zarr.open(args.h5_path, mode="r")
    point_clouds = data['data/point_cloud']
    print(f"Pointcloud sequence length: {point_clouds.shape[0]}")
    all_points = []
    for i in range(point_clouds.shape[0])[:1000]:
        all_points.append(point_clouds[i])
    all_points = np.concatenate(all_points, axis=0)
    print(f"Pointcloud shape: {all_points.shape}")
    print(f"Pointcloud bbox: min {all_points.min(axis=0)}, max {all_points.max(axis=0)}")
    print("--------------------------------------------------")
