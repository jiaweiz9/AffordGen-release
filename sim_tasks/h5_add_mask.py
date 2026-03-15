import h5py
import numpy as np
import argparse
from tqdm import tqdm
from typing import Union

def get_pointcloud_mask(pcd_seg, tool_seg_value: int | list[int] =18, goal_seg_value=28):
    """Get the point cloud mask for the object in the trajectory.
    
    Args:
        pcd_seg: Segmentation array with shape (num_frames, num_points)
        goal_seg_value: Segmentation value for goal object (28 for teapot, 38 for mug, 58 for shoe)
    
    Returns:
        mask: Array with shape (num_frames, num_points) where:
            - 1 = robot points
            - 2 = tool points  
            - 3 = goal points and background points
    """
    if isinstance(tool_seg_value, int):
        tool_mask = pcd_seg == tool_seg_value
    else:
        tool_mask = np.zeros_like(pcd_seg, dtype=bool)
        for value in tool_seg_value:
            tool_mask |= (pcd_seg == value)
    goal_mask = pcd_seg == goal_seg_value
    robot_mask = np.zeros_like(pcd_seg, dtype=bool)
    for i in range(1, 16):
        robot_mask |= (pcd_seg == i)
    background_mask = ~(tool_mask | goal_mask | robot_mask)
    
    print(f"robot points: {np.sum(robot_mask)}, tool points: {np.sum(tool_mask)}, "
          f"goal points: {np.sum(goal_mask)}, background points: {np.sum(background_mask)}")
    
    # Set both goal and background points to 3
    return robot_mask * 1 + tool_mask * 2 + (goal_mask | background_mask) * 3


def add_masks_to_h5(h5_path, goal_seg_value=28, tool_seg_value=18):
    """Add mask field to all trajectories in an h5 file.
    
    Args:
        h5_path: Path to the h5 file
        goal_seg_value: Segmentation value for goal object (28 for teapot, 38 for mug, 58 for shoe)
    """
    with h5py.File(h5_path, 'r+') as f:
        # Get all trajectory keys
        traj_keys = [key for key in f.keys() if key.startswith('traj_')]
        traj_ids = sorted([int(key.split('_')[1]) for key in traj_keys])
        
        print(f"Found {len(traj_ids)} trajectories in {h5_path}")
        
        for traj_id in tqdm(traj_ids, desc="Processing trajectories"):
            traj_key = f"traj_{traj_id}"
            seg_path = f"{traj_key}/obs/pointcloud/segmentation"
            mask_path = f"{traj_key}/obs/pointcloud/mask"
            
            # Check if segmentation exists
            if seg_path not in f:
                print(f"Warning: {seg_path} not found in trajectory {traj_id}, skipping...")
                continue
            
            # Read segmentation data
            pcd_seg = np.asarray(f[seg_path])
            print(f"Segmentation range: {np.min(pcd_seg)}, {np.max(pcd_seg)}")
            print(f"Tool segmentation value: {tool_seg_value}")
            print(f"Goal segmentation value: {goal_seg_value}")
            input("Press Enter to continue...")
            
            # Generate mask
            mask = get_pointcloud_mask(pcd_seg, goal_seg_value=goal_seg_value, tool_seg_value=tool_seg_value)
            
            # Write mask to h5 file
            if mask_path in f:
                # Delete existing mask if it exists
                del f[mask_path]
            
            f.create_dataset(mask_path, data=mask, compression='gzip')
            print(f"Added mask to {mask_path} with shape {mask.shape}")


def main():
    parser = argparse.ArgumentParser(description="Add mask field to h5 file trajectories")
    parser.add_argument("h5_path", type=str, help="Path to the h5 file")
    parser.add_argument("--goal_seg_value", type=int, default=28,
                        help="Segmentation value for goal object (28 for teapot, 38 for mug, 58 for shoe). Default: 28")
    parser.add_argument("--tool_seg_value", type=lambda x: [int(i) for i in x.split(',')], nargs='+', default=18,
                        help="Segmentation value for tool object (18 for shoe, 19 for teapot, 20 for mug). Default: 18")
    
    args = parser.parse_args()
    
    add_masks_to_h5(args.h5_path, goal_seg_value=args.goal_seg_value, tool_seg_value=args.tool_seg_value[0])
    print(f"Successfully added masks to {args.h5_path}")


if __name__ == "__main__":
    main()
