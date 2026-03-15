import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt

class PointCloudTrajVisualizerLocal:
    def __init__(self, time_sequence, point_size=5.0, add_frame_axis=False, start_idx=0, option=None):
        self.timestamps = sorted(time_sequence.keys())
        print(f"Total timestamps: {len(self.timestamps)}")
        self.point_clouds = [time_sequence[t] for t in self.timestamps]
        self.current_idx = start_idx
        self.is_playing = True
        if option is not None:
            self.current_data = option
        else:
            self.current_data = None

        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.vis.create_window()
        render_option = self.vis.get_render_option()
        render_option.point_size = point_size
        
        self.pcd = o3d.geometry.PointCloud()
        initial_points, initial_colors = self._get_current_data()
        self.pcd.points = o3d.utility.Vector3dVector(initial_points)
        self.pcd.colors = o3d.utility.Vector3dVector(initial_colors)
        self.vis.add_geometry(self.pcd)
        if add_frame_axis:
            coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
            self.vis.add_geometry(coordinate_frame)

        self.ctr = self.vis.get_view_control()
        self.ctr.set_zoom(0.6)

        self.vis.register_key_callback(262, self._next_frame)  # ->
        self.vis.register_key_callback(263, self._prev_frame)  # <-
        self.vis.register_key_callback(ord('Q'), self._exit)  # quit
    
    def _exit(self, vis):
        print("Exiting...")
        self.is_playing = False

    def _get_current_data(self):
        return self.point_clouds[self.current_idx]

    def _update_point_cloud(self):
        points, colors = self._get_current_data()
        print(f"Current index: {self.current_idx}")
        if self.current_data is not None:
            print(f"Current data: {self.current_data[self.current_idx]}")
        self.pcd.points = o3d.utility.Vector3dVector(points)
        self.pcd.colors = o3d.utility.Vector3dVector(colors)
        self.vis.update_geometry(self.pcd)

    def _next_frame(self, vis):
        self.current_idx = min(len(self.point_clouds)-1, self.current_idx + 1)
        self._update_point_cloud()

    def _prev_frame(self, vis):
        self.current_idx = max(0, self.current_idx - 1)
        self._update_point_cloud()

    def run(self):
        while self.is_playing:
            self.vis.poll_events()
            self.vis.update_renderer()
        
        self.vis.destroy_window()


def run_pcd_vis_window(pcd_arr):
    pcd_vis = dict()
    # check whether the colors are in the range of [0, 255]
    if np.max(pcd_arr[:, :, 3:6]) > 1.0:
        print("The point cloud colors are in the range of [0, 255], converting to [0, 1].")
        pcd_arr[:, :, 3:6] = pcd_arr[:, :, 3:6] / 255.0
    for i  in range(pcd_arr.shape[0]):
        pcd_vis[i] = (pcd_arr[i, :, :3], pcd_arr[i, :, 3:6])
    PointCloudTrajVisualizerLocal(
        time_sequence=pcd_vis,
        add_frame_axis=True,
    ).run()

def run_pcd_vis_double_window(pcd_arr_1, pcd_arr_2):
    pcd_vis = dict()
    for i in range(min(pcd_arr_1.shape[0], pcd_arr_2.shape[0])):
        pcd_vis[i] = (
            np.concatenate([
                pcd_arr_1[i, :, :3],
                pcd_arr_2[i, :, :3] + np.array([0.0, 0.5, 0.0]) # shift the second point cloud for better visualization
            ], axis=0),
            np.concatenate([
                pcd_arr_1[i, :, 3:6],
                pcd_arr_2[i, :, 3:6]
            ], axis=0) / 255.0
        )
    
    PointCloudTrajVisualizerLocal(
        time_sequence=pcd_vis,
        add_frame_axis=True,
    ).run()

def run_rgbd_vis_window(rgb, depth, segmentation):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(rgb)
    axs[0].set_title("RGB")
    axs[1].imshow(depth)
    axs[1].set_title("Depth")
    axs[2].imshow(segmentation)
    axs[2].set_title("Segmentation")
    plt.show()
    


def main():
    import argparse
    import zarr

    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=str)
    args = parser.parse_args()

    pcd_seq = zarr.open(args.path, mode="a")['data/point_cloud']

    run_pcd_vis_window(pcd_seq[::10])


if __name__ == "__main__":
    main()