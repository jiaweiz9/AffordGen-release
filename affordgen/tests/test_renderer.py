import numpy as np
from termcolor import cprint
from matplotlib import pyplot as plt
from pandas._libs.tslibs.period import extract_ordinals

from affordgen.common.renderer.parallel_renderer import ParallelRenderer
from affordgen.common.config import RobotConfig, RenderConfig
from affordgen.utils.misc import compute_intrinsic, compute_extrinsic
from affordgen.utils.pcd_vis_o3d import run_pcd_vis_window, run_rgbd_vis_window

intrinsic = compute_intrinsic(
    resolution=(512, 512), 
    fov=(np.deg2rad(90), np.deg2rad(90))
)
extrinsic = compute_extrinsic(
    eye=[1.0, 0.0, 0.7],
    target=[-0.2, 0.0, 0.25]
)

def test_parallel_renderer_pointcloud():
    robot_config = RobotConfig(
        urdf_path="assets/robot/panda/panda_v2.urdf",
        srdf_path="assets/robot/panda/panda_v2.srdf",
        base_xyz=[0.0, 0, 0],
        base_quat=[1, 0, 0, 0],
        init_qpos=[0.0, -0.164, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04],
        move_group="panda_hand_tcp",
    )
    render_config = RenderConfig(
        workspace=[[-0.5, 1.0], [-0.5, 0.5], [0.002, 1.0]],
        resolution=(512, 512),
        intrinsic=intrinsic,
        extrinsic=extrinsic,
        near=0.01,
        far=10.0,
        type="pointcloud",
    )
    renderer = ParallelRenderer(
        robot_config, 
        render_config,
        parallel_envs=12,
        demos_per_mesh=10,
        obs_mode="pointcloud",
        mesh_paths=["assets/objects/teapot/google_scan-teapot_0170/Aligned.obj"],
        mesh_scales=[0.001],
    )
    pcd = renderer.batch_render_single_demo_pointcloud(
        robot_qpos=np.array([
            [0.0, -0.164, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04,],
            [0.0, 0.0, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04,],
            [0.0, 0.1, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04,],
        ]),
        object_pose=np.array([
            [0.2, 0.0, 0.05, 0.707, 0.707, 0, 0.0],
            [0.25, 0.0, 0.05, 0.707, 0.707, 0, 0.0],
            [0.3, 0.0, 0.05, 0.707, 0.707, 0, 0.0],
        ]),
        num_points=5000,
    )
    cprint(f"Rendered Point Cloud shape: {pcd.shape}", "green")
    cprint(f"Visualizing Point Cloud locally...", "green")
    run_pcd_vis_window(pcd)
    renderer.reset_next_mesh()


def test_parallel_renderer_pointcloud_two_actor():
    robot_config = RobotConfig(
        urdf_path="assets/robot/panda/panda_v2.urdf",
        srdf_path="assets/robot/panda/panda_v2.srdf",
        base_xyz=[0.0, 0, 0],
        base_quat=[1, 0, 0, 0],
        init_qpos=[0.0, -0.164, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04],
        move_group="panda_hand_tcp",
    )
    render_config = RenderConfig(
        workspace=[[-0.5, 1.0], [-0.5, 0.5], [0.002, 1.0]],
        resolution=(512, 512),
        intrinsic=intrinsic,
        extrinsic=extrinsic,
        near=0.01,
        far=10.0,
        type="pointcloud",
    )
    renderer = ParallelRenderer(
        robot_config, 
        render_config,
        parallel_envs=12,
        demos_per_mesh=10,
        obs_mode="pointcloud",
        mesh_paths=["assets/objects/teapot/google_scan-teapot_0170/Aligned.obj", "assets/objects/teapot/google_scan-teapot_0170/Aligned.obj"],
        mesh_scales=[0.001, 0.001],
        two_actor=True,
    )
    pcd = renderer.batch_render_single_demo_pointcloud_two_actor(
        robot_qpos=np.array([
            [0.0, -0.164, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04,],
            [0.0, 0.0, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04,],
            [0.0, 0.1, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04,],
        ]),
        object_pose_l=np.array([
            [0.2, 0.0, 0.05, 0.707, 0.707, 0, 0.0],
            [0.25, 0.0, 0.05, 0.707, 0.707, 0, 0.0],
            [0.3, 0.0, 0.05, 0.707, 0.707, 0, 0.0],
        ]),
        object_pose_r=np.array([
            [0.35, 0.0, 0.05, 0.707, 0.707, 0, 0.0],
            [0.4, 0.0, 0.05, 0.707, 0.707, 0, 0.0],
            [0.45, 0.0, 0.05, 0.707, 0.707, 0, 0.0],
        ]),
        num_points=5000,
    )
    cprint(f"Rendered Point Cloud shape: {pcd.shape}", "green")
    cprint(f"Visualizing Point Cloud locally...", "green")
    run_pcd_vis_window(pcd)
    renderer.reset_next_mesh()


def test_parallel_renderer_rgbd():
    robot_config = RobotConfig(
        urdf_path="assets/robot/panda/panda_v2.urdf",
        srdf_path="assets/robot/panda/panda_v2.srdf",
        base_xyz=[0.0, 0, 0],
        base_quat=[1, 0, 0, 0],
        init_qpos=[0.0, -0.164, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04],
        move_group="panda_hand_tcp",
    )
    render_config = RenderConfig(
        workspace=[[-0.5, 1.0], [-0.5, 0.5], [0.002, 1.0]],
        resolution=(512, 512),
        intrinsic=intrinsic,
        extrinsic=extrinsic,
        near=0.01,
        far=10.0,
        type="rgbd",
    )
    renderer = ParallelRenderer(
        robot_config, 
        render_config,
        parallel_envs=12,
        demos_per_mesh=10,
        obs_mode="rgbd",
        mesh_paths=["assets/objects/teapot/google_scan-teapot_0170/Aligned.obj"],
        mesh_scales=[0.001],
    )
    rgb, depth, segmentation = renderer.batch_render_single_demo_rgbd(
        robot_qpos=np.array([
            [0.0, -0.164, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04],
            [0.0, 0.0, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04],
            [0.0, 0.1, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04],
        ]),
        object_pose=np.array([
            [0.2, 0.0, 0.05, 0.707, 0.707, 0, 0.0],
            [0.2, 0.1, 0.05, 0.707, 0.707, 0, 0.0],
            [0.2, 0.2, 0.05, 0.707, 0.707, 0, 0.0],
        ]),
    )
    cprint(f"Rendered RGBD shape: {rgb.shape}, {depth.shape}, {segmentation.shape}", "green")
    rgb = rgb / 255.0
    cprint(f"Visualizing RGBD locally...", "green")
    for i in range(rgb.shape[0]):
        run_rgbd_vis_window(rgb[i], depth[i], segmentation[i])

if __name__ == "__main__":
    cprint("Testing Parallel Renderer for Point Cloud...", "yellow")
    test_parallel_renderer_pointcloud()

    cprint("Testing Parallel Renderer for Point Cloud Two Actor...", "yellow")
    test_parallel_renderer_pointcloud_two_actor()

    cprint("Testing Parallel Renderer for RGBD...", "yellow")
    test_parallel_renderer_rgbd()