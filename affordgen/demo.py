"""
AffordGen demo — teapot augmentation.

For interactive visualization (matplotlib 3D in notebook), run:
  jupyter notebook demo.ipynb

This script runs the same pipeline from the command line (no visualization).
"""

import numpy as np

from affordgen.pointcloud_gen.demo_parser import DemoParser, DemoParserResult
from affordgen.pointcloud_gen.object_augmentor import ObjectPointCloudAugmentor, save_episodes
from affordgen.common.config import SourceDemoConfig, RobotConfig, RenderConfig, NewDemoConfig
from affordgen.utils.misc import compute_intrinsic, compute_extrinsic

# 1. Prepare the camera parameters
intrinsic = compute_intrinsic(
    resolution=(512, 512),
    fov=(np.deg2rad(90), np.deg2rad(90))
)
extrinsic = compute_extrinsic(
    eye=[1.0, 0.0, 0.7],
    target=[-0.2, 0.0, 0.25]
)

# 2. Prepare source demo config
src_demo_config = SourceDemoConfig(
    robot_config=RobotConfig(
        urdf_path="assets/robot/panda/panda_v2.urdf",
        srdf_path="assets/robot/panda/panda_v2.srdf",
        base_xyz=[-0.615, 0, 0],
        base_quat=[1, 0, 0, 0],
        init_qpos=[0.0, -0.164, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04],
        move_group="panda_hand_tcp",
    ),
    render_config=RenderConfig(
        workspace=[[-0.5, 0.5], [-0.5, 0.5], [0.002, 1.0]],
        resolution=(512, 512),
        near=0.01,
        far=100.0,
        intrinsic=intrinsic,
        extrinsic=extrinsic,
    ),
    src_demo_path="demo/source/src_teapot/teapot_obj_0_traj_10/1024_crop_farthest_noise0_10131621/trajectory.pointcloud.pd_ee_pose.cpu.h5",
    src_mesh_paths=["assets/objects/teapot/google_scan-teapot_0170/Aligned.obj"],
    src_mesh_scales=[0.001],
    src_object_init_poses=[[-0.08094081, -0.02345838, 0.06713288, 0.5047351, 0.5060732, 0.49639827, 0.49266738]],
    grasp_splits=[[21, 32]],
    skill_splits=[[70, 110]],
)

# 3. Prepare new demo config
new_demo_config = NewDemoConfig(
    new_object_mesh_paths=["assets/objects/teapot/google_scan-teapot_0170/Aligned.obj"],
    new_mesh_scales=[0.001],
    new_object_heights=[0.06713288],
    new_mesh_init_poses=[[-0.08094081, -0.02345838, 0.06713288, 0.707, 0.707, 0.0, 0.0]],
    x_ranges=[[-0.1, 0.1]],
    y_ranges=[[-0.1, 0.1]],
    w_ranges=[[0.0, 3.14159]],
    n_demos=10,
    model_name="dift",
    load_new_mesh_keypoint_from_model=True
)


def demo_teapot_augmentation():
    demo_parser: DemoParser = DemoParser(
        src_demo_config=src_demo_config,
        debug=1,
    )
    demo_parser.load_demo(0)
    demo_parser.parse_demo_single()
    parsed_demo_result: DemoParserResult = demo_parser.get_parsed_demo_result()
    assert parsed_demo_result is not None

    object_augmentor = ObjectPointCloudAugmentor(
        src_demo_config=src_demo_config,
        new_demo_config=new_demo_config,
        parsed_demo_result=parsed_demo_result,
        debug=1,
    )
    object_augmentor.load_new_mesh()
    gen_episodes = object_augmentor.augment_pointcloud_demo_by_parallel_renderering()

    save_episodes(gen_episodes, "demo/augmentation/teapot")


if __name__ == "__main__":
    demo_teapot_augmentation()
