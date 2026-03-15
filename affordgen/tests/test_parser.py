import numpy as np
from typing import cast
from affordgen.pointcloud_gen.demo_parser import DemoParser
from affordgen.common.config import SourceDemoConfig, RobotConfig, RenderConfig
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
extrinsic_two = compute_extrinsic(
    eye=[0.4, 0.0, 0.5],
    target=[-0.2, 0.0, 0.25]
)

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
    src_demo_path="demo/src_teapot/teapot_obj_0_traj_10/1024_crop_farthest_noise0_10131621/trajectory.pointcloud.pd_ee_pose.cpu.h5",
    src_mesh_paths=["assets/objects/teapot/google_scan-teapot_0170/Aligned.obj"],
    src_mesh_scales=[0.001],
    src_object_init_poses=[[-0.08094081, -0.02345838, 0.06713288, 0.5047351, 0.5060732, 0.49639827,  0.49266738]],
    grasp_splits=[[21, 32]],
    skill_splits=[[78, 120]],
)


src_demo_config_two = SourceDemoConfig(
    robot_config=RobotConfig(
        urdf_path="assets/robot/panda/panda_v2.urdf",
        srdf_path="assets/robot/panda/panda_v2.srdf",
        base_xyz=[-0.615, 0, 0],
        base_quat=[1, 0, 0, 0],
        init_qpos=[0.0, -0.164, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04],
        move_group="panda_hand_tcp",
    ),
    render_config=RenderConfig(
        workspace=[[-0.5, 0.5], [-1.0, 0.5], [0.002, 1.0]],
        resolution=(512, 512),
        near=0.01,
        far=100.0,
        intrinsic=intrinsic,
        extrinsic=extrinsic_two,
    ),
    src_demo_path="demo/src_shoe/shoe_obj_0_traj_2/1024_crop_farthest_noise0_11121410/trajectory.pointcloud.pd_ee_pose.cpu.h5",
    src_mesh_paths=["/home/jiaweiz9/AffordGen-release/assets/objects/shoe/google_scan-shoe_0010/Aligned.obj", "/home/jiaweiz9/AffordGen-release/assets/objects/shoe/google_scan-shoe_0010/Aligned.obj"],
    src_mesh_scales=[0.001, 0.001],
    src_object_init_poses=[[-0.040637, -0.10727677, 0.03615025, 0.7026851, 0.71146625, -0.00491655, -0.00504474], [-0.08090958, 0.15174408, 0.03615046, 0.6288745, 0.636657, 0.31762096, 0.3135311]],
    grasp_splits=[[41, 56], [200, 210]],
    skill_splits=[[78, 133], [247, 320]],
)

def test_demo_parser():
    demo_parser: DemoParser = DemoParser(
        src_demo_config=src_demo_config,
        debug=1,
    )
    demo_parser.load_demo(0)
    demo_parser.parse_demo_single()
    assert demo_parser.parsed_demo_result is not None

    parsed_demo_result = demo_parser.get_parsed_demo_result()
    print(parsed_demo_result.src_grasp_time_in_segment)
    print(parsed_demo_result.src_grasp_split)
    print(parsed_demo_result.src_skill_split)
    print(parsed_demo_result.bg_masks)


def test_demo_parser_two():
    demo_parser: DemoParser = DemoParser(
        src_demo_config=src_demo_config_two,
        debug=1,
    )
    demo_parser.load_demo(0)
    demo_parser.parse_demo_two()
    assert demo_parser.parsed_demo_result is not None
    parsed_demo_result = demo_parser.get_parsed_demo_result()
    print(parsed_demo_result.src_grasp_split_l)
    print(parsed_demo_result.src_grasp_split_r)
    print(parsed_demo_result.src_skill_split_l)
    print(parsed_demo_result.src_skill_split_r)
    print(parsed_demo_result.src_grasp_time_in_segment_l)
    print(parsed_demo_result.src_grasp_time_in_segment_r)
    print(parsed_demo_result.src_release_pose_world_l)
    print(parsed_demo_result.src_release_pose_world_r)
    print(parsed_demo_result.src_grasp_pose_local_l)
    print(parsed_demo_result.src_grasp_pose_local_r)
    print(cast(np.ndarray, parsed_demo_result.grasp_seg_ee_offset_local_l).shape)
    print(cast(np.ndarray, parsed_demo_result.grasp_seg_ee_offset_local_r).shape)
    print(cast(np.ndarray, parsed_demo_result.skill_seg_func_world_l).shape)
    print(cast(np.ndarray, parsed_demo_result.skill_seg_func_world_r).shape)

if __name__ == "__main__":
    test_demo_parser()
    test_demo_parser_two()