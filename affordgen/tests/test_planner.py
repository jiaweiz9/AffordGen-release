from affordgen.common.config import RobotConfig
from affordgen.common.planner.mplib_planner import MPLibPlanner

robot_config=RobotConfig(
        urdf_path="assets/robot/panda/panda_v2.urdf",
        srdf_path="assets/robot/panda/panda_v2.srdf",
        base_xyz=[-0.615, 0, 0],
        base_quat=[1, 0, 0, 0],
        init_qpos=[0.0, -0.164, 0, -2.431, 0, 2.268, 0.785, 0.04, 0.04],
        move_group="panda_hand_tcp",
    )

def test_mplib_planner():
    planner = MPLibPlanner(robot_config)
    print(planner.get_current_ee_pose())

if __name__ == "__main__":
    test_mplib_planner()