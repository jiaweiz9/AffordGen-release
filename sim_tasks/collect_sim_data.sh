#!/bin/bash

# read arguments: num_traj
NUM_TRAJ=$1
ENV=$2
OBJ_ID=$3

# run scripted solutions based on ENV
case $ENV in
  teapot)
    python -m simulation.solutions.teapot --num_traj=$NUM_TRAJ --obj_id=$OBJ_ID --out_dir=demo/src_teapot/temp --seed 4242 "${@:4}" 
    ;;
  knife)
    python -m simulation.solutions.knife --num_traj=$NUM_TRAJ --obj_id=$OBJ_ID --out_dir=demo/src_knife/temp --seed 4242 "${@:4}"
    ;;
  brush)
    python -m simulation.solutions.brush --num_traj=$NUM_TRAJ --obj_id=$OBJ_ID --out_dir=demo/brush/temp --seed 4242 "${@:4}"
    ;;
  mug)
      python -m simulation.solutions.mug --num_traj=$NUM_TRAJ --obj_id=$OBJ_ID --out_dir=demo/src_mug/temp --seed 4242 "${@:4}"
      ;;
  shoe)
      python -m simulation.solutions.shoe --num_traj=$NUM_TRAJ --obj_id=$OBJ_ID --out_dir=demo/src_shoe/temp --seed 4242 "${@:4}"
      ;;
  *)
    echo "Error: Unsupported ENV value '$ENV'. Supported values are: teapot, knife, brush, mug."
    exit 1
    ;;
esac

OUT_DIR=demo/src_${ENV}/${ENV}_obj_${OBJ_ID}_traj_${NUM_TRAJ}

# replay demos to pointcloud
saved_path=$(python sim_tasks/replay_maniskill.py --traj_path=demo/src_${ENV}/temp/trajectory.h5 --allow_failure\
    --obs_mode=pointcloud --target_control_mode=pd_ee_pose --save_traj --output_dir=${OUT_DIR} --pcd_config_path=simulation/config/task/maniskill_kettle.yaml | tee /dev/tty | tail -n 1)
# python -m simulation.replay_maniskill --traj_path=demo/${ENV}/temp/trajectory.h5 \
#     --obs_mode=rgbd --save_traj --output_dir=${OUT_DIR}
echo "Saved trajectory to: $saved_path"
rm -rf demo/src_${ENV}/temp

# # convert h5 files to zarr
# python /scripts/convert_h5_to_zarr.py \
#     --convert --h5_path=$saved_path\
#     --out_path=${OUT_DIR}/zarr