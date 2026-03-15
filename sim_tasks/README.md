# Install
```bash
pip install -r requirements.txt
pip install -e .
# check https://github.com/facebookresearch/pytorch3d/discussions/1752 to install pytorch3d
```

# Run teleoperation script
```bash
python simulation/teleop_maniskill.py --env_id= Kettle | Knife --object_id = 0 | 1 | 2 | ...
```

# Run solution script
```bash
python simulation/envs/solutions/kettle.py --num_trajs=10 --obj_id=0 --vis
```