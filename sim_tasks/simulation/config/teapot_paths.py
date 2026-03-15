from affordaug3d.utils.misc import *

train_set = [
    "assets/objects/teapot/google_scan-teapot_0170/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_001/Aligned.obj",
    # "assets/objects/teapot/omniobject3d-teapot_003/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_005/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_013/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_015/Aligned.obj",
    # "assets/objects/teapot/omniobject3d-teapot_019/Aligned.obj",
    # "assets/objects/teapot/omniobject3d-teapot_020/Aligned.obj",
    # "assets/objects/teapot/omniobject3d-teapot_022/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_024/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_028/Aligned.obj",
    # "assets/objects/teapot/omniobject3d-teapot_035/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_001/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_002/Aligned.obj",
    # "assets/objects/teapot/phocal-teapot_003/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_007/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_010/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_011/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_012/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_016/Aligned.obj",
    # "assets/objects/teapot/omniobject3d-teapot_016/Aligned.obj",
    # "assets/objects/teapot/omniobject3d-teapot_018/Aligned.obj",
    # "assets/objects/teapot/omniobject3d-teapot_021/Aligned.obj",
    # "assets/objects/teapot/omniobject3d-teapot_023/Aligned.obj",
    # "assets/objects/teapot/omniobject3d-teapot_036/Aligned.obj",
    # "assets/objects/teapot/omniobject3d-teapot_037/Aligned.obj",
    # "assets/objects/teapot/omniobject3d-teapot_038/Aligned.obj",
    # "assets/objects/teapot/phocal-teapot_018/Aligned.obj",
]

test_set = [
    "assets/objects/teapot/omniobject3d-teapot_002/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_004/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_006/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_007/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_008/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_009/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_011/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_012/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_025/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_026/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_030/Aligned.obj",
    "assets/objects/teapot/omniobject3d-teapot_034/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_004/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_005/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_008/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_013/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_014/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_015/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_017/Aligned.obj",
    "assets/objects/teapot/phocal-teapot_019/Aligned.obj",
    "GEN_MESH/processed_teapot_diversify/output_mesh_Yixing_1/object.obj",
]



# gen_set = [
#     f"GEN_MESH/processed_teapot/teapot_{id:03d}/object.obj" for id in range(0, 100)
# ]
gen_set = collect_obj_paths_from_folder(folder="GEN_MESH/processed_teapot_diversify")

genset_div = collect_obj_paths_from_folder(folder="GEN_MESH/processed_teapot")