# AffordGen: Generating Diverse Demonstrations for Generalizable Object Manipulation with Affordance Correspondence (CVPR 2026)

<p align="center">
  <img src="docs/teaser.png" alt="Teaser Figure" width="90%"/>
</p>

<div align="center">
    <a href='https://arxiv.org/abs/2604.10579' target="_blank"><img src='https://img.shields.io/badge/arXiv-2605.15876-b31b1b?logo=arxiv&logoColor=red'></a>  
    <a href='https://jiaweiz9.github.io/AffordGen-release/' target="_blank"><img src='https://img.shields.io/badge/Project-Home%20Page-Green?logo=safari&logoColor=white'></a> 
  
</div>

## Install
```bash
conda create -n affordgen python=3.11
pip install -r requirements.txt

# Install affordgen
pip install -e affordgen

# Install sim_tasks
pip install -e sim_tasks
```

## Demo Code
Checkout ```affordgen/demo.ipynb``` or ```affordgen/demo.py``` for demonstrating on teapot task.

Complete AffordGen generation scheme follows a 3-step prepration as shown in demo codes: 
  1. Camera parameters prepration
  2. Source demo preprocessing
  3. New demo configuration

## Checkpoints
Checkout the simulation pretrained checkpoints at [GoogleDrive](https://drive.google.com/drive/folders/1zJhzBfazsUgtTCxEPBVRcGRjtbqdEsNw).

## 3D Assets for Generation
The generated meshes used by AffordGen can be created using any text2mesh generation model. We will release the mesh dataset we previously used for generation tasks ASAP.

## Cite
```bash
@article{zhang2026affordgen,
  title={AffordGen: Generating Diverse Demonstrations for Generalizable Object Manipulation with Afford Correspondence},
  author={Zhang, Jiawei and Hu, Kaizhe and Huang, Yingqian and Ju, Yuanchen and Xue, Zhengrong and Xu, Huazhe},
  journal={arXiv preprint arXiv:2604.10579},
  year={2026}
}
```
