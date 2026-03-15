import h5py
import numpy as np
import os
import cv2
from tqdm import tqdm

def save_h5py_data_to_images(h5py_path, output_dir):
    # 确保输出目录存在
    rgb_output_dir = os.path.join(output_dir, 'rgb')
    depth_output_dir = os.path.join(output_dir, 'depth')
    os.makedirs(rgb_output_dir, exist_ok=True)
    os.makedirs(depth_output_dir, exist_ok=True)
    
    # 打开h5py文件
    with h5py.File(h5py_path, 'r') as f:
        # 获取rgb和depth数据
        rgb_data = f['traj_0/obs/sensor_data/base_camera/rgb'][()]
        depth_data = f['traj_0/obs/sensor_data/base_camera/depth'][()]
        
        # 检查数据形状
        T_rgb, H_rgb, W_rgb, C_rgb = rgb_data.shape
        T_depth, H_depth, W_depth, C_depth = depth_data.shape
        
        print(f"RGB数据形状: {rgb_data.shape}")
        print(f"Depth数据形状: {depth_data.shape}")
        print(f"总帧数: {T_rgb}")
        
        # 确保帧数一致
        assert T_rgb == T_depth, "RGB和Depth的帧数不一致"
        
        # 保存每一帧
        for t in tqdm(range(T_rgb), desc="保存帧"):
            # 保存RGB图像
            rgb_frame = rgb_data[t]
            # 确保值在0-255范围内
            if rgb_frame.max() <= 1.0:
                rgb_frame = (rgb_frame * 255).astype(np.uint8)
            rgb_filename = os.path.join(rgb_output_dir, f"{t:05d}.jpg")
            cv2.imwrite(rgb_filename, cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR))
            
            # 处理Depth图像
            depth_frame = depth_data[t].squeeze()  # 去除单通道维度 (H,W,1) -> (H,W)
            
            # 计算并打印深度均值
            depth_mean = np.mean(depth_frame)
            print(f"帧 {t:05d} 深度均值: {depth_mean:.4f}")
            
            # 保存原始深度数据为16位PNG
            depth_filename = os.path.join(depth_output_dir, f"{t:05d}.png")
            
            # 将深度数据转换为uint16 (假设深度值为正且适合16位存储)
            # 如果深度值大于65535，可能需要先缩放
            if depth_frame.max() > 65535:
                print("警告: 深度值超过16位范围，将自动缩放")
                depth_frame = (depth_frame / depth_frame.max() * 65535).astype(np.uint16)
            else:
                depth_frame = depth_frame.astype(np.uint16)
                
            cv2.imwrite(depth_filename, depth_frame)

def load_images_to_numpy(input_dir):
    """
    从保存的图像文件中还原numpy数组
    
    参数:
        input_dir (str): 包含rgb和depth子目录的输入目录
        
    返回:
        tuple: (rgb_data, depth_data) 形状分别为 (T,H,W,3) 和 (T,H,W,1)
    """
    # 定义路径
    rgb_dir = os.path.join(input_dir, 'rgb')
    depth_dir = os.path.join(input_dir, 'depth')
    
    # 检查目录是否存在
    if not os.path.exists(rgb_dir) or not os.path.exists(depth_dir):
        raise ValueError("输入目录必须包含rgb和depth子目录")
    
    # 获取排序后的文件列表
    rgb_files = sorted([f for f in os.listdir(rgb_dir) if f.endswith('.jpg')])
    depth_files = sorted([f for f in os.listdir(depth_dir) if f.endswith('.png')])
    
    # 检查文件数量是否一致
    if len(rgb_files) != len(depth_files):
        raise ValueError("RGB和Depth文件数量不一致")
    
    # 初始化列表用于存储数据
    rgb_frames = []
    depth_frames = []
    
    # 读取第一帧获取图像尺寸
    sample_rgb = cv2.imread(os.path.join(rgb_dir, rgb_files[0]))
    sample_depth = cv2.imread(os.path.join(depth_dir, depth_files[0]), cv2.IMREAD_UNCHANGED)
    
    H, W = sample_rgb.shape[:2]
    print(f"检测到图像尺寸: RGB={sample_rgb.shape}, Depth={sample_depth.shape}")
    print(f"总帧数: {len(rgb_files)}")
    
    # 逐帧读取
    for rgb_file, depth_file in tqdm(zip(rgb_files, depth_files), 
                                   total=len(rgb_files),
                                   desc="加载帧"):
        # 读取RGB图像 (转换为RGB顺序)
        rgb_path = os.path.join(rgb_dir, rgb_file)
        rgb = cv2.cvtColor(cv2.imread(rgb_path), cv2.COLOR_BGR2RGB)
        
        # 读取Depth图像 (保持原始值)
        depth_path = os.path.join(depth_dir, depth_file)
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        
        # 添加到列表
        rgb_frames.append(rgb)
        depth_frames.append(depth[..., np.newaxis])  # 添加通道维度
    
    # 转换为numpy数组
    rgb_data = np.array(rgb_frames)
    depth_data = np.array(depth_frames)
    
    # 检查形状
    print(f"还原的RGB数据形状: {rgb_data.shape}")
    print(f"还原的Depth数据形状: {depth_data.shape}")
    
    # 打印深度统计信息
    print("\n深度统计信息:")
    print(f"最小值: {depth_data.min():.4f}")
    print(f"最大值: {depth_data.max():.4f}")
    print(f"平均值: {depth_data.mean():.4f}")
    print(f"中位数: {np.median(depth_data):.4f}")

    # 将depth 0 保存到txt
    depth_zero_path = os.path.join(input_dir, 'depth_zero.txt')
    with open(depth_zero_path, 'w') as f:
        np.savetxt(f, depth_data[0].squeeze(), fmt='%.4f', header='Depth Frame 0', comments='')
    
    return rgb_data, depth_data



if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='从h5py文件中提取RGB和Depth图像')
    parser.add_argument('--input', type=str, required=True, help='输入h5py文件路径')
    parser.add_argument('--output', type=str, default='output_t', help='输出目录')
    
    args = parser.parse_args()
    
    save_h5py_data_to_images(args.input, args.output)
    print("处理完成!")



    # input_directory = "output/knife/" # 之前保存数据的目录
    # rgb_array, depth_array = load_images_to_numpy(input_directory)
    # # 示例: 访问第10帧数据
    # frame_idx = 10
    # print(f"\n第{frame_idx}帧RGB均值: {rgb_array[frame_idx].mean(axis=(0,1))}")
    # print(f"第{frame_idx}帧深度均值: {depth_array[frame_idx].mean()}")