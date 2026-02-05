import numpy as np

def calculate_deformation(initial_source_points, warped_pc, save_path):
    """
    计算形变量并保存为文件。

    参数:
    - initial_source_points: 原始源点云的点坐标 (N x 3 的 numpy 数组)。
    - warped_pc: 配准后的点云 (Open3D PointCloud 对象)。
    - save_path: 形变量文件的保存路径。

    返回:
    - deformation: 形变量 (N x 3 的 numpy 数组)。
    """
    # 将 warped_pc 转换为 NumPy 数组
    warped_points = np.asarray(warped_pc.points)

    # 确保输入点云的形状一致#todo
    #应该一定不同啊
    if initial_source_points.shape != warped_points.shape:
        raise ValueError("原始点云和配准后点云的形状不一致！")

    # 计算形变量：配准后点云 - 原始点云
    deformation = warped_points - initial_source_points

    # 保存形变量到文件
    #np.savetxt(save_path, deformation, fmt='%.6f', header='dx dy dz')

    print(f"形变量已保存到 {save_path}")
    return deformation