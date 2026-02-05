import open3d as o3d
import numpy as np
import sys
import os
from scipy.interpolate import griddata
from sklearn.neighbors import NearestNeighbors
#import matplotlib.pyplot as plt
from dem import DEM

def homomorphic_mapping(source_pc, target_pc, gridsize=np.pi / 250):
    """
    对源点云进行同胚映射，使其在极坐标下的r值与目标DEM的高程值尽可能接近。
    具体来说，调整源点云的每个点，使其与DEM原点的距离（r）等于DEM的高程值（e）。

    :param source_pc: 源点云 (Open3D PointCloud)
    :param target_pc: 目标点云 (Open3D PointCloud)
    :param gridsize: 网格分辨率
    :return: 形变后的源点云 (Open3D PointCloud)
    """
    print("Starting homomorphic mapping...")

    # 1. 计算目标点云的几何中心
    target_center = target_pc.get_center()
    print(f"Target point cloud center: {target_center}")

    # 2. 设置DEM的原点为目标点云的中心
    target_dem = DEM(origin=target_center)  # DEM 原点设置为目标中心
    target_dem.DEM_generate_polar(target_pc, gridsize)
    target_map_elevation = target_dem.GetMap_e()



    # 3. 将源点云转换为极坐标系
    points = np.asarray(source_pc.points)
    colors = np.asarray(source_pc.colors)
    # 以DEM的原点为参考点进行计算，不平移点云
    vectors = points - target_center  # 计算每个点相对于DEM原点的向量
    r = np.linalg.norm(vectors, axis=1)
    # 避免除以零
    with np.errstate(divide='ignore', invalid='ignore'):
        directions = np.divide(vectors, r[:, np.newaxis])
        directions[~np.isfinite(directions)] = 0  # 替换无穷大和NaN为0

    # 计算theta和phi
    theta = np.arctan2(vectors[:, 1], vectors[:, 0])
    theta[theta < 0] += 2 * np.pi
    phi = np.arccos(np.clip(vectors[:, 2] / r, -1.0, 1.0))
    phi[r == 0] = 0

    # # 计算网格索引
    # nrow = int(np.ceil(target_dem.width_ / gridsize))
    # ncol = int(np.ceil(target_dem.height_ / gridsize))
    # rowIDs = np.floor(theta / gridsize).astype(int)
    # colIDs = np.floor(phi / gridsize).astype(int)
    #
    # # 过滤超出范围的索引
    # rowIDs = np.clip(rowIDs, 0, nrow - 1)
    # colIDs = np.clip(colIDs, 0, ncol - 1)

    # 为 DEM 网格创建 theta 和 phi 坐标
    theta_grid = []
    phi_grid = []
    elevation_grid = []
    for (row, col), elev in target_map_elevation.items():
        theta_center = row * gridsize + gridsize / 2
        phi_center = col * gridsize + gridsize / 2
        theta_grid.append(theta_center)
        phi_grid.append(phi_center)
        elevation_grid.append(elev)
    points_grid = np.vstack((theta_grid, phi_grid)).T
    elevation_grid = np.array(elevation_grid)

    # 确保 points_grid 和 elevation_grid 的长度一致
    assert points_grid.shape[0] == elevation_grid.shape[
        0], "Points grid and elevation grid must have the same number of elements."

    # 使用线性插值填补 DEM 缺失区域
    interpolated_elevations = griddata(
        points_grid,
        elevation_grid,
        (theta, phi),
        method='linear'
    )

    # 对于仍有缺失值的点，使用最近邻插值填补
    missing = np.isnan(interpolated_elevations)
    if np.any(missing):
        interpolated_elevations[missing] = griddata(
            points_grid,
            elevation_grid,
            (theta[missing], phi[missing]),
            method='nearest'
        )


    # 4. 设置新的 r 值为插值后的 DEM 高程值
    new_r = interpolated_elevations

    # 5. 处理 r == 0 的点（避免将所有这些点移动到原点）
    zero_r_mask = (r == 0)
    if np.any(zero_r_mask):
        # 为这些点分配一个默认方向向量，例如 [1, 0, 0]
        directions[zero_r_mask] = np.array([1, 0, 0])

    # 6. 计算新的点坐标
    adjusted_cartesian_points = target_center + directions * new_r[:, np.newaxis]

    # 创建变形后的点云
    warped_pc = o3d.geometry.PointCloud()
    warped_pc.points = o3d.utility.Vector3dVector(adjusted_cartesian_points)
    warped_pc.colors = o3d.utility.Vector3dVector(colors)

    # 统计调整的点数
    adjusted_count = len(points)  # 所有点都被调整
    print(f"Adjusted {adjusted_count} out of {len(points)} points.")
    print(f"Percentage of points adjusted: {adjusted_count / len(points) * 100:.2f}%")

    # 统计调整前后的 r 值差异
    original_r = r
    adjusted_r = np.linalg.norm(adjusted_cartesian_points - target_center, axis=1)
    r_diff = adjusted_r - original_r
    adjusted_indices = r_diff != 0

    # 计算调整后的 r 值统计
    print("Adjusted r values statistics:")
    if np.any(adjusted_indices):
        print(f"  r difference min: {np.min(r_diff[adjusted_indices]):.3f}")
        print(f"  r difference max: {np.max(r_diff[adjusted_indices]):.3f}")
        print(f"  r difference mean: {np.mean(r_diff[adjusted_indices]):.3f}")
        print(f"  r difference std: {np.std(r_diff[adjusted_indices]):.3f}")
    else:
        print("  No r differences found.")
    

    print("Homomorphic mapping completed.")
    return warped_pc
