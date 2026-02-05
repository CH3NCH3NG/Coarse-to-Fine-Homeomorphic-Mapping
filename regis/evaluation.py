import open3d as o3d
import numpy as np
import sys
import os
from scipy.interpolate import griddata
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt


def compute_rmse(warped_pc, target_pc, bidirectional=True, remove_outliers=True):
    """
    计算变形后的源点云与目标点云之间的均方根误差 (RMSE)。

    :param warped_pc: 变形后的源点云 (Open3D PointCloud)
    :param target_pc: 目标点云 (Open3D PointCloud)
    :param bidirectional: 是否进行双向 RMSE 计算
    :param remove_outliers: 是否移除异常点
    :return: RMSE 值 (浮点数)，以及详细的误差统计信息（字典）
    """
    warped_points = np.asarray(warped_pc.points)
    target_points = np.asarray(target_pc.points)

    # 初始化最近邻搜索器
    nbrs_target = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(target_points)
    nbrs_warped = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(warped_points)

    # 查找每个变形点的最近邻点
    distances_warped, _ = nbrs_target.kneighbors(warped_points)
    # 查找每个目标点的最近邻点（双向）
    if bidirectional:
        distances_target, _ = nbrs_warped.kneighbors(target_points)

    # 将距离展平成一维数组
    distances_warped = distances_warped.flatten()
    if bidirectional:
        distances_target = distances_target.flatten()

    # 去除异常值
    if remove_outliers:
        # 使用中位数绝对偏差 (MAD) 方法识别异常值
        median_warped = np.median(distances_warped)
        mad_warped = np.median(np.abs(distances_warped - median_warped))
        threshold_warped = median_warped + 3 * mad_warped
        mask_warped = distances_warped <= threshold_warped
        distances_warped = distances_warped[mask_warped]

        if bidirectional:
            median_target = np.median(distances_target)
            mad_target = np.median(np.abs(distances_target - median_target))
            threshold_target = median_target + 3 * mad_target
            mask_target = distances_target <= threshold_target
            distances_target = distances_target[mask_target]

    # 计算 RMSE
    if bidirectional:
        rmse = np.sqrt((np.mean(distances_warped ** 2) + np.mean(distances_target ** 2)) / 2)
    else:
        rmse = np.sqrt(np.mean(distances_warped ** 2))

    # 统计误差信息
    error_stats = {
        'min_error': np.min(distances_warped) if not bidirectional else min(np.min(distances_warped),
                                                                            np.min(distances_target)),
        'max_error': np.max(distances_warped) if not bidirectional else max(np.max(distances_warped),
                                                                            np.max(distances_target)),
        'mean_error': np.mean(distances_warped) if not bidirectional else (np.mean(distances_warped) + np.mean(
            distances_target)) / 2,
        'median_error': np.median(distances_warped) if not bidirectional else (np.median(distances_warped) + np.median(
            distances_target)) / 2,
        'std_error': np.std(distances_warped) if not bidirectional else np.sqrt(
            (np.var(distances_warped) + np.var(distances_target)) / 2)
    }

    return rmse, error_stats


def compute_mae(warped_pc, target_pc, bidirectional=True, remove_outliers=True):
    """
    计算变形后的源点云与目标点云之间的平均绝对误差 (MAE)。

    :param warped_pc: 变形后的源点云 (Open3D PointCloud)
    :param target_pc: 目标点云 (Open3D PointCloud)
    :param bidirectional: 是否进行双向 MAE 计算
    :param remove_outliers: 是否移除异常点
    :return: MAE 值 (浮点数)，以及详细的误差统计信息（字典）
    """
    warped_points = np.asarray(warped_pc.points)
    target_points = np.asarray(target_pc.points)

    # 初始化最近邻搜索器
    nbrs_target = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(target_points)
    nbrs_warped = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(warped_points)

    # 查找每个变形点的最近邻点
    distances_warped, _ = nbrs_target.kneighbors(warped_points)
    # 查找每个目标点的最近邻点（双向）
    if bidirectional:
        distances_target, _ = nbrs_warped.kneighbors(target_points)

    # 将距离展平成一维数组
    distances_warped = distances_warped.flatten()
    if bidirectional:
        distances_target = distances_target.flatten()

    # 去除异常值
    if remove_outliers:
        # 使用中位数绝对偏差 (MAD) 方法识别异常值
        median_warped = np.median(distances_warped)
        mad_warped = np.median(np.abs(distances_warped - median_warped))
        threshold_warped = median_warped + 3 * mad_warped
        mask_warped = distances_warped <= threshold_warped
        distances_warped = distances_warped[mask_warped]

        if bidirectional:
            median_target = np.median(distances_target)
            mad_target = np.median(np.abs(distances_target - median_target))
            threshold_target = median_target + 3 * mad_target
            mask_target = distances_target <= threshold_target
            distances_target = distances_target[mask_target]

    # 计算 MAE
    if bidirectional:
        mae = (np.mean(np.abs(distances_warped)) + np.mean(np.abs(distances_target))) / 2
    else:
        mae = np.mean(np.abs(distances_warped))

    # 统计误差信息
    error_stats = {
        'min_error': np.min(distances_warped) if not bidirectional else min(np.min(distances_warped),
                                                                            np.min(distances_target)),
        'max_error': np.max(distances_warped) if not bidirectional else max(np.max(distances_warped),
                                                                            np.max(distances_target)),
        'mean_error': np.mean(distances_warped) if not bidirectional else (np.mean(distances_warped) + np.mean(
            distances_target)) / 2,
        'median_error': np.median(distances_warped) if not bidirectional else (np.median(distances_warped) + np.median(
            distances_target)) / 2,
        'std_error': np.std(distances_warped) if not bidirectional else np.sqrt(
            (np.var(distances_warped) + np.var(distances_target)) / 2)
    }

    return mae, error_stats
    
    
def compute_r2(warped_pc, target_pc):
    """
    计算变形后的源点云与目标点云之间的 R2 决定系数。

    :param warped_pc: 变形后的源点云 (Open3D PointCloud)
    :param target_pc: 目标点云 (Open3D PointCloud)
    :return: R2 值 (浮点数)
    """
    warped_points = np.asarray(warped_pc.points)
    target_points = np.asarray(target_pc.points)

    # 初始化最近邻搜索器
    nbrs_target = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(target_points)

    # 查找每个变形点的最近邻点
    distances, indices = nbrs_target.kneighbors(warped_points)
    nearest_target_points = target_points[indices.flatten()]

    # 计算总平方和 (Total Sum of Squares)
    ss_tot = np.sum((nearest_target_points - np.mean(nearest_target_points, axis=0)) ** 2)

    # 计算残差平方和 (Residual Sum of Squares)
    ss_res = np.sum((nearest_target_points - warped_points) ** 2)

    # 计算 R2
    r2 = 1 - (ss_res / ss_tot)

    return r2

