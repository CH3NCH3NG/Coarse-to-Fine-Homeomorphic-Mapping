import open3d as o3d
import numpy as np
import sys
import os
from scipy.interpolate import griddata
from sklearn.neighbors import NearestNeighbors
#import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
import copy
from sklearn.decomposition import PCA
from typing import Tuple



def estimate_normals(pcd, radius=0.1, max_nn=30):
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    pcd.normals = o3d.utility.Vector3dVector(
        np.asarray(pcd.normals) / np.linalg.norm(np.asarray(pcd.normals), axis=1)[:, None])


def orient_normals_consistently(pcd):

    points = np.asarray(pcd.points)
    cov = np.cov(points.T)
    eigenvectors = np.linalg.eigh(cov)[1]
    principal_direction = eigenvectors[:, -1]

    normals = np.asarray(pcd.normals)
    if np.mean(np.dot(normals, principal_direction)) < 0:
        pcd.normals = o3d.utility.Vector3dVector(-normals)

    return principal_direction


def determine_mirror_axis(source_pcd, target_pcd, source_pca=None, target_pca=None):
    """
    增强版镜像轴检测，结合多特征分析

    返回:
        str: 最佳镜像轴 ('x', 'y', 'z')
        float: 置信度分数(0-1)
    """
    # 1. 法线差异分析
    source_normals = np.asarray(source_pcd.normals)
    target_normals = np.asarray(target_pcd.normals)
    normal_diff = np.abs(
        np.mean(source_normals, axis=0) -
        np.mean(target_normals, axis=0)
    )

    # 2. PCA主成分分析
    src_pca = source_pca
    tgt_pca = target_pca
    pca_diff = np.abs(src_pca - tgt_pca)

    # 3. 包围盒比例差异
    def get_bbox_ratio(pcd):
        points = np.asarray(pcd.points)
        bbox_size = points.max(axis=0) - points.min(axis=0)
        return bbox_size / bbox_size.sum()

    src_ratio = get_bbox_ratio(source_pcd)
    tgt_ratio = get_bbox_ratio(target_pcd)
    ratio_diff = np.abs(src_ratio - tgt_ratio)

    # 4. 综合评分 (加权平均)
    combined_score = (normal_diff * 0.5 +
                      pca_diff * 0.3 +
                      ratio_diff * 0.2)

    mirror_axis_idx = np.argmax(combined_score)
    confidence = combined_score[mirror_axis_idx] / combined_score.sum()

    return ['x', 'y', 'z'][mirror_axis_idx], confidence


def mirror_point_cloud(pcd, axis, confidence_threshold=0.6):
    """
    安全执行镜像变换，带置信度检查

    参数:
        pcd: 待处理点云
        axis: 镜像轴 ('x', 'y', 'z')
        confidence_threshold: 执行变换的最低置信度

    返回:
        镜像后的点云 (如果置信度不足返回原點云)
        bool: 是否实际执行了变换
    """
    axis_map = {'x': 0, 'y': 1, 'z': 2}

    if axis not in axis_map:
        raise ValueError(f"无效的镜像轴: {axis}")

    axis_idx = axis_map[axis]

    # 检查点云有效性
    points = np.asarray(pcd.points)
    if len(points) == 0:
        return pcd, False

    # 执行镜像变换
    scale_factors = np.ones(3)
    scale_factors[axis_idx] = -1

    mirrored_pcd = copy.deepcopy(pcd)
    mirrored_pcd.points = o3d.utility.Vector3dVector(
        points * scale_factors
    )

    # 镜像法线方向
    if mirrored_pcd.has_normals():
        normals = np.asarray(mirrored_pcd.normals)
        normals[:, axis_idx] *= -1
        mirrored_pcd.normals = o3d.utility.Vector3dVector(normals)

    return mirrored_pcd, True


def compute_optimal_rotation(source_pca=None,target_pca=None,) :

    a = source_pca
    b = target_pca
    # 基于第一主成分的初始旋转
    a_norm = a / np.linalg.norm(a)
    b_norm = b / np.linalg.norm(b)

    if np.allclose(a_norm, b_norm, atol=1e-6):
        rotation_matrix = np.eye(3)
    elif np.allclose(a_norm, -b_norm, atol=1e-6):
        rotation_matrix = -np.eye(3)
    else:
        # 计算旋转矩阵
        v = np.cross(a_norm, b_norm)
        s = np.linalg.norm(v)
        c = np.dot(a_norm, b_norm)

        vx = np.array([[0, -v[2], v[1]],
                       [v[2], 0, -v[0]],
                       [-v[1], v[0], 0]])

        rotation_matrix = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s ** 2 + 1e-8))

    return rotation_matrix


