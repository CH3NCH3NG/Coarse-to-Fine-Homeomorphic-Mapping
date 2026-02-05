# -*- coding: utf-8 -*-
import numpy as np
import sys
import os
from scipy.interpolate import griddata

import time
import copy
import open3d as o3d
sys.path.append(r"C:\Users\10192\PycharmProjects\tpys\regis")
# _BASE_DIR = os.path.dirname(os.path.abspath(__file__))
#
# sys.path.insert(0, _BASE_DIR)
from point_cloud_utils import (
    estimate_normals, orient_normals_consistently,
    determine_mirror_axis, mirror_point_cloud,
    compute_optimal_rotation
)

from homomorphic_mapping import homomorphic_mapping
from deformation import calculate_deformation


def main_process(source: o3d.geometry.PointCloud, target: o3d.geometry.PointCloud):
    """
    主流程函数，执行点云配准和处理的完整流程。
    """
    if not isinstance(source, o3d.geometry.PointCloud) or not isinstance(target, o3d.geometry.PointCloud):
        raise TypeError("source 和 target 必须是 open3d.geometry.PointCloud 类型")


    # 记录原始点云数据
    initial_source_points = np.asarray(source.points).copy()

    # 步骤 1: 法线估计和一致性调整
    estimate_normals(source)
    estimate_normals(target)
    source_pca = orient_normals_consistently(source)
    target_pca = orient_normals_consistently(target)

    #步骤 2: 镜像检测和处理
    mirror_axis, confidence = determine_mirror_axis(source, target, source_pca, target_pca)
    if confidence >= 0.6:
        # 应用最终镜像
        source, success = mirror_point_cloud(source, mirror_axis)
        #source_pca = orient_normals_consistently(source)
        axis_idx = {'x': 0, 'y': 1, 'z': 2}[mirror_axis]
        source_pca[axis_idx] *= -1


    # 步骤 3: 初始平移对齐
    translation_vector = target.get_center() - source.get_center()
    source.translate(translation_vector)

    # 步骤 4: 自动旋转对齐（基于PCA和关键点）
    rotation_matrix = compute_optimal_rotation(source_pca,target_pca)

    center = source.get_center()
    # 应用最终旋转
    source.rotate(rotation_matrix, center=center)

    # 步骤 7: 同胚映射
    warped_source = homomorphic_mapping(source, target)
    # 保存 warped_source 点云到文件
    #o3d.io.write_point_cloud(r"C:\Users\10192\PycharmProjects\tpys\pinjia\huaxian6\huaxian6_xingbian.ply", warped_source)

    # 步骤 8: 计算变形场
    deformation = calculate_deformation(initial_source_points, warped_source, "./deformation.txt")


    return deformation


if __name__ == "__main__":
    # 执行主流程
    vis_data, deformation = main_process()
    vis_data.save_frames()

