import numpy as np
from scipy.interpolate import griddata

def apply_deformation_and_interpolate(pcd, deformation, markers, method='linear'):
    """
    根据插值法找到标记点在源点云上的位置，然后对这些位置施加形变。

    参数:
    pcd (numpy.ndarray): 源点云数据，形状为 (N, 3)。
    deformation (numpy.ndarray): 形变场，形状为 (N, 3)。
    markers (numpy.ndarray): 标记点数据，形状为 (M, 3)。
    method (str): 插值方法，可选 'nearest', 'linear', 'cubic'。

    返回:
    numpy.ndarray: 标记点在源点云上的插值位置，形状为 (M, 3)。
    numpy.ndarray: 对插值位置施加形变后的位置，形状为 (M, 3)。
    """
    # 1. 使用插值法找到标记点在源点云上的位置
    points = pcd.points
    interpolated_markers = griddata(points, points, markers, method=method) # bug

    # 2. 对插值位置施加形变
    # 通过插值找到每个插值位置的形变量
    marker_deformations = griddata(points, points, interpolated_markers, method=method)
    deformed_markers = interpolated_markers + marker_deformations

    return interpolated_markers, deformed_markers

