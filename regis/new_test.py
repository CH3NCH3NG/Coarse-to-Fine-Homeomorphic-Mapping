import torch.cuda
print(torch.cuda.is_available())

import time
start_time = time.time()
from regis.main import main_process
from init_geo_muti import main
from args import arg1, arg2
import multiprocessing
import numpy as np

import open3d as o3d
from regis.app_defo import DeformationApplier
from regis.camera import CameraProjection
from regis.cluster import ClusterProcessor
from main_new import parse_args, get_kfram
import os
import pickle
import base64
import __main__
from closest_point.vtk_point_processor import process_files
import pyrealsense2 as rs
import numpy as np
import cv2
from datetime import datetime




def save_img(device_id=None, timeout_ms=10000):
    """
    通过RealSense相机捕获彩色图像

    参数:
        - device_id: RealSense设备的序列号，默认为None（使用第一个可用设备）
        - timeout_ms: 等待帧的最大超时时间，默认10000毫秒

    返回:
        - color_image: 捕获的彩色图像数组
    """
    try:
        # 创建上下文
        context = rs.context()

        # 获取可用设备列表
        devices = context.query_devices()

        if len(devices) == 0:
            print("未找到RealSense设备")
            return None

            # 选择特定设备或使用第一个设备
        if device_id:
            selected_device = None
            for device in devices:
                if device.get_info(rs.camera_info.serial_number) == device_id:
                    selected_device = device
                    break

            if not selected_device:
                print(f"未找到序列号为 {device_id} 的设备")
                return None
        else:
            # 使用第一个可用设备
            selected_device = devices[0]

            # 创建管道和配置
        pipeline = rs.pipeline()
        config = rs.config()

        # 如果指定了设备ID，配置特定设备
        if device_id:
            config.enable_device(device_id)

            # 配置深度和彩色流
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

        try:
            # 启动流
            pipeline.start(config)

            # 等待帧
            frames = pipeline.wait_for_frames(timeout_ms=timeout_ms)
            color_frame = frames.get_color_frame()

            if not color_frame:
                print("未捕获到彩色帧")
                return None

                # 转换为NumPy数组
            color_image = np.asanyarray(color_frame.get_data())

            return color_image

        finally:
            # 确保管道停止
            pipeline.stop()

    except Exception as e:
        print(f"发生错误: {e}")
        return None


def draw_points(img, points_image, color=(0, 255, 0), radius=3, thickness=-1):
    """
    在图像上绘制二维点集

    参数:
    - img: 输入图像
    - points_image: 二维点坐标数组，形状为 (N, 2)
    - color: 点的颜色，默认绿色 (B, G, R)
    - radius: 点的半径，默认3像素
    - thickness: 点的填充类型，-1表示实心，正数表示轮廓线宽度

    返回:
    - 绘制了点的图像副本
    """
    # 创建图像副本，避免修改原始图像
    img_with_points = img.copy()

    # 确保points_image是NumPy数组
    points_image = np.array(points_image)

    # 检查points_image的形状
    if points_image.ndim != 2 or points_image.shape[1] != 2:
        raise ValueError("points_image应该是形状为 (N, 2) 的二维点坐标数组")

        # 遍历并绘制每个点
    for point in points_image:
        # 将浮点坐标转换为整数
        point_int = tuple(map(int, point))

        # 在图像上绘制点
        cv2.circle(img_with_points, point_int, radius, color, thickness)

    return img_with_points

if __name__ == '__main__':


    with open(r"D:\Falseman_recons\deformer.pkl", "rb") as f:
        deformer = pickle.load(f)
    ply = r"D:\Falseman_recons\closest_point\downsampled_filtered_points3D.ply" #假人模型ply文件
    txt = "D:\Falseman_recons\closest_point\draw_point.txt" #cpp追踪主机文件输出的点云txt
    points = process_files(ply, txt)
    markers = np.array(points)
    # markers = np.array([
    #         [0.1, 0.2, 0.3],  # 示例标记点
    #         [10.4, 10.5, 20.6],
    #         [0.7, 0.8, 0.9],  # 新添加的标记点
    #         [1.0, 1.1, 1.2],
    #         [1.3, 1.4, 1.5],
    #         [1.6, 1.7, 1.8],
    #         [1.9, 2.0, 2.1],
    #         [2.2, 2.3, 2.4]
    #         # 添加更多标记点
    #     ])
    #远程指导端医生获取的标记点
    #markers = np.loadtxt("markers.txt")#从txt文件中读取marker点
    print("The numpy array with all results:", markers)

    # 调用聚类操作
    #cluster_processor = ClusterProcessor(n_clusters=3, threshold=3)  # 实例化聚类类
    #cluster_centers = cluster_processor.process_coordinates(markers)
   # print("聚类后的中心点：", cluster_centers)

    # 使用聚类中心点进行插值和形变
    # 插值作用 将远程标记点形变回本地，获得本地的marker点
    deformed_markers = deformer.apply_deformation(markers, projection=False)

    # 可视化结果
    #deformer.visualize(markers, deformed_markers, show_lines=True, point_size=3.0)

    # 相机内参文件路径
    intrinsic_path = r"D:\Falseman_recons\regis\intrinsic_matrix1.txt"

    # 初始化相机投影类
    camera_proj = CameraProjection(intrinsic_path)

    # 外参矩阵
    extrinsic_matrix = camera_proj.generate_random_extrinsic()

    # 将形变后的标记点投影到图像上
    points_image = camera_proj.project_to_image(deformed_markers, extrinsic_matrix)

    img = save_img()
    img_with_points = draw_points(img, points, color=(0, 0, 255))

    # 显示图像
    cv2.imshow('Points on Image', img_with_points)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 第五个相机照片捕捉并保存

    '''
    all_photos, last_photo = camera_proj.capture_and_save_image(
            camera_index=0,
            save_path="calibration_data",
            interval=0.3
        )
    

    # 将形变后的标记点投影到图像上
    points_image = camera_proj.project_to_image(deformed_markers, extrinsic_matrix)

    # 读取并显示图像文件路径
    image_path = r"D:\Falseman_recons\regis\captured_image_000001.jpg"

    camera_proj.visualize_points_on_image(points_image, image_path)'''


