import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
import time


class CameraProjection:

    def __init__(self, intrinsic_path: str):
        """
        相机投影类初始化

        参数:
        intrinsic_path: 相机内参文件路径（假设为txt文件，每行对应一个内参矩阵的行）
        """
        # 读取相机内参矩阵
        self.intrinsic_matrix = np.loadtxt(intrinsic_path)
        assert self.intrinsic_matrix.shape == (3, 3), "内参矩阵必须为3x3"

    def generate_random_extrinsic(self):
        """
        随机生成一个相机外参矩阵（旋转和平移）

        # 随机生成旋转矩阵（使用随机欧拉角）
        euler_angles = np.random.uniform(-np.pi, np.pi, size=3)  # 随机欧拉角
        rotation_matrix = self.euler_to_rotation_matrix(euler_angles)
        # 随机生成平移向量
        translation_vector = np.random.uniform(-1.0, 1.0, size=3)  # 随机平移
        return np.hstack((rotation_matrix, translation_vector[:, None]))
        """
        """
        使用给定的旋转矩阵和平移向量生成固定的相机外参矩阵
        """
        '''rotation_matrix = np.array(
        [[ 0.99543436,-0.09403814,0.01634819],
         [ 0.08875565,0.97496235,0.20388931],
         [-0.03511224,-0.20150743,0.97885744]])

        translation_vector = np.array([-236.97350712,-253.04496769,551.02300965])
        rotation_matrix = np.array(
        [[ 0.9964979 , -0.082389  , -0.01428268],
         [ 0.08357199 , 0.97566026  ,0.20273819],
         [-0.00276835, -0.20322181 , 0.97912881]])
        rotation_matrix = np.array(
            [[0.9964979, 0.08238902, 0.01428266],
             [0.08357199, -0.97565905, -0.20274402],
             [-0.00276887, 0.20322762, -0.9791276]])'''

        # translation_vector = np.array([-201.99423359,-205.29077009, 520.40605678])
        #translation_vector = np.array([-228.35872442, 106.92024479, 455.37418961])
        '''rt = np.array( [[-0.61587001 , 0.54957602, -0.56450893,  0.46762266],
                        [-0.78247661 ,-0.34315642 , 0.51959026, -0.52730905],
                        [ 0.09183948  ,0.76171509 , 0.64137012, -0.64875891],
                        [ 0.       ,   0.     ,     0.     ,     1.        ]])#c2w6'''
        rt = np.array( [[ 0.17315928,0.79650041 ,-0.57931249 ,0.39287323],
                        [-0.97769254 ,0.21001217 ,-0.00348992, 0.15073373],
                         [ 0.11888295 , 0.56699381 , 0.81509807 ,-0.56775944],
                         [ 0.    ,      0.    ,      0.      ,    1.        ]])#c2w 4


        rt2 = np.linalg.inv(rt)

        rotation_matrix = rt2[:3,:3]

        # translation_vector = np.array([-201.99423359,-205.29077009, 520.40605678])
        translation_vector = rt2[:3,3]*1000
        return np.hstack((rotation_matrix, translation_vector[:, None]))

    @staticmethod
    def euler_to_rotation_matrix(euler_angles: np.ndarray):
        """
        将欧拉角转换为旋转矩阵
        """
        roll, pitch, yaw = euler_angles
        R_x = np.array([
            [1, 0, 0],
            [0, np.cos(roll), -np.sin(roll)],
            [0, np.sin(roll), np.cos(roll)]
        ])
        R_y = np.array([
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)]
        ])
        R_z = np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1]
        ])
        return R_z @ R_y @ R_x

    def project_to_image(self, points_3d: np.ndarray, extrinsic_matrix: np.ndarray) -> np.ndarray:
        """
        将3D点投影到图像像素坐标，并返回明确格式化的numpy数组

        参数:
        points_3d: 3D点云坐标 (N, 3)
        extrinsic_matrix: 相机外参矩阵 (3, 4)

        返回:
        一个(m, 2)的numpy数组，存储了投影后的像素坐标
        """
        # 将点云转换为齐次坐标
        points_homogeneous = np.hstack((points_3d*10, np.ones((points_3d.shape[0], 1))))
        # points_homogeneous = points_homogeneous

        # 应用外参变换到相机坐标系
        points_camera = extrinsic_matrix @ points_homogeneous.T#3*n
        points_camera = points_camera.T#n*3
        # 应用内参投影到像素坐标
        points_image = self.intrinsic_matrix @ points_camera.T
        points_image = points_image.T
        # 归一化像素坐标
        points_image[:, 0] /= points_image[:, 2]
        points_image[:, 1] /= points_image[:, 2]
        # 转换为浮点数类型
        points_image = points_image.astype(np.float32)
        # 仅保留前两列（X和Y坐标）
        points_image = points_image[:, :2]
        # print("最终的像素坐标 :\n", points_image)
        return points_image

    def capture_and_save_image(self,camera_index=0, save_path="captured_images", interval=1):
        """自动拍摄并保存带有序号的照片，返回文件路径集合"""
        os.makedirs(save_path, exist_ok=True)
        saved_files = []  # 新增：用于存储所有保存的文件路径
        last_file = None  # 新增：记录最后一张照片路径
        # 检查现有文件并获取最大编号
        existing_files = os.listdir(save_path)
        max_count = 0
        for file in existing_files:
            if file.startswith("captured_image_") and file.endswith(".jpg"):
                try:
                    num = int(file.split("_")[-1].split(".")[0])
                    max_count = max(max_count, num)
                except ValueError:
                    continue

        count = max_count  # 起始编号
        cnt = count + 50
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print("无法打开相机")
            return saved_files  # 返回空列表

        try:
            print("自动拍照中，按 Q 键退出...")
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("获取帧失败")
                    break

                # 显示实时预览
                cv2.imshow('Live Preview', frame)

                # 生成带序号的文件名
                count += 1
                file_name = os.path.join(save_path, f"captured_image_{count:06d}.jpg")

                # 保存并记录路径
                cv2.imwrite(file_name, frame)
                saved_files.append(file_name)  # 新增：记录保存路径
                last_file = file_name  # 更新最后文件路径
                print(f"已保存: {file_name}")
                if count > cnt:
                    break
                # 退出机制
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                time.sleep(interval)

        finally:
            cap.release()
            cv2.destroyAllWindows()
            print(f"程序退出，共拍摄 {len(saved_files)} 张照片")

        return saved_files, last_file  # 返回所有保存的文件路径


    def visualize_points_on_image(self, points_image: np.ndarray, image_path: str):
        """
        将像素坐标显示在给定的图像上

        参数:
        points_image: 像素坐标 (N, 2)
        image_path: 用于显示投影点的图像文件路径
        """
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"图像文件未找到: {image_path}")

        # 绘制点
        for point in points_image:
            if 0 <= point[0] < image.shape[1] and 0 <= point[1] < image.shape[0]:
                cv2.circle(image, tuple(point.astype(int)), radius=5, color=(0, 0, 255), thickness=-1)

        # 尝试使用 OpenCV 显示图像，如果失败则使用 matplotlib
        try:
            cv2.imshow("Projected Points", image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error as e:
            print(f"OpenCV GUI 不可用，错误信息: {e}")
            print("将使用 matplotlib 显示图像。")

            # 使用 matplotlib 显示图像
            plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))  # OpenCV 使用 BGR，matplotlib 使用 RGB
            plt.title("Projected Points")
            plt.axis('off')  # 隐藏坐标轴
            plt.show()

