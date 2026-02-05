import open3d as o3d
import numpy as np
import copy
from pathlib import Path
from tqdm import tqdm  # 进度条支持
import re


def sanitize_filename(filename):
    """移除文件名中的非法字符"""
    # 替换空格和特殊字符为下划线
    filename = re.sub(r'[\\/:*?"<>|\s]', '_', filename)
    # 限制文件名长度（可选）
    return filename[:100]  # 保留前100个字符


class Registration:
    def __init__(self, output_dir=r"C:\Users\user\Desktop\Falseman_recons\Falseman_recons\output_frames", point_size=3, bg_color=(1, 1, 1)):
        """
        初始化可视化器（Open3D 可视化）

        参数:
            output_dir: 输出目录路径
            point_size: 点云显示大小
            bg_color: 背景颜色 (RGB元组，范围0-1)
        """
        self.steps = []
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.point_size = point_size
        self.bg_color = bg_color

    '''
    def record_step(self, name, geometries):
        """记录当前状态（深拷贝几何体）"""
        copied_geometries = []
        for g in geometries:
            if isinstance(g, o3d.geometry.PointCloud):
                pc = o3d.geometry.PointCloud()
                pc.points = o3d.utility.Vector3dVector(np.asarray(g.points).copy())
                if g.has_colors():
                    pc.colors = o3d.utility.Vector3dVector(np.asarray(g.colors).copy())
                copied_geometries.append(pc)
            else:
                copied_geometries.append(copy.deepcopy(g))

        self.steps.append({"name": name, "geometries": copied_geometries})'''

    def record_step(self, name, geometries):
        """记录当前状态（深拷贝几何体并绕 y 轴旋转180度）"""
        from scipy.spatial.transform import Rotation as R
        import copy
        import numpy as np
        import open3d as o3d

        copied_geometries = []
        for g in geometries:
            if isinstance(g, (o3d.geometry.PointCloud, o3d.geometry.TriangleMesh)):
                # 固定绕 y 轴旋转 180 度
                rotation = R.from_euler('y', 180, degrees=True).as_matrix()

                # 复制并旋转几何体
                if isinstance(g, o3d.geometry.PointCloud):
                    pc = o3d.geometry.PointCloud()

                    # 旋转点
                    points = np.asarray(g.points).copy()
                    rotated_points = np.dot(points, rotation.T)
                    pc.points = o3d.utility.Vector3dVector(rotated_points)

                    # 复制颜色
                    if g.has_colors():
                        pc.colors = o3d.utility.Vector3dVector(np.asarray(g.colors).copy())

                    copied_geometries.append(pc)

                elif isinstance(g, o3d.geometry.TriangleMesh):
                    mesh = copy.deepcopy(g)

                    # 旋转顶点
                    vertices = np.asarray(mesh.vertices)
                    rotated_vertices = np.dot(vertices, rotation.T)
                    mesh.vertices = o3d.utility.Vector3dVector(rotated_vertices)

                    # 重新计算法向量
                    mesh.compute_vertex_normals()

                    copied_geometries.append(mesh)

            else:
                copied_geometries.append(copy.deepcopy(g))

        self.steps.append({"name": name, "geometries": copied_geometries})

    def save_frames(self, max_frames=None):
        """
        保存所有步骤为图片

        参数:
            max_frames: 最大保存帧数（None表示全部保存）
        """
        if not self.steps:
            print("没有可保存的步骤")
            return

        print(f"\n保存帧到: {self.output_dir.resolve()}")

        # 计算需要保存的帧索引
        save_indices = self._get_save_indices(max_frames)

        # 使用进度条
        for i in tqdm(save_indices, desc="保存进度"):
            step = self.steps[i]

            # 创建可视化窗口
            vis = o3d.visualization.Visualizer()
            vis.create_window(
                width=1024,
                height=768,
                visible=False  # 无头模式
            )

            # 设置渲染选项
            opt = vis.get_render_option()
            opt.background_color = np.asarray(self.bg_color)
            opt.point_size = self.point_size

            # 添加所有几何体
            for g in step["geometries"]:
                vis.add_geometry(g)

                # 更新视图并渲染
            vis.update_geometry(g)
            vis.poll_events()
            vis.update_renderer()

            # 保存截图
            frame_path = str(self.output_dir / f"frame_{i:04d}.png")
            vis.capture_screen_image(frame_path)

            # 关闭可视化窗口
            vis.destroy_window()

    def _get_save_indices(self, max_frames):
        """计算需要保存的帧索引"""
        if max_frames and len(self.steps) > max_frames:
            step_size = max(1, len(self.steps) // max_frames)
            return range(0, len(self.steps), step_size)
        return range(len(self.steps))

    def save_point_clouds(self, format="ply"):
        """保存点云文件"""
        pc_dir = self.output_dir / "point_clouds"
        pc_dir.mkdir(exist_ok=True)

        for i, step in enumerate(tqdm(self.steps, desc="保存点云")):
            step_name = sanitize_filename(step["name"])  # 清理步骤名
            for j, geom in enumerate(step["geometries"]):
                if isinstance(geom, o3d.geometry.PointCloud):
                    filename = pc_dir / f"frame_{i:04d}_{step_name}_{j}.{format}"
                    o3d.io.write_point_cloud(str(filename), geom)  # 确保转为字符串路径

    def close(self):
        """清理资源"""
        pass