import numpy as np


class DEM:
    def __init__(self, origin=np.array([0.0, 0.0, 0.0])):
        """
        初始化DEM类。

        :param origin: DEM的原点（几何中心），默认为[0.0, 0.0, 0.0]
        """
        self.Origin_coor_ = origin  # DEM的原点（几何中心）
        self.resolution_ = 1.0  # 网格分辨率
        self.width_ = 0  # DEM的宽度（theta方向）
        self.height_ = 0  # DEM的高度（phi方向）
        self.Map_elevation = {}  # 高程映射
        self.Map_color = {}  # 颜色映射
        self.Map_grad = {}  # 梯度映射

    def GetOc(self):
        """
        获取DEM的原点坐标。

        :return: DEM原点坐标（numpy数组）
        """
        return self.Origin_coor_

    def GetMap_e(self):
        """
        获取高程映射。

        :return: 高程映射（字典）
        """
        return self.Map_elevation

    def GetMap_c(self):
        """
        获取颜色映射。

        :return: 颜色映射（字典）
        """
        return self.Map_color

    def Grad_cal(self, elevation_map):
        """
        计算DEM每个网格的高程梯度。

        :param elevation_map: 高程映射（字典）
        """
        for hash_key, d_p in elevation_map.items():
            row, col = hash_key
            # 初始化相邻点的高程值
            d_a = d_b = d_c = d_d = d_e = d_f = d_g = d_h = 0
            # 定义相邻网格的键
            neighbors = {
                (row + 1, col): 'd_f',
                (row + 1, col + 1): 'd_e',
                (row + 1, col - 1): 'd_g',
                (row - 1, col): 'd_b',
                (row - 1, col + 1): 'd_c',
                (row - 1, col - 1): 'd_a',
                (row, col + 1): 'd_d',
                (row, col - 1): 'd_h',
            }
            # 更新相邻点的高程
            for neighbor, var_name in neighbors.items():
                if neighbor in elevation_map:
                    locals()[var_name] = elevation_map[neighbor]

            # 计算梯度值
            dae = abs(d_p - (d_a + d_e) * 0.5)
            dbf = abs(d_p - (d_b + d_f) * 0.5)
            dcg = abs(d_p - (d_c + d_g) * 0.5)
            ddh = abs(d_p - (d_d + d_h) * 0.5)

            grad_eva = (dae + dbf + dcg + ddh) * 0.25  # 高程梯度值
            # 存储梯度
            self.Map_grad[hash_key] = grad_eva

    def DEM_generate_polar(self, pc, gridsize):
        """
        生成极坐标下的数字高程模型 (DEM)。

        :param pc: 点云对象 (Open3D PointCloud)
        :param gridsize: 网格分辨率
        """
        self.resolution_ = gridsize
        origin = self.Origin_coor_
        print(f"DEM Origin (Cartesian): {origin}")

        # 设置极角和方位角范围
        self.height_ = np.pi  # phi [0, pi]
        self.width_ = 2 * np.pi  # theta [0, 2pi]
        nrow = int(np.ceil(self.width_ / gridsize))
        ncol = int(np.ceil(self.height_ / gridsize))

        self.width_ = nrow * gridsize
        self.height_ = ncol * gridsize

        print(f"Generating DEM with gridsize={gridsize}")
        print(f"Number of rows (theta direction): {nrow}")
        print(f"Number of columns (phi direction): {ncol}")

        # 将点从直角坐标系转变为极坐标系
        points = np.asarray(pc.points)
        colors = np.asarray(pc.colors)
        # 以DEM的原点为参考点进行平移
        translated_points = points - origin  # 平移
        x = translated_points[:, 0]
        y = translated_points[:, 1]
        z = translated_points[:, 2]
        r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
        theta = np.arctan2(y, x)
        theta[theta < 0] += 2 * np.pi
        # 使用 np.clip 处理数值稳定性
        phi = np.arccos(np.clip(z / r, -1.0, 1.0))
        phi[r == 0] = 0

        # 计算网格索引
        rowIDs = np.floor(theta / gridsize).astype(int)
        colIDs = np.floor(phi / gridsize).astype(int)

        # 过滤超出范围的索引
        rowIDs = np.clip(rowIDs, 0, nrow - 1)
        colIDs = np.clip(colIDs, 0, ncol - 1)

        # 使用字典存储网格点索引
        pointsinGrid_id = {}
        for idx, (row, col) in enumerate(zip(rowIDs, colIDs)):
            hash_key = (row, col)
            if hash_key not in pointsinGrid_id:
                pointsinGrid_id[hash_key] = []
            pointsinGrid_id[hash_key].append(idx)

        print(f"Total unique grids with points: {len(pointsinGrid_id)}")

        # 遍历网格，计算每个网格的平均高程和颜色
        for i in range(nrow):
            for j in range(ncol):
                hash_key = (i, j)
                indices = pointsinGrid_id.get(hash_key, [])
                if len(indices) > 0:
                    average_elevation = np.mean(r[indices])
                    average_color = np.mean(colors[indices], axis=0)
                    self.Map_elevation[hash_key] = average_elevation
                    self.Map_color[hash_key] = average_color

        print(f"DEM generation completed. Total grids with elevation: {len(self.Map_elevation)}")

        # 计算高程梯度
        self.Grad_cal(self.Map_elevation)
        print(f"Gradient calculation completed. Total gradients computed: {len(self.Map_grad)}")