import numpy as np
from scipy.spatial import cKDTree
# import open3d as o3d
from typing import Tuple, Optional

class DeformationApplier:
    def __init__(self, 
                 source_points: np.ndarray,
                 deformation: np.ndarray,
                 colors: Optional[np.ndarray] = None):
        """
        形变应用处理器
        
        参数:
        source_points : 源点云坐标 (N, 3) 
        deformation   : 形变位移场 (N, 3)
        colors        : 源点颜色 (N, 3)，可选
        """
        
        # 初始化核心数据
        source_points_np = np.asarray(source_points)
        # 转换数据类型
        self.source_points = source_points_np.astype(np.float64)
        #self.source_points = source_points.astype(np.float64)
        self.deformation = deformation.astype(np.float64)
        self.colors = colors if colors is not None else np.zeros_like(source_points)
        
        # 构建加速结构
        self._kdtree = cKDTree(self.source_points)
        self._default_k = 4
        self._default_strategy = 'idw'

    def interpolate_markers(self,
                           markers: np.ndarray,
                           k: int = None,
                           strategy: str = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        增强版标记点插值
        
        参数:
        markers  : 待插值标记点坐标 (M, 3)
        k        : 最近邻数（默认使用初始化设置）
        strategy : 插值策略 ['idw'|'mean'|'nearest']（默认idw）
        
        返回:
        weights : 插值权重矩阵 (M, k)
        indices : 对应源点索引 (M, k)
        """
        # 参数处理
        k = k or self._default_k
        strategy = strategy or self._default_strategy
        
        # 输入验证
        markers = np.asarray(markers)
        if markers.shape[1] != 3:
            raise ValueError("标记点坐标需要为(M,3)格式")
        
        # 最近邻查询
        distances, indices = self._kdtree.query(markers, k=k)
        
        # 处理单近邻情况
        if indices.ndim == 1:
            indices = indices.reshape(-1, 1)
            distances = distances.reshape(-1, 1)
        
        # 权重计算
        eps = 1e-8  # 防止除零
        if strategy == 'idw':
            weights = 1 / (distances + eps)
            weights /= weights.sum(axis=1, keepdims=True)
        elif strategy == 'mean':
            weights = np.full_like(distances, 1/k)
        elif strategy == 'nearest':
            weights = np.zeros_like(distances)
            weights[:, 0] = 1.0
        else:
            raise ValueError(f"不支持的插值策略: {strategy}")
            
        return weights, indices

    def apply_deformation(self,
                         markers: np.ndarray,
                         projection: bool = False,
                         **interp_kwargs) -> np.ndarray:
        """
        形变应用入口
        
        参数:
        markers      : 原始标记点坐标 (M, 3)
        projection   : 是否投影到源点云坐标系（默认False）
        interp_kwargs: 传给interpolate_markers的参数
        
        返回:
        deformed_markers : 形变后的标记点坐标 (M, 3)
        """
        # 执行插值
        weights, indices = self.interpolate_markers(markers, **interp_kwargs)
        
        # 计算形变量
        weighted_deforms = self.deformation[indices] * weights[..., np.newaxis]
        marker_deforms = weighted_deforms.sum(axis=1)
        
        # 应用形变
        if projection:
            # 投影模式：使用最近源点位置作为基准
            base_points = self.source_points[indices[:, 0]] 
        else:
            # 直接形变模式：保持原始坐标基准
            base_points = markers
            
        return base_points + marker_deforms

