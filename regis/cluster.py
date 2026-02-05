import numpy as np
from sklearn.cluster import KMeans
import re


class ClusterProcessor:
    def __init__(self, n_clusters=7, threshold=3):
        """
        初始化聚类处理器

        参数:
        n_clusters: 聚类数量
        threshold: 异常值去除的Z分数阈值
        """
        self.n_clusters = n_clusters
        self.threshold = threshold

    def process_coordinates(self, markers):
        """
        对标记点进行清洗和聚类

        参数:
        markers: 输入的标记点数组 (numpy)

        返回:
        聚类后的中心点
        """
        # 检查是否有足够的标记点
        if len(markers) < self.n_clusters:
            raise ValueError(f"标记点数量 {len(markers)} 少于聚类数量 {self.n_clusters}，无法聚类")

        # 去除异常值
        cleaned_coords = self.remove_outliers(markers)

        # 使用KMeans聚类
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        kmeans.fit(cleaned_coords)

        # 获取聚类中心
        cluster_centers = kmeans.cluster_centers_
        return cluster_centers

    def remove_outliers(self, data):
        """
        使用Z分数法去除异常值

        参数:
        data: numpy数组

        返回:
        去除异常值后的数据
        """
        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0)

        # 计算Z分数
        z_scores = np.abs((data - mean) / std)
        mask = np.all(z_scores < self.threshold, axis=1)

        return data[mask]

