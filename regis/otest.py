#import os
#os.environ["CUDA_VISIBLE_DEVICES"] = ("0")
import open3d as o3d
import numpy as np

points = np.random.rand(10000, 3) # 模拟点云
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
o3d.visualization.draw_geometries([pcd])