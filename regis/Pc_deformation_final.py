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

def run_main(args):
    return main(*args)

global scale,R_cam2_1,t_cam2_1
R_cam2_1 = np.array([[0.560107, -0.441085, 0.70123],
                         [-0.810987 ,- 0.119209 , 0.572791],
                         [-0.169057, -0.889513 ,-0.424484]]) # 相机到世界坐标系的R t
t_cam2_1 = np.array([-450.76,-227.941,473.584])
scale = 10

if __name__ == '__main__':
    arg1 = arg1()
    arg2 = arg2()

    with multiprocessing.Pool(processes=2) as pool:
        results = pool.map(run_main, [arg1, arg2])
    # results = run_main(arg2)
    # results -> [pts1,col1],[pts2,col2]
    pts1,pts2 = [res[0] for res in results]
    col1,col2 = [res[1] for res in results]

    end_time = time.time()
    #image_path = last_photo
    print("first耗时：",end_time-start_time)

    pcd1 = o3d.geometry.PointCloud()
    pcd1.points = o3d.utility.Vector3dVector(pts1.astype(np.float64))
    pcd1.colors = o3d.utility.Vector3dVector(col1.astype(np.float64))

    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(pts2.astype(np.float64))
    pcd2.colors = o3d.utility.Vector3dVector(col2.astype(np.float64))

    # 上述代码为 输出本地端和远程端两个假人的点云

    deformation = main_process(pcd1, pcd2)  # 处理结果
    print(deformation)
    # 初始化形变应用器
    a = np.array(pcd1.points)
    b = np.array(pcd1.colors)
    print(type(a))
    # deformer = DeformationApplier(pcd1.points, deformation, colors=pcd1.colors)
    deformer = DeformationApplier(a, deformation, b)
    with open("deformer.pkl","wb") as f:
        pickle.dump(deformer,f)

    # __main__.deformer = deformer




