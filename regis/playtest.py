import cv2
import os
import time
import numpy as np
from PIL import Image
import re


def safe_imread(path):
    """支持中文路径的安全读取函数（兼容JPG/PNG）"""
    try:
        pil_img = Image.open(path)
        # PNG带透明度通道的特殊处理
        if pil_img.mode == 'RGBA':
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGBA2BGRA)
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"读取失败 {path}: {e}")
        return None


def extract_number(filename):
    """从文件名中提取数字用于排序"""
    match = re.search(r'(\d+)', filename)
    return int(match.group(1)) if match else 0


def continuous_image_viewer(image_dir, refresh_interval=1.0):
    """
    循环读取并显示文件夹中的图片（支持JPG/PNG）

    参数:
        image_dir: 图片文件夹路径
        refresh_interval: 检查新图片的时间间隔(秒)
    """
    cv2.namedWindow("图片查看器", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("图片查看器", 800, 600)

    current_index = 0
    image_files = []

    try:
        while True:
            # 关键修改点：同时匹配.jpg和.png文件
            new_files = sorted(
                [f for f in os.listdir(image_dir)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))],  # 扩展支持的格式
                key=extract_number
            )

            if new_files != image_files:
                image_files = new_files
                current_index = 0 if image_files else -1

            if not image_files:
                print("文件夹中没有JPG/PNG图片...")
                time.sleep(refresh_interval)
                continue

            current_index = max(0, min(current_index, len(image_files) - 1))
            current_file = image_files[current_index]
            current_path = os.path.join(image_dir, current_file)

            img = safe_imread(current_path)
            if img is not None:
                # 显示透明度通道（如果是PNG）
                if img.shape[2] == 4:  # BGRA格式
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

                status = f"{current_index + 1}/{len(image_files)} | {current_file}"
                cv2.putText(img, status, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow("图片查看器", img)

            key = cv2.waitKey(int(refresh_interval * 1000)) & 0xFF
            if key == 27:
                break  # ESC退出
            elif key == ord('d'):  # D键下一张
                current_index = (current_index + 1) % len(image_files)
            elif key == ord('a'):  # A键上一张
                current_index = (current_index - 1) % len(image_files)

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    image_dir = r"C:/Users/user/Desktop/Falseman_recons/Falseman_recons\regis\testpic"

    if not os.path.isdir(image_dir):
        print(f"错误：目录不存在 {image_dir}")
    else:
        print(f"正在扫描目录: {image_dir}")
        print("操作提示: A键-上一张 | D键-下一张 | ESC-退出")
        continuous_image_viewer(image_dir)