import cv2
import numpy as np
import matplotlib.pyplot as plt

# -------------------------- 任务1：使用OpenCV读取一张测试图片 --------------------------
img_path = "images/test.jpg"
img_bgr = cv2.imread(img_path)
if img_bgr is None:
    raise FileNotFoundError(f"图片读取失败，请检查路径：{img_path}")
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# -------------------------- 任务2：输出图像基本信息 --------------------------
height, width = img_bgr.shape[:2]
channels = img_bgr.shape[2] if len(img_bgr.shape) == 3 else 1
dtype = img_bgr.dtype
print("="*50)
print("图像基本信息")
print(f"图像宽度：{width} 像素")
print(f"图像高度：{height} 像素")
print(f"图像通道数：{channels}（{'彩色图' if channels==3 else '灰度图'}）")
print(f"图像数据类型：{dtype}")
print("="*50)

# -------------------------- 任务3：显示原图 --------------------------
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.imshow(img_rgb)
plt.title("Original Image (RGB)", fontsize=12)
plt.xticks([])
plt.yticks([])

# -------------------------- 任务4：转换为灰度图并显示 --------------------------
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
plt.subplot(2, 2, 2)
plt.imshow(img_gray, cmap="gray")
plt.title("Grayscale Image", fontsize=12)
plt.xticks([])
plt.yticks([])

# -------------------------- 任务5：保存处理结果 --------------------------
gray_save_path = "results/gray_test.jpg"
cv2.imwrite(gray_save_path, img_gray)
print(f"灰度图已保存至：{gray_save_path}")

# -------------------------- 任务6：NumPy像素操作与裁剪 --------------------------
pixel_x, pixel_y = 100, 100
pixel_rgb = img_rgb[pixel_y, pixel_x]
print(f"坐标({pixel_x}, {pixel_y})的RGB像素值：{pixel_rgb}")

crop_x0, crop_x1 = 0, 100
crop_y0, crop_y1 = 0, 100
img_crop = img_rgb[crop_y0:crop_y1, crop_x0:crop_x1]
plt.subplot(2, 2, 3)
plt.imshow(img_crop)
plt.title(f"Crop Image ({crop_x1}x{crop_y1})", fontsize=12)
plt.xticks([])
plt.yticks([])

crop_save_path = "results/crop_test.jpg"
cv2.imwrite(crop_save_path, cv2.cvtColor(img_crop, cv2.COLOR_RGB2BGR))
print(f"左上角裁剪图已保存至：{crop_save_path}")

plt.tight_layout()
plt.show()
print("实验一所有任务执行完成！")