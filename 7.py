import cv2
import numpy as np
import matplotlib.pyplot as plt

# -------------------------- 1. 图像读取与预处理 --------------------------
# 灰度模式读取图像，请确保文件路径正确
img = cv2.imread('4-2.png', cv2.IMREAD_GRAYSCALE)
if img is None:
    print("图片读取失败，请检查文件路径")
    exit()
rows, cols = img.shape
crow, ccol = rows // 2, cols // 2  # 频谱中心坐标

# -------------------------- 2. 傅里叶变换与频谱可视化 --------------------------
# 二维傅里叶变换，将图像从空间域转换到频率域
f = np.fft.fft2(img)
# 零频分量平移到频谱中心，便于观察和滤波
fshift = np.fft.fftshift(f)
# 计算幅度谱（加1避免log(0)，对数缩放便于可视化）
magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)

# -------------------------- 3. 设计高斯陷波带阻滤波器（核心优化） --------------------------
# 针对竖直条纹的高斯陷波函数
def gaussian_notch_mask_vertical(mask, crow, ccol, offset, band_width):
    """处理竖直条纹：生成水平方向的对称陷波掩码"""
    y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
    # 核心修改：计算中心左右两个对称陷波点的距离
    dist_left = np.sqrt((x - (ccol - offset))**2 + (y - crow)**2)
    dist_right = np.sqrt((x - (ccol + offset))**2 + (y - crow)**2)
    # 高斯平滑衰减，避免硬切带来的振铃伪影
    notch_left = np.exp(-(dist_left**2) / (2 * band_width**2))
    notch_right = np.exp(-(dist_right**2) / (2 * band_width**2))
    mask *= (1 - (notch_left + notch_right))
    return mask

# 调用示例（替换你原代码的掩码生成部分）
mask = np.ones((rows, cols), dtype=np.float32)
# 竖直条纹的水平偏移参数（根据频谱亮斑位置调整）
offset_h1 = 24  # 第一组亮斑到中心的水平距离
offset_h2 = 48  # 第二组亮斑到中心的水平距离
band_width = 6

# 应用陷波滤波
mask = gaussian_notch_mask_vertical(mask, crow, ccol, offset_h1, band_width)
mask = gaussian_notch_mask_vertical(mask, crow, ccol, offset_h2, band_width)

# 保留中心低频，避免破坏图像整体亮度
center_radius = 10
y, x = np.ogrid[:rows, :cols]
center_dist = np.sqrt((x - ccol)**2 + (y - crow)**2)
mask[center_dist <= center_radius] = 1

# -------------------------- 4. 频域滤波与逆傅里叶变换 --------------------------
# 应用掩码，滤除噪声频率
fshift_filtered = fshift * mask
# 计算滤波后的幅度谱，用于效果对比
filtered_spectrum = 20 * np.log(np.abs(fshift_filtered) + 1)

# 逆平移：零频分量移回左上角
f_ishift = np.fft.ifftshift(fshift_filtered)
# 逆傅里叶变换，转回空间域
img_filtered_fft = np.fft.ifft2(f_ishift)
# 取绝对值，归一化到0-255，避免亮度异常
img_filtered_fft = np.abs(img_filtered_fft)
img_filtered_fft = cv2.normalize(img_filtered_fft, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

# -------------------------- 5. 空域卷积核滤波对比 --------------------------
gaussian_filtered = cv2.GaussianBlur(img, (5, 5), sigmaX=1.5)  # 高斯线性平滑
median_filtered = cv2.medianBlur(img, 5)                          # 中值非线性滤波
blur_filtered = cv2.blur(img, (5, 5))                              # 均值滤波

# -------------------------- 6. 结果保存与可视化 --------------------------
# 保存去噪结果
cv2.imwrite('fft_denoised_result.jpg', img_filtered_fft)
cv2.imwrite('gaussian_denoised_result.jpg', gaussian_filtered)
cv2.imwrite('median_denoised_result.jpg', median_filtered)

# 可视化全维度对比
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.figure(figsize=(16, 12))

# 第一行：原图、原始频谱、滤波后频谱、滤波器掩码
plt.subplot(3, 4, 1), plt.imshow(img, cmap='gray'), plt.title('原始图像'), plt.axis('off')
plt.subplot(3, 4, 2), plt.imshow(magnitude_spectrum, cmap='gray'), plt.title('原始幅度谱'), plt.axis('off')
plt.subplot(3, 4, 3), plt.imshow(filtered_spectrum, cmap='gray'), plt.title('滤波后幅度谱'), plt.axis('off')
plt.subplot(3, 4, 4), plt.imshow(mask, cmap='gray'), plt.title('陷波滤波器掩码'), plt.axis('off')

# 第二行：各类滤波结果
plt.subplot(3, 4, 5), plt.imshow(img_filtered_fft, cmap='gray'), plt.title('傅里叶陷波去噪'), plt.axis('off')
plt.subplot(3, 4, 6), plt.imshow(gaussian_filtered, cmap='gray'), plt.title('高斯滤波'), plt.axis('off')
plt.subplot(3, 4, 7), plt.imshow(median_filtered, cmap='gray'), plt.title('中值滤波'), plt.axis('off')
plt.subplot(3, 4, 8), plt.imshow(blur_filtered, cmap='gray'), plt.title('均值滤波'), plt.axis('off')

# 第三行：局部放大对比（看细节保留能力）
crop_y1, crop_y2, crop_x1, crop_x2 = 100, 400, 200, 800
plt.subplot(3, 4, 9), plt.imshow(img[crop_y1:crop_y2, crop_x1:crop_x2], cmap='gray'), plt.title('原图局部'), plt.axis('off')
plt.subplot(3, 4, 10), plt.imshow(img_filtered_fft[crop_y1:crop_y2, crop_x1:crop_x2], cmap='gray'), plt.title('傅里叶去噪局部'), plt.axis('off')
plt.subplot(3, 4, 11), plt.imshow(gaussian_filtered[crop_y1:crop_y2, crop_x1:crop_x2], cmap='gray'), plt.title('高斯滤波局部'), plt.axis('off')
plt.subplot(3, 4, 12), plt.imshow(median_filtered[crop_y1:crop_y2, crop_x1:crop_x2], cmap='gray'), plt.title('中值滤波局部'), plt.axis('off')

plt.tight_layout()
plt.show()






