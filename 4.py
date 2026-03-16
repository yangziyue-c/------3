import cv2
import numpy as np

img1 = cv2.imread('p001.jpg')

# 定义一个锐化卷积核
kernel_sharpen = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])

filtered = cv2.filter2D(img1, -1, kernel_sharpen)
cv2.imwrite('filtered_attachment1.jpg', filtered)



noisy = cv2.imread('noisy_salt_pepper.jpg')

# 均值滤波
mean_filtered = cv2.blur(noisy, (5,5))

# 高斯滤波
gaussian_filtered = cv2.GaussianBlur(noisy, (5,5), 1.5)

# 保存结果
cv2.imwrite('mean_denoised.jpg', mean_filtered)
cv2.imwrite('gaussian_denoised.jpg', gaussian_filtered)

# 可显示对比
cv2.imshow('Noisy', noisy)
cv2.imshow('Mean', mean_filtered)
cv2.imshow('Gaussian', gaussian_filtered)
cv2.waitKey(0)
cv2.destroyAllWindows()