import cv2

img = cv2.imread('p001.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # 转为灰度图（Canny 通常需要灰度图）

# 1. 腐蚀（erode）—— 使白色区域收缩
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))  # 5x5 矩形核
eroded = cv2.erode(img, kernel, iterations=1)
cv2.imwrite('eroded.jpg', eroded)

# 2. 模糊（blur）—— 均值滤波
blurred = cv2.blur(img, (5,5))  # 5x5 核
cv2.imwrite('blurred.jpg', blurred)

# 3. Canny 边缘检测
edges = cv2.Canny(gray, 100, 110)  # 阈值可调整
cv2.imwrite('canny.jpg', edges)

print("处理完成，已保存图片。")