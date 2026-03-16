import cv2
import numpy as np

# 读取图片
img = cv2.imread('p002.png')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 反二值化（适配白底黑图）
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)  

# 查找轮廓
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

for cnt in contours:
    # 过滤小噪点
    if cv2.contourArea(cnt) < 50:
        continue

    # 1. 获取外接矩形坐标 (x, y 为左上角坐标；w, h 为宽高)
    x, y, w, h = cv2.boundingRect(cnt)

    # 2. 多边形拟合与形状判断（逻辑保持不变）
    epsilon = 0.02 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, epsilon, True)
    vertex_num = len(approx)

    if vertex_num == 3:
        shape = "Triangle"
    elif vertex_num == 4:
        aspect_ratio = float(w) / h
        shape = "Square" if 0.95 < aspect_ratio < 1.05 else "Rectangle"
    elif vertex_num > 4:
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter != 0 else 0
        shape = "Circle" if circularity > 0.8 else "Polygon"
    else:
        shape = "Unknown"

    # 3. 绘制外接矩形
    # 参数说明：图片, 左上角坐标, 右下角坐标, 颜色(BGR), 线宽
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # 4. 在矩形上方标注形状名称
    cv2.putText(img, shape, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

# 保存并显示结果
cv2.imwrite('shapes_rect_detected.jpg', img)
cv2.imshow('Shapes with Bounding Rect', img)
cv2.waitKey(0)
cv2.destroyAllWindows()