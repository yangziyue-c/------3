import cv2
import numpy as np

def detect_color_block(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("图片读取失败")
        return

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 定义各颜色在 HSV 中的范围（需根据实际图片微调）
    # 红色有两个区间（因为红色在 HSV 中跨越0和180）
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 100, 100])
    upper_red2 = np.array([180, 255, 255])

    lower_green = np.array([40, 50, 50])
    upper_green = np.array([90, 255, 255])

    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([30, 255, 255])

    # 创建掩码
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)

    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # 计算各掩码非零像素数量
    red_area = cv2.countNonZero(mask_red)
    green_area = cv2.countNonZero(mask_green)
    yellow_area = cv2.countNonZero(mask_yellow)

    # 找出最大面积的颜色
    areas = {'red': red_area, 'green': green_area, 'yellow': yellow_area}
    max_color = max(areas, key=areas.get)
    print(f"检测结果：{max_color} 方块")

# 使用示例
detect_color_block('red1.png')   # 输出“黄色方块”
