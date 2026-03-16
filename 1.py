import cv2

# 读取图片
img = cv2.imread("p001.jpg")
if img is None:
    print("图片读取失败，请检查路径")
else:
    # 显示图片
    cv2.imshow('Image', img)
    cv2.waitKey(0)          # 等待按键
    cv2.destroyAllWindows()