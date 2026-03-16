import cv2
import numpy as np
import random

def add_salt_pepper_noise(image, prob=0.02):
    """添加椒盐噪声,prob 为噪声比例"""
    output = np.copy(image)
    h, w, c = image.shape
    for i in range(h):
        for j in range(w):
            r = random.random()
            if r < prob/2:
                output[i,j] = 0           # 椒（黑）
            elif r < prob:
                output[i,j] = 255         # 盐（白）
    return output

img = cv2.imread('p001.jpg')
noisy_img = add_salt_pepper_noise(img, prob=0.05)
cv2.imwrite('noisy_salt_pepper.jpg', noisy_img)