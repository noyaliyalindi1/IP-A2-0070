import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# Load image (Fig 1c)
img = cv.imread('crop_field.png', cv.IMREAD_GRAYSCALE)

if img is None:
    raise ValueError("Image not found. Check file path.")

# Apply Canny Edge Detection
edges = cv.Canny(img, 550, 690)

# Display images
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.title("Original Image")
plt.imshow(img, cmap='gray')

plt.subplot(1,2,2)
plt.title("Canny Edge Image")
plt.imshow(edges, cmap='gray')

plt.show()
