# ML Based Image Segmentation

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import measure
from jarvis import fpath
# Load the image
image = cv2.imread(fpath(r"temp\gifpart_16.jpg"), cv2.IMREAD_GRAYSCALE)

# Apply Gaussian Blur
blurred = cv2.GaussianBlur(image, (5, 5), 0)

# Use Otsu's thresholding
_, thresholded = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Find contours
contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Draw contours on the original image
contour_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)

# Show result
plt.imshow(contour_img)
plt.title("Detected Boundary of Dark Polar Region")
plt.axis("off")
plt.show()

# https://www.geeksforgeeks.org/image-segmentation-using-pythons-scikit-image-module/