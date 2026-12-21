
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
import os

from interpolation import (
    nearest_neighbor,
    bilinear_interpolation,
    bicubic_interpolation
)

# Create results folder
os.makedirs("results", exist_ok=True)

# Read original image
image = cv2.imread("images/test.jpg")

if image is None:
    raise FileNotFoundError("Image not found: images/test.jpg")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Select a manageable center crop for initial testing
height, width = image.shape[:2]

crop_size = min(200, height, width)

start_y = (height - crop_size) // 2
start_x = (width - crop_size) // 2

image = image[
    start_y:start_y + crop_size,
    start_x:start_x + crop_size
]

# Output dimensions: 2x
new_width = image.shape[1] * 2
new_height = image.shape[0] * 2

print("Original size:", image.shape)
print("Output size:", (new_height, new_width))

# Run Nearest Neighbor
start = time.perf_counter()
nearest_result = nearest_neighbor(image, new_width, new_height)
nearest_time = time.perf_counter() - start

# Run Bilinear
start = time.perf_counter()
bilinear_result = bilinear_interpolation(image, new_width, new_height)
bilinear_time = time.perf_counter() - start

# Run Bicubic
start = time.perf_counter()
bicubic_result = bicubic_interpolation(image, new_width, new_height)
bicubic_time = time.perf_counter() - start

# Print execution times
print("\nExecution Times")
print("---------------------------")
print(f"Nearest Neighbor: {nearest_time:.4f} seconds")
print(f"Bilinear:         {bilinear_time:.4f} seconds")
print(f"Bicubic:          {bicubic_time:.4f} seconds")

# Save results
cv2.imwrite(
    "results/nearest_neighbor.png",
    cv2.cvtColor(nearest_result, cv2.COLOR_RGB2BGR)
)

cv2.imwrite(
    "results/bilinear.png",
    cv2.cvtColor(bilinear_result, cv2.COLOR_RGB2BGR)
)

cv2.imwrite(
    "results/bicubic.png",
    cv2.cvtColor(bicubic_result, cv2.COLOR_RGB2BGR)
)

# Display comparison
plt.figure(figsize=(14, 10))

images = [
    (image, "Original Image"),
    (nearest_result, "Nearest Neighbor - 2x"),
    (bilinear_result, "Bilinear - 2x"),
    (bicubic_result, "Bicubic - 2x")
]

for i, (img, title) in enumerate(images):
    plt.subplot(2, 2, i + 1)
    plt.imshow(img, interpolation="nearest")
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.show()
