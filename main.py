
import cv2
import numpy as np
import math


# Load the input image
image = cv2.imread("input.jpg")

if image is None:
    print("Image could not be loaded!")

else:
    print("Image loaded successfully!")

    # Get image dimensions
    height, width, channels = image.shape

    # Calculate the center of the image
    center_x = (width - 1) / 2
    center_y = (height - 1) / 2

    print("Original image size:", width, "x", height)

    # Angles used in the rotation experiments
    angles_to_test = [0, 15, 30, 45, 60, 75, 90,
                      105, 120, 135, 150, 165, 180]

    # Rotate the image for each selected angle
    for angle in angles_to_test:

        # Convert the angle from degrees to radians
        radians = math.radians(angle)

        # Calculate sine and cosine values
        cos_theta = math.cos(radians)
        sin_theta = math.sin(radians)

        # Calculate the size of the rotated image
        new_width = math.ceil(
            abs(width * cos_theta) + abs(height * sin_theta) - 1e-9
        )

        new_height = math.ceil(
            abs(height * cos_theta) + abs(width * sin_theta) - 1e-9
        )

        # Create an empty image with the new dimensions
        rotated_image = np.zeros(
            (new_height, new_width, channels),
            dtype=image.dtype
        )

        # Calculate the center of the new image
        new_center_x = (new_width - 1) / 2
        new_center_y = (new_height - 1) / 2

        # Visit every pixel in the rotated image
        for y in range(new_height):
            for x in range(new_width):

                # Calculate the position relative to the new center
                dx = x - new_center_x
                dy = y - new_center_y

                # Find the corresponding pixel in the original image
                source_x = (
                    cos_theta * dx + sin_theta * dy + center_x
                )

                source_y = (
                    -sin_theta * dx + cos_theta * dy + center_y
                )

                # Nearest Neighbor interpolation
                source_x = round(source_x)
                source_y = round(source_y)

                # Check whether the source pixel is inside the image
                if 0 <= source_x < width and 0 <= source_y < height:

                    # Copy the pixel color to the rotated image
                    rotated_image[y, x] = image[source_y, source_x]

        # Save the rotated image
        filename = f"rotated_full_{angle}.jpg"
        cv2.imwrite(filename, rotated_image)

        print(f"Rotation {angle} degrees completed!")
        print("New image size:", new_width, "x", new_height)
        print("-----------------------------")

    print("All rotation experiments completed!")
