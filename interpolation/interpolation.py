
import numpy as np


def prepare_output(image, new_width, new_height):
    """Create an empty output image."""
    height, width = image.shape[:2]

    if new_width <= 0 or new_height <= 0:
        raise ValueError("Output dimensions must be positive.")

    if image.ndim == 2:
        output = np.zeros((new_height, new_width), dtype=np.float64)
    else:
        output = np.zeros(
            (new_height, new_width, image.shape[2]),
            dtype=np.float64
        )

    return output, width, height


def finalize_output(output, image):
    """Convert output back to the original image data type."""
    if np.issubdtype(image.dtype, np.integer):
        limits = np.iinfo(image.dtype)
        output = np.clip(output, limits.min, limits.max)
        output = np.rint(output)

    return output.astype(image.dtype)


def source_coordinates(x, y, width, height, new_width, new_height):
    """Map output pixel coordinates to source coordinates."""
    source_x = (x + 0.5) * width / new_width - 0.5
    source_y = (y + 0.5) * height / new_height - 0.5

    return source_x, source_y


# --------------------------------------------------
# 1. NEAREST NEIGHBOR
# --------------------------------------------------

def nearest_neighbor(image, new_width, new_height):

    output, width, height = prepare_output(
        image, new_width, new_height
    )

    for y in range(new_height):
        for x in range(new_width):

            source_x, source_y = source_coordinates(
                x, y, width, height, new_width, new_height
            )

            nearest_x = int(np.floor(source_x + 0.5))
            nearest_y = int(np.floor(source_y + 0.5))

            nearest_x = np.clip(nearest_x, 0, width - 1)
            nearest_y = np.clip(nearest_y, 0, height - 1)

            output[y, x] = image[nearest_y, nearest_x]

    return finalize_output(output, image)


# --------------------------------------------------
# 2. BILINEAR INTERPOLATION
# --------------------------------------------------

def bilinear_interpolation(image, new_width, new_height):

    output, width, height = prepare_output(
        image, new_width, new_height
    )

    for y in range(new_height):
        for x in range(new_width):

            source_x, source_y = source_coordinates(
                x, y, width, height, new_width, new_height
            )

            x0 = int(np.floor(source_x))
            y0 = int(np.floor(source_y))

            x1 = x0 + 1
            y1 = y0 + 1

            dx = source_x - x0
            dy = source_y - y0

            # Handle image boundaries
            x0 = np.clip(x0, 0, width - 1)
            x1 = np.clip(x1, 0, width - 1)
            y0 = np.clip(y0, 0, height - 1)
            y1 = np.clip(y1, 0, height - 1)

            p00 = image[y0, x0].astype(np.float64)
            p10 = image[y0, x1].astype(np.float64)
            p01 = image[y1, x0].astype(np.float64)
            p11 = image[y1, x1].astype(np.float64)

            top = p00 * (1 - dx) + p10 * dx
            bottom = p01 * (1 - dx) + p11 * dx

            output[y, x] = top * (1 - dy) + bottom * dy

    return finalize_output(output, image)


# --------------------------------------------------
# 3. BICUBIC INTERPOLATION
# --------------------------------------------------

def cubic_kernel(distance, a=-0.5):

    distance = abs(distance)

    if distance <= 1:
        return (
            (a + 2) * distance**3
            - (a + 3) * distance**2
            + 1
        )

    elif distance < 2:
        return (
            a * distance**3
            - 5 * a * distance**2
            + 8 * a * distance
            - 4 * a
        )

    return 0.0


def bicubic_interpolation(image, new_width, new_height):

    output, width, height = prepare_output(
        image, new_width, new_height
    )

    for y in range(new_height):
        for x in range(new_width):

            source_x, source_y = source_coordinates(
                x, y, width, height, new_width, new_height
            )

            x_base = int(np.floor(source_x))
            y_base = int(np.floor(source_y))

            pixel_value = np.zeros(
                image.shape[2] if image.ndim == 3 else (),
                dtype=np.float64
            )

            total_weight = 0.0

            # Use a 4x4 neighborhood (16 pixels)
            for m in range(-1, 3):
                for n in range(-1, 3):

                    pixel_x = np.clip(x_base + n, 0, width - 1)
                    pixel_y = np.clip(y_base + m, 0, height - 1)

                    weight_x = cubic_kernel(source_x - (x_base + n))
                    weight_y = cubic_kernel(source_y - (y_base + m))

                    weight = weight_x * weight_y

                    pixel_value += (
                        image[pixel_y, pixel_x].astype(np.float64)
                        * weight
                    )

                    total_weight += weight

            if total_weight != 0:
                pixel_value /= total_weight

            output[y, x] = pixel_value

    return finalize_output(output, image)
