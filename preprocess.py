import cv2
import numpy as np

def preprocess(image):

    # Convert PIL image to numpy
    img = np.array(image)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Gaussian blur
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Binary threshold
    thresh = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]

    # Find contours
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return None

    # Largest contour
    contour = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(contour)

    digit = thresh[y:y+h, x:x+w]

    # Resize
    digit = cv2.resize(digit, (20, 20))

    # Create 28x28 image
    canvas = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - 20) // 2
    y_offset = (28 - 20) // 2

    canvas[
        y_offset:y_offset+20,
        x_offset:x_offset+20
    ] = digit

    canvas = canvas.astype("float32") / 255.0

    canvas = canvas.reshape(1, 28, 28)

    return canvas