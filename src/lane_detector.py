import cv2
import numpy as np


def canny(image):
    """
    Convert image to grayscale, blur it, then apply Canny edge detection.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    return edges


def region_of_interest(image):
    """
    Keep only the likely road area using a trapezoid mask.
    Designed for forward-facing road videos.
    """
    height, width = image.shape[:2]
    mask = np.zeros_like(image)

    polygon = np.array([[
        (int(width * 0.10), height),
        (int(width * 0.43), int(height * 0.62)),
        (int(width * 0.57), int(height * 0.62)),
        (int(width * 0.90), height)
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image


def make_coordinates(image, line_params):
    """
    Convert slope/intercept form into line coordinates.
    """
    slope, intercept = line_params
    height = image.shape[0]

    y1 = height
    y2 = int(height * 0.68)

    if abs(slope) < 1e-3:
        return None

    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)

    return np.array([x1, y1, x2, y2])


def average_slope_intercept(image, lines):
    """
    Separate left and right boundary candidates by slope and position,
    then average them into two main boundary lines.
    """
    left_fit = []
    right_fit = []

    if lines is None:
        return []

    height, width = image.shape[:2]
    center_x = width / 2

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)

        if x1 == x2:
            continue

        parameters = np.polyfit((x1, x2), (y1, y2), 1)
        slope = parameters[0]
        intercept = parameters[1]

        mid_x = (x1 + x2) / 2
        line_length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

        # Ignore short noisy segments
        if line_length < 50:
            continue

        # Keep only boundary-like slopes
        if abs(slope) < 0.4 or abs(slope) > 2.5:
            continue

        # Left boundary candidate
        if slope < 0 and mid_x < center_x:
            left_fit.append((slope, intercept))

        # Right boundary candidate
        elif slope > 0 and mid_x > center_x:
            right_fit.append((slope, intercept))

    averaged_lines = []

    if len(left_fit) > 0:
        left_fit_avg = np.mean(left_fit, axis=0)
        left_line = make_coordinates(image, left_fit_avg)
        if left_line is not None:
            averaged_lines.append(left_line)

    if len(right_fit) > 0:
        right_fit_avg = np.mean(right_fit, axis=0)
        right_line = make_coordinates(image, right_fit_avg)
        if right_line is not None:
            averaged_lines.append(right_line)

    return averaged_lines


def display_lines(image, lines):
    """
    Draw detected boundary lines on a blank image.
    """
    line_image = np.zeros_like(image)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 8)

    return line_image


def detect_lane(frame):
    """
    Full boundary detection pipeline for a single frame.
    """
    edges = canny(frame)
    cropped_edges = region_of_interest(edges)

    lines = cv2.HoughLinesP(
        cropped_edges,
        rho=2,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=50,
        maxLineGap=120
    )

    averaged_lines = average_slope_intercept(frame, lines)
    line_image = display_lines(frame, averaged_lines)

    output = cv2.addWeighted(frame, 0.8, line_image, 1.0, 1)

    return output, edges, cropped_edges