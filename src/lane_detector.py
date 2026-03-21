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
    Keep only the road region using a trapezoid mask.
    This version is designed for horizontal road videos.
    """
    height, width = image.shape[:2]

    mask = np.zeros_like(image)

    # Trapezoid ROI
    polygon = np.array([[
        (int(width * 0.10), height),
        (int(width * 0.45), int(height * 0.60)),
        (int(width * 0.55), int(height * 0.60)),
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
    y2 = int(height * 0.6)

    # Avoid division by zero or near-zero slope
    if abs(slope) < 1e-3:
        return None

    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)

    return np.array([x1, y1, x2, y2])


def average_slope_intercept(image, lines):
    """
    Separate left and right lane candidates by slope,
    then average them into two main lane lines.
    """
    left_fit = []
    right_fit = []

    if lines is None:
        return []

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)

        # Skip vertical lines
        if x1 == x2:
            continue

        parameters = np.polyfit((x1, x2), (y1, y2), 1)
        slope = parameters[0]
        intercept = parameters[1]

        # Filter out nearly horizontal lines
        if abs(slope) < 0.3:
            continue

        if slope < 0:
            left_fit.append((slope, intercept))
        else:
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
    Draw lane lines on a blank image.
    """
    line_image = np.zeros_like(image)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 8)

    return line_image


def detect_lane(frame):
    """
    Full lane detection pipeline for a single frame.
    """
    edges = canny(frame)
    cropped_edges = region_of_interest(edges)

    lines = cv2.HoughLinesP(
        cropped_edges,
        rho=2,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=40,
        maxLineGap=120
    )

    averaged_lines = average_slope_intercept(frame, lines)
    line_image = display_lines(frame, averaged_lines)

    output = cv2.addWeighted(frame, 0.8, line_image, 1.0, 1)

    return output, edges, cropped_edges