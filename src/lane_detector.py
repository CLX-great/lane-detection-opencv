import cv2
import numpy as np

# Global memory for simple temporal smoothing
previous_left_line = None
previous_right_line = None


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

def smooth_line(current_line, previous_line, alpha=0.3):
    """
    Smooth the current line with the previous line.
    alpha controls how much current frame contributes.
    """
    if current_line is None:
        return previous_line

    if previous_line is None:
        return current_line

    smoothed = previous_line * (1 - alpha) + current_line * alpha
    return smoothed.astype(int)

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
def weighted_average_fit(fit_list):
    """
    Compute weighted average of (slope, intercept) using line length as weight.
    """
    if len(fit_list) == 0:
        return None

    slopes = np.array([item[0] for item in fit_list])
    intercepts = np.array([item[1] for item in fit_list])
    weights = np.array([item[2] for item in fit_list])

    avg_slope = np.average(slopes, weights=weights)
    avg_intercept = np.average(intercepts, weights=weights)

    return avg_slope, avg_intercept

def average_slope_intercept(image, lines):
    """
    Separate left and right boundary candidates by slope and position,
    then average them into two main boundary lines.
    Apply temporal smoothing and fallback using previous frame results.
    """
    global previous_left_line, previous_right_line

    left_fit = []
    right_fit = []

    if lines is None:
        lines = []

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

        # Stricter left boundary candidate
        if slope < 0 and mid_x < center_x * 0.90:
            left_fit.append((slope, intercept, line_length))

        # Stricter right boundary candidate
        elif slope > 0 and mid_x > center_x * 1.02:
            right_fit.append((slope, intercept, line_length))

    left_line = None
    right_line = None

    left_fit_avg = weighted_average_fit(left_fit)
    if left_fit_avg is not None:
        left_line = make_coordinates(image, left_fit_avg)

    right_fit_avg = weighted_average_fit(right_fit)
    if right_fit_avg is not None:
        right_line = make_coordinates(image, right_fit_avg)

    # Smooth with previous frame
    left_line = smooth_line(left_line, previous_left_line, alpha=0.3)
    right_line = smooth_line(right_line, previous_right_line, alpha=0.3)

    # Update memory
    previous_left_line = left_line
    previous_right_line = right_line

    averaged_lines = []

    if left_line is not None:
        averaged_lines.append(left_line)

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

def draw_lane_info(image, lines):
    """
    Draw lane center, vehicle center, and offset information.
    """
    output = image.copy()
    height, width = image.shape[:2]

    vehicle_center_x = width // 2
    lane_center_x = None

    left_line = None
    right_line = None

    if lines is not None and len(lines) >= 2:
        for line in lines:
            x1, y1, x2, y2 = line

            # Negative slope -> left line
            if x2 != x1:
                slope = (y2 - y1) / (x2 - x1)
                if slope < 0:
                    left_line = line
                elif slope > 0:
                    right_line = line

    if left_line is not None and right_line is not None:
        left_x1 = left_line[0]
        right_x1 = right_line[0]
        lane_center_x = int((left_x1 + right_x1) / 2)

        # Draw lane center line
        cv2.line(output, (lane_center_x, height), (lane_center_x, int(height * 0.75)), (255, 0, 0), 3)

        # Draw line between vehicle center and lane center
        cv2.line(output, (vehicle_center_x, height - 40), (lane_center_x, height - 40), (0, 0, 255), 3)

        offset = vehicle_center_x - lane_center_x

        if offset > 0:
            direction = "right of lane center"
        elif offset < 0:
            direction = "left of lane center"
        else:
            direction = "centered"

        text = f"Offset: {abs(offset)} px ({direction})"
        cv2.putText(output, text, (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Draw vehicle center line
    cv2.line(output, (vehicle_center_x, height), (vehicle_center_x, int(height * 0.75)), (0, 255, 255), 3)
    cv2.putText(output, "Vehicle Center", (vehicle_center_x - 100, int(height * 0.75) - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    if lane_center_x is not None:
        cv2.putText(output, "Lane Center", (lane_center_x - 70, int(height * 0.75) - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    return output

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
    output = draw_lane_info(output, averaged_lines)

    return output, edges, cropped_edges