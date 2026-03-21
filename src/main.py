import cv2
import os
from lane_detector import detect_lane

INPUT_VIDEO = "data/input_video.mp4"
OUTPUT_VIDEO = "outputs/output_lane_detection.mp4"

# Resize for faster processing on high-resolution videos
TARGET_WIDTH = 1280


def resize_frame(frame, target_width):
    height, width = frame.shape[:2]

    if width <= target_width:
        return frame

    scale = target_width / width
    new_width = int(width * scale)
    new_height = int(height * scale)

    return cv2.resize(frame, (new_width, new_height))


def main():
    cap = cv2.VideoCapture(INPUT_VIDEO)

    if not cap.isOpened():
        print(f"Error: Cannot open video file: {INPUT_VIDEO}")
        return

    ret, first_frame = cap.read()
    if not ret:
        print("Error: Cannot read the first frame.")
        cap.release()
        return

    first_frame = resize_frame(first_frame, TARGET_WIDTH)
    height, width = first_frame.shape[:2]

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 24

    os.makedirs("outputs", exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    frame_count = 0

    # Process the first frame
    lane_frame, edges, cropped_edges = detect_lane(first_frame)
    out.write(lane_frame)
    frame_count += 1

    cv2.imshow("Lane Detection", lane_frame)
    cv2.imshow("Canny Edges", edges)
    cv2.imshow("ROI Edges", cropped_edges)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = resize_frame(frame, TARGET_WIDTH)

        lane_frame, edges, cropped_edges = detect_lane(frame)

        out.write(lane_frame)
        frame_count += 1

        cv2.imshow("Lane Detection", lane_frame)
        cv2.imshow("Canny Edges", edges)
        cv2.imshow("ROI Edges", cropped_edges)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"Done. Total frames processed: {frame_count}")
    print(f"Output saved to: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()