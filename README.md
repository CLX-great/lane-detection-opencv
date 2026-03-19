# Lane Detection with OpenCV

## Project Overview
This project detects lane lines in road videos using OpenCV.

## Features
- Read road videos frame by frame
- Perform grayscale conversion, Gaussian blur, and Canny edge detection
- Apply region of interest (ROI) masking
- Detect lane lines using Hough Line Transform
- Overlay detected lane lines on the original video
- Export annotated output video

## Project Structure
lane-detection-opencv/
├── data/
├── outputs/
├── assets/
├── src/
├── requirements.txt
└── README.md

## Installation
pip install -r requirements.txt

## Run
python src/main.py

## Method
1. Convert frame to grayscale
2. Apply Gaussian blur
3. Detect edges using Canny
4. Keep only the road region with ROI masking
5. Detect line segments using Hough Transform
6. Separate left and right lane candidates
7. Average line segments into lane boundaries
8. Draw lane lines on the original frame

## Results
(Add sample input/output screenshots here)

## Future Improvements
- Smoother lane tracking across frames
- Better handling of curved lanes
- Night-time and shadow robustness