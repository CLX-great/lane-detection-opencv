# Lane Detection with OpenCV


## Project Overview
This project implements a baseline lane detection pipeline for road videos using OpenCV.  
It processes video frames one by one and detects lane-like boundaries through a series of traditional computer vision steps, including grayscale conversion, Gaussian blur, Canny edge detection, ROI masking, and Hough Line Transform.

The current version is a first working baseline that can detect strong lane-related lines in daytime road scenes and export an annotated output video.


## Features
- Read road videos frame by frame
- Perform grayscale conversion, Gaussian blur, and Canny edge detection
- Apply region of interest (ROI) masking
- Detect line segments using Hough Line Transform
- Separate lane candidates by slope
- Average detected line segments into main lane boundaries
- Overlay detected lane lines on the original video
- Export annotated output video


## Project Structure
lane-detection-opencv/
├── data/
├── outputs/
├── assets/
├── src/
│   ├── main.py
│   ├── lane_detector.py
│   └── utils.py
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
The current implementation is able to detect prominent lane-like boundaries in road videos and generate an output video with visual overlays.

At this baseline stage, the detector works reasonably well in some daytime frames with clear road markings. However, the output is still unstable in more difficult cases. In some frames, the algorithm may detect the center road marking instead of the intended road boundary, or switch between the center line and the right-side boundary, especially on curved roads.

This behavior is expected for a first version based on traditional OpenCV methods and provides a useful starting point for further refinement.
### Example 1
![Result 1](assets/result_case_1.jpg)

### Example 2
![Result 2](assets/result_case_2.jpg)

## Future Improvements
- Improve ROI design for the current road scene

- Add position-based filtering to reduce incorrect line selection

- Introduce temporal smoothing across consecutive frames

- Better handle curved lanes

- Improve robustness under shadows and difficult lighting conditions

- Extend testing to multiple road videos