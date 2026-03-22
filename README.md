# Lane Detection with OpenCV


## Project Overview
This project implements a lane detection pipeline for forward-facing road videos using OpenCV.

It processes video frames one by one and detects lane-like road boundaries through a series of traditional computer vision techniques, including grayscale conversion, Gaussian blur, Canny edge detection, region of interest (ROI) masking, and Hough Line Transform.

The project began as a baseline implementation and was later improved to produce more stable lane boundary visualization across consecutive frames.

## Features
- Read road videos frame by frame
- Resize high-resolution frames for faster processing
- Perform grayscale conversion, Gaussian blur, and Canny edge detection
- Apply region of interest (ROI) masking to focus on the road area
- Detect line segments using Hough Line Transform
- Separate left and right lane candidates based on slope and position
- Average candidate segments into main lane boundaries
- Apply temporal smoothing for more stable lane visualization
- Overlay detected lane lines on the original video
- Export annotated output video


## Project Structure
```
lane-detection-opencv/
├── data/
├── outputs/
├── assets/
├── src/
│   ├── main.py
│   ├── baseline_lane_detector.py
│   └── lane_detector.py
├── requirements.txt
└── README.md
```
## Versioned Source Files
To keep a record of the development process, earlier versions of the lane detection module are preserved as separate files, such as:

- `baseline_lane_detector.py` for the baseline version
- `V2_lane_detector.py` for the second improved version

The latest working version is kept as `lane_detector.py`, which is the module currently imported by `main.py`.

This means that:
- historical versions are preserved for comparison and reference
- `lane_detector.py` always represents the current active version of the detector

If needed, `main.py` can also be modified to import a specific historical version directly for testing.

## Installation
pip install -r requirements.txt

## Run
python src/main.py

## Method
The current pipeline follows these steps for each frame:

1. Convert the input frame to grayscale
2. Apply Gaussian blur to reduce noise
3. Detect edges using Canny edge detection
4. Keep only the likely road region using ROI masking
5. Detect line segments using Hough Line Transform
6. Filter lane candidates by slope, position, and length
7. Separate left and right lane candidates
8. Average the detected line segments into lane boundaries
9. Apply temporal smoothing using previous frame results
10. Draw lane lines on the original frame and save the output video

## Version History

### V1: Baseline Implementation
The first version implements a basic lane detection pipeline using traditional OpenCV techniques.

#### Main characteristics
- Frame-by-frame processing
- Canny edge detection
- ROI masking
- Hough line detection
- Slope-based lane separation
- Averaged left/right lane boundaries

#### Strengths
At this baseline stage, the detector works reasonably well in some daytime frames with clear road markings and simple road geometry.

### Example 1
![V1 Good Result 1](assets/V1_goodresult_1.jpg)

### Example 2
![V1 Good Result 2](assets/V1_goodresult_2.jpg)

#### Limitations
However, the baseline output is still unstable in more difficult cases. For example:
- on curved roads, only one boundary line may be detected
- lane lines may disappear suddenly between frames
- the results can be visually inconsistent and unstable

### Example 1
![V1 Bad Result 1](assets/V1_badresult_1.jpg)

### Example 2
![V1 Bad Result 2](assets/V1_badresult_2.jpg)

This behavior is expected for a first version based on traditional OpenCV methods and provides a useful starting point for further refinement.

### V2: Improved Version
The second version improves stability by introducing stricter lane candidate filtering and temporal smoothing across consecutive frames.

#### Improvements over V1
- More stable than V1
- Left and right lane lines are more likely to appear simultaneously
- Lane boundaries are less likely to disappear suddenly
- Visual continuity across frames is improved
- Curved road segments are handled better than in the baseline version

### Example 1
![V2 Result 1](assets/V2_result_1.jpg)

### Example 2
![V2 Result 2](assets/V2_result_2.jpg)

#### Current limitations of V2
Although V2 is more stable, its lane localization is still not fully accurate.

In particular:
- the detected lines may still be slightly shifted from the true lane boundaries
- on curved roads, the lines can follow the general road direction but may not align precisely with the actual lane markings
- the current approach still relies on straight-line approximation, which limits performance on bends

### V3: Improved Visualization Version
The third version extends V2 by adding lane center estimation, vehicle center visualization, and pixel-based offset display.

#### Improvements over V2
- Added lane center estimation based on the detected left and right lane boundaries
- Added vehicle center visualization using the image center as an approximate camera/vehicle reference
- Added pixel-based offset measurement between vehicle center and lane center
- Improved interpretability of the output by making the detection result more informative
- Made the project closer to a simple driver-assistance perception demo rather than only lane line drawing

### Example 1
![V3 Left Curve Result](assets/V3_turnleft.jpg)

### Example 2
![V3 Right Curve Result](assets/V3_turnright.jpg)

### Example 3
![V3 Straight Result](assets/V3_gostright.jpg)

#### Current limitations of V3
Although V3 provides better visualization and more meaningful output than V2, the detected lane boundaries are still not fully accurate.

In particular:
- the center line and offset display are logically correct only when the detected lane boundaries are reasonably accurate
- the lane boundaries themselves are still based on straight-line approximation
- on curved roads, the detected lane lines may still deviate from the true road boundaries
- the offset is currently measured in pixels only and does not represent real-world distance

V3 therefore improves the presentation and interpretability of the lane detection result, but it does not fully solve the underlying curve-fitting problem.


## Results Summary

### V1
- Works in simple daytime scenes with clear lane markings
- Unstable in curves and more difficult frames
- Lane boundaries may disappear or flicker

### V2
- Produces more continuous lane visualization
- Better handles curved roads than V1
- Still has limited accuracy in lane positioning, especially on bends

### V3
- Adds lane center, vehicle center, and offset visualization
- Makes the output easier to interpret than V2
- Better demonstrates a driver-assistance style perception pipeline
- Still depends on the accuracy of the detected lane boundaries
- Curved roads remain challenging because the current lane model is still straight-line based



## Limitations
This project is based on traditional computer vision methods and currently has several limitations:
- The detector assumes relatively clear daytime road scenes
- It is sensitive to shadows, faded lane markings, and challenging lighting conditions
- Curved lanes are only approximated by straight boundary lines
- The project has currently been tested on a limited number of videos
- Performance has not yet been evaluated with quantitative metrics


## Future Improvements
Possible next steps for this project include:
- Improve ROI design for different road scenes
- Add color-based filtering for white and yellow lane markings
- Further refine position-based lane candidate selection
- Improve accuracy on curved lanes using curve fitting
- Estimate lane center and vehicle offset
- Improve robustness under shadows and difficult lighting conditions
- Extend testing to multiple road videos
- Add side-by-side comparison between baseline and improved versions
- Introduce evaluation criteria for qualitative or quantitative analysis
- Estimate lane center and vehicle offset


## Tech Stack
- Python
- OpenCV
- NumPy

## Author Notes
This project started as a baseline OpenCV lane detection implementation and was gradually improved to achieve better temporal stability and more consistent results in road videos.

It serves as a traditional computer vision case study and a foundation for future improvements such as curve-aware fitting, lane center estimation, and more robust road scene handling.