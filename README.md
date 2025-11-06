# CUDA Image Processing Project

## Project Description
This project demonstrates batch image processing using CUDA. It processes multiple JPG images using parallel GPU kernels for tasks such as blurring and edge detection. The goal is to showcase scalable image processing on large datasets, as required by the CUDA at Scale assignment.

## How to Compile
Use the provided Makefile to build the project:
```
make
```

## How to Run
Run the program from the command line, specifying input and output directories:
```
./cuda_image_processor --input images/ --output output/ --blur --edge
```

## Example Usage
Processes all JPG images in the `images/` folder and writes results to `output/`.

## Dependencies
- CUDA Toolkit
- OpenCV (for image I/O)

## Data
Sample images are provided in the `images/` folder. You can add more JPG images for batch processing.

## Results & Proof of Execution
Output images and logs will be stored in the `output/` folder and committed to the repository.

## Lessons Learned & Challenges
(To be filled after implementation)

## Performance Metrics
(To be filled after implementation)

## Significant Effort
This project goes beyond basic CUDA examples by supporting batch processing, multiple kernels, and a robust CLI.

