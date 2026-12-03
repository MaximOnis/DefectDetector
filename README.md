**English** | [Українська](README.uk.md)
## DefectDetector
DefectDetector is a desktop application for detecting defects in images of geometric shapes using computer vision and a neural network.

The application compares a test image with a defect-free reference image, generates features based on differences in pixel intensities across the image’s cells, and feeds them into a trained machine learning model. The analysis results are displayed in a graphical interface with markings indicating the shapes in which defects were detected.
## Features
- Uploading a test image and a reference image.
- Searching for geometric shapes in the image.
- Analyzing shapes using pixel intensity.
- Classifying shapes using an MLP model.
- Displaying the results with frames around shapes where defects were detected.
- Displaying information about the model and the results of its evaluation.
- Saving the processed image in PNG, JPG, and BMP formats.
## Technologies
- Python — primary programming language.
- PyQt6 — graphical user interface.
- OpenCV — image processing and contour detection.
- NumPy — computations and feature extraction.
- scikit-learn — training and using an MLP classifier.
- Joblib — saving and loading the trained model.
## Requirements
- Python 3.10 or later.
- A reference image without defects.
- A trained model (model.joblib) located in the directory specified by the application.

## How It Works
1. A test image and a corresponding defect-free image are loaded.
2. Regions containing geometric shapes are identified in the reference image.
3. For each shape, an analysis region is defined, and the difference between the test image and the reference image is calculated.
4. The shape’s area is divided into cells. For each cell, intensity characteristics are calculated, which form the feature vector.
5. The trained MLP model determines whether the shape contains a defect.
6. The classification results are displayed on the image using bounding boxes.
## Project Structure
- main.py — launches the application.
- UI/ — graphical user interface components.
- InferenceEngine — logic for image analysis and interaction with the model.
- Data_loader.py — data preparation and loading.
- model.joblib — the saved, trained model.

## Example
<img width=48% height=48% alt="image" src="https://github.com/user-attachments/assets/86a3ffdb-f38c-475f-aa83-63812b2414f5" />
<img width=48% height=48% alt="image" src="https://github.com/user-attachments/assets/cac15d90-b73a-484d-8c39-bfe65268a3fb" />



  

