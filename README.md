🚗🔍 Bag-of-Visual-Words Image Classification

Using SIFT / ORB / BRISK + K-Means / MeanShift + Multiple Classifiers

This project implements an image classification system using the Bag-of-Visual-Words (BoVW) model.
It supports different feature detectors, clustering methods, and classifiers.
The dataset consists of Bicycles, Motorcycles, and Cars, and the program automatically trains, evaluates, and exports results to Excel.

📂 Project Features

✔ Load images from folders and resize them
✔ Feature extraction using:

SIFT

ORB

BRISK

✔ Clustering using:

K-Means

MeanShift

✔ Bag-of-Visual-Words histogram creation
✔ Classification using:

Decision Tree

KNN

Naive Bayes

SVM

✔ Automatic Train/Test split using splitfolders
✔ Excel export of all train/test metrics

🛠 Requirements
Install required Python packages:
pip install opencv-python
pip install scikit-learn
pip install numpy
pip install pandas
pip install split-folders
pip install openpyxl

📁 Dataset Structure

Your input folder must look like:

BicyclesMotorcyclesCars/
    Bicycles/
        img1.jpg
        img2.jpg
        ...
    Motorcycles/
        img1.jpg
        img2.jpg
        ...
    Cars/
        img1.jpg
        img2.jpg
        ...


The script will automatically split into:

BicyclesMotorcyclesCars/train/
BicyclesMotorcyclesCars/test/

▶ How to Run

Run the script in a Python environment:

python your_script_name.py


The program will ask:

Choose feature detector

1 = SIFT

2 = ORB

3 = BRISK

Choose clustering method

1 = K-Means

2 = MeanShift

Enter train ratio (e.g., 0.6 or 0.8)

Enter test ratio (e.g., 0.4 or 0.2)

🧠 Pipeline Overview
1️⃣ Load images

Convert to grayscale and resize to 200×200.

2️⃣ Extract feature descriptors

Each detector finds keypoints and computes feature vectors.

3️⃣ Create Visual Words

K-Means → fixed number of cluster centers

MeanShift → automatic number based on bandwidth estimation

These centers = "visual vocabulary".

4️⃣ Build histograms

Each image is represented as a BoVW histogram showing how many features fall into each cluster.

5️⃣ Train classifiers

Models trained on histogram vectors:

Decision Tree

KNN

Gaussian Naive Bayes

SVM

6️⃣ Evaluate

Computes:

Accuracy

Precision

Recall

F1 Score

for both Train and Test sets.

7️⃣ Export results

Automatically saves results to:

18390162.xlsx

📊 Output Example

The Excel file contains metrics for all models:

Feature Extraction	Clustering	Classifier	Acc(tr)	Acc(te)	...
SIFT	K-Means	Decision Tree	…	…	…
SIFT	K-Means	KNN	…	…	…
📈 Notes / Tips

SIFT works best but requires OpenCV nonfree versions in older builds.

K-Means is faster; MeanShift is more adaptive but slow.

Good for teaching BoVW and classical computer vision pipelines.