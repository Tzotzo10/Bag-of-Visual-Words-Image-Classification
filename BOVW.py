import cv2
import os
from sklearn.cluster import MiniBatchKMeans #KMeans
from sklearn.cluster import MeanShift #MeanShift
from sklearn.cluster import estimate_bandwidth #estimate bandwidth for Meanshift
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd

#IMPORTANT NEEDED TO SPLIT THE FOLDER INTO GIVEN PERCENTAGES
#pip install split folders
#IMPORTANT NEEDED TO PASS OUTPUT TO EXCEL
#pip install openpyxl
import splitfolders

#LINKS
#CARS: https://images.cv/category/nissan
#BICYCLES: https://images.cv/category/bicycle
#MOTORCYCLES: https://images.cv/category/motorcycle

# return a dictionary that holds all images category by category.
def load_images_from_folder(folder, inputImageSize):
    images = {}
    for filename in os.listdir(folder):
        category = []
        path = folder + "/" + filename
        for cat in os.listdir(path):
            img = cv2.imread(path + "/" + cat)
            #print(' .. parsing image', cat)
            if img is not None:
                # grayscale it
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                #resize it, if necessary
                img = cv2.resize(img, (inputImageSize[0], inputImageSize[1]))

                category.append(img)
        images[filename] = category
        print(' . Finished parsing images from:', folder)
    return images


# Creates descriptors using an approach of your choise. e.g. ORB, SIFT, SURF, FREAK, MOPS, etc
# Takes one parameter that is images dictionary
# Return an array whose first index holds the decriptor_list without an order
# And the second index holds the sift_vectors dictionary which holds the descriptors but this is seperated class by class
def detector_features(images, FD):
    print(' . start detecting points and calculating features for a given image set')
    detector_vectors = {}
    descriptor_list = []
    if FD==1:
        detectorToUse = cv2.SIFT_create()
    elif FD==2:
        detectorToUse = cv2.ORB_create()
    elif FD==3:
        detectorToUse = cv2.BRISK_create()
    for nameOfCategory, availableImages in images.items():
        print(' . we are in category:', nameOfCategory )
        features = []
        tmpImgCounter = 1
        for img in availableImages: # reminder: val
            kp, des = detectorToUse.detectAndCompute(img, None)
            print (' .. image {:d} contributed:'.format(tmpImgCounter), str(len(kp)), ' points of interest')
            tmpImgCounter += 1
            if des is None:
                print(' .. WARNING: image {:d} cannot be used'.format(tmpImgCounter))
            else:
                descriptor_list.extend(des)
                features.append(des)
        detector_vectors[nameOfCategory] = features
        print(' . finished detecting points and calculating features for a given image set')
    return [descriptor_list, detector_vectors] # be aware of the []! this is ONE output as a list


# A k-means clustering algorithm who takes 2 parameter which is number
# of cluster(k) and the other is descriptors list(unordered 1d array)
# Returns an array that holds central points.
def kmeansVisualWordsCreation(k, descriptor_list):
    print(' . calculating central points for the existing feature values.')
    #kmeansModel = KMeans(n_clusters = k, n_init=10)
    batchSize = np.ceil(descriptor_list.__len__()/50).astype('int')
    kmeansModel = MiniBatchKMeans(n_clusters=k, batch_size=batchSize, verbose=0)
    kmeansModel.fit(descriptor_list)
    visualWords = kmeansModel.cluster_centers_ # a.k.a. centers of reference
    print(' . done calculating central points for the given feature set.')
    return visualWords, kmeansModel

def MeanShiftVisualWordsCreation(descriptor_list):
    print(' . calculating central points for the existing feature values.')
    bd = estimate_bandwidth(descriptor_list, quantile = 0.3, n_samples=500)
    MeanShiftModel = MeanShift(bandwidth=bd, bin_seeding=True)
    MeanShiftModel.fit(descriptor_list)
    visualWords = MeanShiftModel.cluster_centers_ # a.k.a. centers of reference
    print(' . done calculating central points for the given feature set.')
    return visualWords, MeanShiftModel

#Creation of the histograms. To create our each image by a histogram. We will create a vector of k values for each
# image. For each keypoints in an image, we will find the nearest center, defined using training set
# and increase by one its value
def mapFeatureValsToHistogram (DataFeaturesByClass, visualWords, TrainedModel):
    #depenting on the approach you may not need to use all inputs
    histogramsList = []
    targetClassList = []
    numberOfBinsPerHistogram = visualWords.shape[0]

    for categoryIdx, featureValues in DataFeaturesByClass.items():
        for tmpImageFeatures in featureValues: #yes, we check one by one the values in each image for all images
            tmpImageHistogram = np.zeros(numberOfBinsPerHistogram)
            tmpIdx = list(TrainedModel.predict(tmpImageFeatures.astype('float')))
            clustervalue, visualWordMatchCounts = np.unique(tmpIdx, return_counts=True)
            tmpImageHistogram[clustervalue] = visualWordMatchCounts
            # do not forget to normalize the histogram values
            numberOfDetectedPointsInThisImage = tmpIdx.__len__()
            tmpImageHistogram = tmpImageHistogram/numberOfDetectedPointsInThisImage

            #now update the input and output coresponding lists
            histogramsList.append(tmpImageHistogram)
            targetClassList.append(categoryIdx)

    return histogramsList, targetClassList

#here we run the code
#Choose how the program will run
FD = int(input("Choose a feature detector. 1 for SIFT, 2 for ORB or 3 for BRISK\n"))
CA = int(input("Choose a cluster algorithm. 1 for K-means or 2 for MeanShift\n"))

#define a fixed image size to work with
inputImageSize = [200, 200, 3] #define the FIXED size that CNN will have as input

Split_ratio_Train = float(input("Enter a ratio (percentage) in float ex. 0.6 or 0.8 for the train folder\n"))
Split_ratio_Test = float(input("Enter a ratio (percentage) in float ex. 0.4 or 0.2 for the test folder\n"))
splitfolders.ratio('BicyclesMotorcyclesCars', output="BicyclesMotorcyclesCars", seed=1337, ratio=(Split_ratio_Train, 0.0, Split_ratio_Test))

#define the path to train and test files
TrainImagesFilePath = 'G:/uni/ongoing/8/ComputerVision/lab/erg1/BicyclesMotorcyclesCars/train'
TestImagesFilePath = 'G:/uni/ongoing/8/ComputerVision/lab/erg1/BicyclesMotorcyclesCars/test'

#load the train images
trainImages = load_images_from_folder(TrainImagesFilePath, inputImageSize)  # take all images category by category for train set

#calculate points and descriptor values per image
trainDataFeatures = detector_features(trainImages, FD)
# Takes the descriptor list which is unordered one
TrainDescriptorList = trainDataFeatures[0]

#create the central points for the histograms using k means.
#here we use a rule of the thumb to create the expected number of cluster centers
numberOfClasses = trainImages.__len__() #retrieve num of classes from dictionary
possibleNumOfCentersToUse = 10 * numberOfClasses
if CA==1:
    visualWords, TrainedKmeansModel = kmeansVisualWordsCreation(possibleNumOfCentersToUse, TrainDescriptorList)
elif CA==2:
    visualWords, TrainedMeanShiftModel = MeanShiftVisualWordsCreation(TrainDescriptorList)

# Takes the sift feature values that is seperated class by class for train data, we need this to calculate the histograms
trainBoVWFeatureVals = trainDataFeatures[1]

#create the train input train output format
if CA==1:
    trainHistogramsList, trainTargetsList = mapFeatureValsToHistogram(trainBoVWFeatureVals, visualWords, TrainedKmeansModel)
elif CA==2:
    trainHistogramsList, trainTargetsList = mapFeatureValsToHistogram(trainBoVWFeatureVals, visualWords, TrainedMeanShiftModel)
#X_train = np.asarray(trainHistogramsList)
#X_train = np.concatenate(trainHistogramsList, axis=0)
X_train = np.stack(trainHistogramsList, axis= 0)

# Convert Categorical Data For Scikit-Learn
from sklearn import preprocessing

# Create a label (category) encoder object
labelEncoder = preprocessing.LabelEncoder()
labelEncoder.fit(trainTargetsList)
#convert the categories from strings to names
y_train = labelEncoder.transform(trainTargetsList)


# train and evaluate the classifiers
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier()
knn.fit(X_train, y_train)
print('Accuracy of K-NN classifier on training set: {:.2f}'.format(knn.score(X_train, y_train)))


from sklearn.tree import DecisionTreeClassifier
clf = DecisionTreeClassifier().fit(X_train, y_train)
print('Accuracy of Decision Tree classifier on training set: {:.2f}'.format(clf.score(X_train, y_train)))


from sklearn.naive_bayes import GaussianNB
gnb = GaussianNB()
gnb.fit(X_train, y_train)
print('Accuracy of GNB classifier on training set: {:.2f}'.format(gnb.score(X_train, y_train)))


from sklearn.svm import SVC
svm = SVC()
svm.fit(X_train, y_train)
print('Accuracy of SVM classifier on training set: {:.2f}'.format(svm.score(X_train, y_train)))

# ----------------------------------------------------------------------------------------
#now run the same things on the test data.
# DO NOT FORGET: you use the same visual words, created using training set.

#clear some space
del trainImages, trainBoVWFeatureVals, trainDataFeatures, TrainDescriptorList

#load the test images
testImages = load_images_from_folder(TestImagesFilePath, inputImageSize)  # take all images category by category for train set

#calculate points and descriptor values per image
testDataFeatures = detector_features(testImages, FD)

# Takes the sift feature values that is seperated class by class for train data, we need this to calculate the histograms
testBoVWFeatureVals = testDataFeatures[1]

#create the test input / test output format
if CA==1:
    testHistogramsList, testTargetsList = mapFeatureValsToHistogram(testBoVWFeatureVals, visualWords, TrainedKmeansModel)
elif CA==2:
    testHistogramsList, testTargetsList = mapFeatureValsToHistogram(testBoVWFeatureVals, visualWords, TrainedMeanShiftModel)
#testHistogramsList, testTargetsList = mapFeatureValsToHistogram(testBoVWFeatureVals, TrainedMeanShiftModel)
X_test = np.array(testHistogramsList)
y_test = labelEncoder.transform(testTargetsList)

#classification tree
# predict outcomes for test data and calculate the test scores
y_pred_train = clf.predict(X_train)
y_pred_test = clf.predict(X_test)
#calculate the scores
DT_acc_train = accuracy_score(y_train, y_pred_train)
DT_acc_test = accuracy_score(y_test, y_pred_test)
DT_pre_train = precision_score(y_train, y_pred_train, average='macro', zero_division=1)
DT_pre_test = precision_score(y_test, y_pred_test, average='macro', zero_division=1)
DT_rec_train = recall_score(y_train, y_pred_train, average='macro', zero_division=1)
DT_rec_test = recall_score(y_test, y_pred_test, average='macro', zero_division=1)
DT_f1_train = f1_score(y_train, y_pred_train, average='macro', zero_division=1)
DT_f1_test = f1_score(y_test, y_pred_test, average='macro', zero_division=1)

#print the scores
print('')
print(' Printing performance scores:')
print('')

print('Accuracy scores of Decision Tree classifier are:',
      'train: {:.2f}'.format(DT_acc_train), 'and test: {:.2f}.'.format(DT_acc_test))
print('Precision scores of Decision Tree classifier are:',
      'train: {:.2f}'.format(DT_pre_train), 'and test: {:.2f}.'.format(DT_pre_test))
print('Recall scores of Decision Tree classifier are:',
      'train: {:.2f}'.format(DT_rec_train), 'and test: {:.2f}.'.format(DT_rec_test))
print('F1 scores of Decision Tree classifier are:',
      'train: {:.2f}'.format(DT_f1_train), 'and test: {:.2f}.'.format(DT_f1_test))
print('')

# knn predictions
#now check for both train and test data, how well the model learned the patterns
y_pred_train = knn.predict(X_train)
y_pred_test = knn.predict(X_test)
#calculate the scores
KNN_acc_train = accuracy_score(y_train, y_pred_train)
KNN_acc_test = accuracy_score(y_test, y_pred_test)
KNN_pre_train = precision_score(y_train, y_pred_train, average='macro', zero_division=1)
KNN_pre_test = precision_score(y_test, y_pred_test, average='macro', zero_division=1)
KNN_rec_train = recall_score(y_train, y_pred_train, average='macro', zero_division=1)
KNN_rec_test = recall_score(y_test, y_pred_test, average='macro', zero_division=1)
KNN_f1_train = f1_score(y_train, y_pred_train, average='macro', zero_division=1)
KNN_f1_test = f1_score(y_test, y_pred_test, average='macro', zero_division=1)

#print the scores
print('Accuracy scores of K-NN classifier are:',
      'train: {:.2f}'.format(KNN_acc_train), 'and test: {:.2f}.'.format(KNN_acc_test))
print('Precision scores of Logistic regression classifier are:',
      'train: {:.2f}'.format(KNN_pre_train), 'and test: {:.2f}.'.format(KNN_pre_test))
print('Recall scores of K-NN classifier are:',
      'train: {:.2f}'.format(KNN_rec_train), 'and test: {:.2f}.'.format(KNN_rec_test))
print('F1 scores of K-NN classifier are:',
      'train: {:.2f}'.format(KNN_f1_train), 'and test: {:.2f}.'.format(KNN_f1_test))
print('')


#naive Bayes
# now check for both train and test data, how well the model learned the patterns
y_pred_train = gnb.predict(X_train)
y_pred_test = gnb.predict(X_test)
# calculate the scores
NB_acc_train = accuracy_score(y_train, y_pred_train)
NB_acc_test = accuracy_score(y_test, y_pred_test)
NB_pre_train = precision_score(y_train, y_pred_train, average='macro', zero_division=1)
NB_pre_test = precision_score(y_test, y_pred_test, average='macro', zero_division=1)
NB_rec_train = recall_score(y_train, y_pred_train, average='macro', zero_division=1)
NB_rec_test = recall_score(y_test, y_pred_test, average='macro', zero_division=1)
NB_f1_train = f1_score(y_train, y_pred_train, average='macro', zero_division=1)
NB_f1_test = f1_score(y_test, y_pred_test, average='macro', zero_division=1)

# print the scores
print('Accuracy scores of GNB classifier are:',
      'train: {:.2f}'.format(NB_acc_train), 'and test: {:.2f}.'.format(NB_acc_test))
print('Precision scores of GBN classifier are:',
      'train: {:.2f}'.format(NB_pre_train), 'and test: {:.2f}.'.format(NB_pre_test))
print('Recall scores of GNB classifier are:',
      'train: {:.2f}'.format(NB_rec_train), 'and test: {:.2f}.'.format(NB_rec_test))
print('F1 scores of GNB classifier are:',
      'train: {:.2f}'.format(NB_f1_train), 'and test: {:.2f}.'.format(NB_f1_test))
print('')


#support vector machines
# now check for both train and test data, how well the model learned the patterns
y_pred_train = svm.predict(X_train)
y_pred_test = svm.predict(X_test)
# calculate the scores
SVM_acc_train = accuracy_score(y_train, y_pred_train)
SVM_acc_test = accuracy_score(y_test, y_pred_test)
SVM_pre_train = precision_score(y_train, y_pred_train, average='macro', zero_division=1)
SVM_pre_test = precision_score(y_test, y_pred_test, average='macro', zero_division=1)
SVM_rec_train = recall_score(y_train, y_pred_train, average='macro', zero_division=1)
SVM_rec_test = recall_score(y_test, y_pred_test, average='macro', zero_division=1)
SVM_f1_train = f1_score(y_train, y_pred_train, average='macro', zero_division=1)
SVM_f1_test = f1_score(y_test, y_pred_test, average='macro', zero_division=1)

# print the scores
print('Accuracy scores of SVM classifier are:',
      'train: {:.2f}'.format(SVM_acc_train), 'and test: {:.2f}.'.format(SVM_acc_test))
print('Precision scores of SVM classifier are:',
      'train: {:.2f}'.format(SVM_pre_train), 'and test: {:.2f}.'.format(SVM_pre_test))
print('Recall scores of SVM classifier are:',
      'train: {:.2f}'.format(SVM_rec_train), 'and test: {:.2f}.'.format(SVM_rec_test))
print('F1 scores of SVM classifier are:',
      'train: {:.2f}'.format(SVM_f1_train), 'and test: {:.2f}.'.format(SVM_f1_test))
print('')

if FD==1:
    FE="SIFT"
elif FD==2:
    FE="ORB"
elif FD==3:
    FE="BRISK"
    
if CA==1:
    CD="K-Means"
elif CA==2:
    CD="MeanShift"

# Automatic export to excel
#Produces one excel at a time. It differs bepending on the feature detector used and clustering algorithm. It is overwrited every time the code runs.
#If its needed to keep all files it is recomended to keep copies in another folder or path.
scores = {
    'Feature Extraction': [FE, FE, FE, FE],
    'Clustering Detection': [CD, CD, CD, CD],
    'Classifier': ['Decision Tree', 'KNN', 'Naive Bayes', 'SVM'],
    'Train Ratio': [Split_ratio_Train * 100, Split_ratio_Train * 100, Split_ratio_Train * 100, Split_ratio_Train * 100],
    'Accuracy (tr)': [DT_acc_train, KNN_acc_train, NB_acc_train, SVM_acc_train],
    'Precision (tr)': [DT_pre_train, KNN_pre_train, NB_pre_train, SVM_pre_train],
    'Recall (tr)': [DT_rec_train, KNN_rec_train, NB_rec_train, SVM_rec_train],
    'F1 Score (tr)': [DT_f1_train, KNN_f1_train, NB_f1_train, SVM_f1_train],
    'Accuracy (te)': [DT_acc_test, KNN_acc_test, NB_acc_test, SVM_acc_test],
    'Precision (te)': [DT_pre_test, KNN_pre_test, NB_pre_test, SVM_pre_test],
    'Recall (te)': [DT_rec_test, KNN_rec_test, NB_rec_test, SVM_rec_test],
    'F1 Score (te)': [DT_f1_test, KNN_f1_test, NB_f1_test, SVM_f1_test]
}
df = pd.DataFrame(scores, columns=['Feature Extraction', 'Clustering Detection', 'Classifier', 'Train Ratio',
                                   'Accuracy (tr)', 'Precision (tr)', 'Recall (tr)', 'F1 Score (tr)',
                                   'Accuracy (te)',
                                   'Precision (te)', 'Recall (te)', 'F1 Score (te)'])
df.to_excel('18390162.xlsx')
print("Done")