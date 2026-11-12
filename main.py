import pandas as pd
from pathlib import Path

# preprocessing module
from preprocessing.preprocesser import preprocess_data


# get data from folder

training_data_path = "./brainscan_data/Training"
testing_data_path = "./brainscan_data/Testing"

print("Data paths initialized.")

#convert the paths to directory objects for easier manipulation
training_data_dir = Path(training_data_path)
testing_data_dir = Path(testing_data_path)

# using the paths, load each of the four classes as a list of images, and extract the labels from the folder names. The four classes are: glioma, meningioma, pituitary, and no_tumor.
# four sub folders in each data path, one for each class. folder names are class labels.

training_df, testing_df = pd.DataFrame(columns=["image", "label"]), pd.DataFrame(columns=["image", "label"])

#laod up the training data

print("Loading training data...")

for label in training_data_dir.iterdir():
    if label.is_dir():
        for image in label.iterdir():
            training_df.loc[len(training_df)] = {"image": image, "label": label.name}

print("Training data loaded. Total images: ", len(training_df))
print ("First 5 images")
for index in range(5):
    print(training_df.iloc[index])

# Load up the testing data

print("\nLoading testing data...")

for label in testing_data_dir.iterdir():
    if label.is_dir():
        for image in label.iterdir():
            testing_df.loc[len(testing_df)] = {"image": image, "label": label.name}

print("Testing data loaded. Total images: ", len(testing_df))
print ("First 5 images")
for index in range(5):
    print(testing_df.iloc[index])


# Preprocess the images. This loads each path, converts it to grayscale, resizes
# it to 224x224, normalizes pixels to [-1, 1], and returns NumPy arrays.

preprocessed_training_images = preprocess_data(training_df["image"].tolist())
preprocessed_testing_images = preprocess_data(testing_df["image"].tolist())

print("\nPreprocessing complete.")
print("Training array shape:", preprocessed_training_images.shape)
print("Testing array shape:", preprocessed_testing_images.shape)

