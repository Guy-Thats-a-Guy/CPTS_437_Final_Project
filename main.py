import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import joblib


# preprocessing module
from preprocessing.preprocesser import preprocess_data

# training module
from training import train_baseline_model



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


# Converts string labels into numbers (0, 1, 2, 3)
print("\nEncoding labels...")
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(training_df["label"])
y_test = label_encoder.transform(testing_df["label"])

# Passes newly preprocessed arrays into training function
print("\nStarting model training...")
cnn_model, rf_model = train_baseline_model(
    X_train=preprocessed_training_images, 
    y_train=y_train
)

# Tests the model on the unseen testing data
print("\nExtracting features from testing data...")
X_test_pooled = cnn_model.predict(preprocessed_testing_images, batch_size=16)

print("Making final predictions on testing data...")
test_predictions = rf_model.predict(X_test_pooled)

print("\n---|Model Evaluation|---")
# Compares model's guesses against actual answers
print(classification_report(y_test, test_predictions, target_names=label_encoder.classes_))

# Creates directory for training results if it doesn't exist
output_dir = Path("training_results")
output_dir.mkdir(parents=True, exist_ok=True)

print("\n---|Confusion Matrix|---")
cm = confusion_matrix(y_test, test_predictions)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.title("Tumor Classification Confusion Matrix")
plt.tight_layout()

# Saving Confusion Matrix as .png
plt.savefig(output_dir / "confusion_matrix.png", dpi=300)
print("Saved visual matrix as 'confusion_matrix.png'")

# Exports the models
print("\nSaving models...")
cnn_model.save(output_dir / "cnn_feature_extractor.keras")
joblib.dump(rf_model, output_dir / "rf_tumor_classifier.joblib")
joblib.dump(label_encoder, output_dir / "tumor_label_encoder.joblib")

print("---|Saving complete|---")
