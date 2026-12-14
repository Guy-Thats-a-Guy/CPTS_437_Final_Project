import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import joblib
import os
# preprocessing module
print("Importing preprocessing module...")
from preprocessing.preprocesser import preprocess_data

# training module
print("Importing training module...")
from training import build_random_forest_model, train_baseline_model, train_random_forest_model

# get data from folder

TRAINING_DATA_PATH = "./brainscan_data/Training"
TESTING_DATA_PATH  = "./brainscan_data/Testing"

#convert the paths to directory objects for easier manipulation
TR_DIR = Path(TRAINING_DATA_PATH)
TE_DIR = Path(TESTING_DATA_PATH)

OUTPUT_DIR = Path("training_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# using the paths, load each of the four classes as a list of images, and extract the labels from the folder names. The four classes are: glioma, meningioma, pituitary, and no_tumor.
# four sub folders in each data path, one for each class. folder names are class labels.

training_df, testing_df = pd.DataFrame(columns=["image", "label"]), pd.DataFrame(columns=["image", "label"])

#easy reference to the two datasets
datasets = {"training": (training_df, TR_DIR), "testing": (testing_df, TE_DIR)}

#laod up the training data

for name, (df, data_dir) in datasets.items():
    print(f"Loading {name} data...")
    for label, image in [(label, image) for label in data_dir.iterdir() for image in label.iterdir()]:
        print(f"image: {str(image).split('\\')[-1]}, label: {label.name:30}", end="\r", flush=True)
        df.loc[len(df)] = {"image": image, "label": label.name}
    print("Done! images loaded:", len(training_df), f"{" ":<30}")

#preprocess the images

preprocessed_training_images = preprocess_data(training_df["image"].tolist())
preprocessed_testing_images = preprocess_data(testing_df["image"].tolist())

print("\nPreprocessing complete.")
print("Training shape:", preprocessed_training_images.shape)
print("Testing shape:", preprocessed_testing_images.shape)

# Converts string labels into numbers (0, 1, 2, 3)
print("\nEncoding labels...")
if (OUTPUT_DIR / "label_encoder.joblib").exists():
    print("Loading existing label encoder...")
    label_encoder = joblib.load(OUTPUT_DIR / "tumor_label_encoder.joblib")
else:
    print("Creating new label encoder...")
    label_encoder = LabelEncoder()
    print("\nEncoder built. Saving label encoder...\n")
    joblib.dump(label_encoder, OUTPUT_DIR / "tumor_label_encoder.joblib")
    
print("Encoding labels...")
y_train = label_encoder.fit_transform(training_df["label"])
y_test = label_encoder.transform(testing_df["label"])
print("Encoding complete.")
print("Classes:", label_encoder.classes_)

#check to see if the model has already been trained and saved.
cnn_model, history_df = train_baseline_model(preprocessed_training_images, y_train)
    
rf_model, image_restrictor = train_random_forest_model(preprocessed_training_images, y_train)
    
# Tests the model on the unseen testing data
print("\nTesting the CNN model on unseen data...")
test_predictions = cnn_model.predict(preprocessed_testing_images, batch_size=16)

#convert from probabilities to class labels
test_predictions = test_predictions.argmax(axis=1)

print("Testing the Random Forest model on unseen data...")
X_test_shrunk = image_restrictor.predict(preprocessed_testing_images)
rf_test_predictions = rf_model.predict(X_test_shrunk)

print("\n---|Model Evaluation|---")
# Compares model's guesses against actual answers
print(classification_report(y_test, test_predictions, target_names=label_encoder.classes_))
print("\n---|Random Forest Model Evaluation|---")
print(classification_report(y_test, rf_test_predictions, target_names=label_encoder.classes_))

# Creates directory for training results if it doesn't exist
print("\n---|Confusion Matrix|---")
cm = confusion_matrix(y_test, test_predictions)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.title("Tumor Classification Confusion Matrix")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300)
print("Saved visual matrix as 'confusion_matrix.png'")

cm_rf = confusion_matrix(y_test, rf_test_predictions)
disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf, display_labels=label_encoder.classes_)
disp_rf.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.title("Random Forest Tumor Classification Confusion Matrix")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "rf_confusion_matrix.png", dpi=300)
print("Saved visual matrix as 'rf_confusion_matrix.png'")

# Saving Confusion Matrix as .png
