import numpy as np
from sklearn.ensemble import RandomForestClassifier
from tensorflow.keras import layers, models


def build_cnn_feature_extractor(input_shape: tuple[int, int, int] = (224, 224, 1)) -> models.Sequential:
    
    # model.Sequential() will stack the layers in order, passing data
    # from one later to the next.
    cnn = models.Sequential([
    # This defines the shape of the incoming images (224x244 grayscale)
    layers.Input(shape = input_shape), 

    # This will slide filters across the scan to detect edges and tissue textures
    # This used to look at every image 9 pixels at a time, then used relu, a math rule, 
    # to better understand any complex shapes it could see in the images.
    layers.Conv2D(32, (3, 3), activation="relu"),

    #The max pooling is used to shrink the image in half and only keep the strongest features.
    layers.MaxPooling2D((2,2)),
    
    layers.Conv2D(64, (3, 3), activation="relu"),

    # This will average each 2D feature map down to one number,
    # flattening the scane into a 1D list of 64 numbers for the random forest.
    layers.GlobalAveragePooling2D(),
    ])
    return cnn


def train_baseline_model(
    #Training scans
    X_train: np.ndarray,
    # Answer key for the randomforest
    y_train: np.ndarray,
    # Number of decision trees
    n_estimators: int = 100,
    # Reproducibility lock
    random_state: int = 42,
) -> tuple[models.Sequential, RandomForestClassifier]:
    
    """Custom method: Extracts pooled CNN features from training scans and trains the Random Forest."""
    cnn_extractor = build_cnn_feature_extractor(input_shape=X_train.shape[1:])

    # .predict() pushes the images through the CNN to output the flattened feature lists
    print("Extracting pooled CNN features from training scans...")
    X_train_pooled = cnn_extractor.predict(X_train, batch_size=32)

    # RandomForestClassifier() creates the baseline model using 100 decision trees
    print(f"Training Random Forest baseline ({n_estimators} trees)...")
    rf_classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
    )

    # .fit() trains the Random Forest by learning which features match which label (0 or 1)
    rf_classifier.fit(X_train_pooled, y_train)

    print("Training complete.")
    return cnn_extractor, rf_classifier


# Runs only when you execute training.py directly (ignored when imported by teammates)
if __name__ == "__main__":
    # np.random.uniform() and .choice() generate fake scan arrays and labels to test the pipeline
    dummy_X_train = np.random.uniform(-1.0, 1.0, size=(20, 224, 224, 1)).astype(np.float32)
    dummy_y_train = np.random.choice([0, 1], size=20)

    cnn_model, rf_model = train_baseline_model(dummy_X_train, dummy_y_train)

    # .predict() runs 5 sample scans through both trained models to output 0 (No Tumor) or 1 (Tumor)
    sample_features = cnn_model.predict(dummy_X_train[:5])
    sample_preds = rf_model.predict(sample_features)
    print(f"Sample predictions on 5 test scans: {sample_preds}")
