from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disables oneDNN optimizations to avoid potential issues with certain operations
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # '2' hides INFO and WARNING; '3' also hides ERROR
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.dummy import DummyClassifier

OUTPUT_DIR = os.path.join(os.getcwd(), "training_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42  # For reproducibility

def set_random_seed(seed: int = RANDOM_STATE):
    """Sets the random seed for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)

def build_cnn_model(input_shape: tuple[int, int, int] = (224, 224, 1)) -> models.Sequential:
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
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(4, activation="softmax") # The softmax layer outputs a probability for each of the 4 classes (0, 1, 2, 3)
    ])
    return cnn

def build_random_forest_model(n_estimators: int = 100) -> RandomForestClassifier:
    """Custom method: Builds a Random Forest Classifier model."""
    rf_model = RandomForestClassifier(n_estimators=n_estimators)
    return rf_model

def train_cnn_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 10,
    batch_size: int = 32,
    validation_split: float = 0.2,
) -> models.Sequential | tf.keras.callbacks.History:
    #before doing anything, check to see if the model's keras file and history csv files exist.
    if Path(OUTPUT_DIR + f'/cnn_classifier_{epochs}_{batch_size}.keras').exists() and Path(OUTPUT_DIR + f"/model_train_history_{epochs}_{batch_size}.csv").exists():
        print(f"Loading existing model for {epochs} epochs and {batch_size} batch size...")
        cnn_model = tf.keras.models.load_model(OUTPUT_DIR + f"/cnn_classifier_{epochs}_{batch_size}.keras")
        history_df = pd.read_csv(OUTPUT_DIR + f"/model_train_history_{epochs}_{batch_size}.csv")
        return cnn_model, history_df
    
    """Custom method: Trains a CNN model to classify brain scans using a index associated class."""
    gpus = tf.config.list_physical_devices('GPU')
    print("Training on:", len(gpus) + " GPU(s)" if gpus else "CPU. You shoud probably pray")
    strategy = tf.distribute.MirroredStrategy()  # Use all available GPUs
    print(f"Building model for {epochs} epochs and {batch_size} batch size...")
    with strategy.scope():
        model = build_cnn_model(input_shape=X_train.shape[1:])
        model.compile(
            optimizer="adam", 
            loss="sparse_categorical_crossentropy", 
            metrics=["accuracy"]
        )
    print("Model built. Starting training...")
    history = model.fit(
        X_train, 
        y_train, 
        epochs=epochs, 
        batch_size=batch_size,
        validation_split=validation_split
    )
    print("Training complete.")
    #save the model and training history
    print(f"Saving model and training history for {epochs} epochs and {batch_size} batch size...")
    model.save(OUTPUT_DIR + f"/cnn_classifier_{epochs}_{batch_size}.keras")
    print("Model saved to:", OUTPUT_DIR + f"/cnn_classifier_{epochs}_{batch_size}.keras")
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(OUTPUT_DIR + f"/model_train_history_{epochs}_{batch_size}.csv", index=False)
    print("Training history saved to:", OUTPUT_DIR + f"/model_train_history_{epochs}_{batch_size}.csv")
    return model, history

def train_random_forest_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    half_size: int = 2, #number of times to shrink the image size by half using max pooling
    n_estimators: int = 100,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Custom method: Shrink the image in size with max pooling, then train a RF to classify scans with the smaller feature set."""
    # shrink the image size first
    image_restrictor = models.Sequential([
        layers.Input(shape=X_train.shape[1:]),
    ])
    for _ in range(half_size):
        image_restrictor.add(layers.MaxPooling2D((2, 2)))
    image_restrictor.add(layers.Flatten())
    
    #shrink the training images
    print("Shrinking training images...")
    X_train_shrunk = image_restrictor.predict(X_train, batch_size=16)
    print("Training images shrunk. New shape:", X_train_shrunk.shape)
    
    #train the random forest model
    print("Training Random Forest Classifier...")
    rf_model = build_random_forest_model(n_estimators=n_estimators)
    rf_model.fit(X_train_shrunk, y_train)
    print("Random Forest training complete.")
    
    return rf_model, image_restrictor

def train_baseline_model(
    #Training scans
    X_train: np.ndarray,
    # Answer key for the randomforest
    y_train: np.ndarray,
) -> tuple[models.Sequential, RandomForestClassifier]:
    
    """Baseline model: dummy model to predict things without training.
    If the model is worse than this, you need to quit your day job"""
    
    # Since we have an equal number of records per class, the baseline model shouldn't predict the most common class
    # Instead, it should predict a random class for each scan. This is the baseline model.
    
    print("Training (*wink* *wink*) baseline model...")
    #use a random generator to predict a random class for each scan in the training set
    baseline_model = DummyClassifier(strategy="uniform")
    baseline_model.fit(X_train.reshape(X_train.shape[0], -1), y_train)
    print("Baseline model training complete.")

    return baseline_model