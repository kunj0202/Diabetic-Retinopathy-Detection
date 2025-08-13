import os
import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.applications import InceptionV3
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import tensorflow as tf

# Constants
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
MODEL_PATH = "dr_inceptionv3_model_2.h5"
CSV_PATH = "C:/Users/kunjs/OneDrive/Desktop/aptos2019-blindness-detection/train_binary.csv"
IMAGE_DIR = "C:/Users/kunjs/OneDrive/Desktop/aptos2019-blindness-detection/train_images"

# Load and preprocess dataset
def load_dataset(csv_path, image_dir):
    df = pd.read_csv(csv_path)
    images, labels = [], []
    for idx, row in df.iterrows():
        img_path = os.path.join(image_dir, row['id_code'] + ".png")
        try:
            img = cv2.imread(img_path)
            if img is None:
                raise FileNotFoundError(f"Image not found: {img_path}")
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(row['binary_diagnosis'])
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
    X = np.array(images) / 255.0
    y = np.array(labels)
    return train_test_split(X, y, test_size=0.2, random_state=42)

# Build InceptionV3 model
def build_model():
    base_model = InceptionV3(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    
    # Freeze only the early layers
    for layer in base_model.layers[:-50]:
        layer.trainable = False
    for layer in base_model.layers[-50:]:
        layer.trainable = True

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=base_model.input, outputs=output)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), 
                  loss='binary_crossentropy', 
                  metrics=['accuracy'])
    return model


# Train model
def train_model():
    X_train, X_test, y_train, y_test = load_dataset(CSV_PATH, IMAGE_DIR)

    datagen = ImageDataGenerator(
        rotation_range=30,
        zoom_range=0.2,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    datagen.fit(X_train)

    model = build_model()

    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

    model.fit(datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
              validation_data=(X_test, y_test),
              epochs=EPOCHS,
              callbacks=[early_stop, lr_scheduler])

    model.save(MODEL_PATH)
    y_pred = (model.predict(X_test) > 0.5).astype("int32")
    print(classification_report(y_test, y_pred))
    print(f"Model saved to {MODEL_PATH}")

# Predict a single image
def predict_image(image_path):
    model = load_model(MODEL_PATH)
    try:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Image not found or invalid format")
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)) / 255.0
        img = np.expand_dims(img, axis=0)
        prediction = model.predict(img)[0][0]
        return f"DR PRESENT ({prediction:.2f})" if prediction > 0.5 else f"NO DR ({prediction:.2f})"
    except Exception as e:
        return f"Error: {e}"

# Main
if __name__ == "__main__":
    '''print("Starting training...")
    train_model()'''

    # Example prediction
    test_img_path = "C:/Users/kunjs/OneDrive/Desktop/aptos2019-blindness-detection/Fundus_photograph_of_normal_right_eye.jpg"
    print("Prediction for the image:", predict_image(test_img_path))
