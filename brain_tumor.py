import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# =========================
# PATHS (DO NOT CHANGE)
# =========================
TRAIN_DIR = "dataset/Training"
TEST_DIR  = "dataset/Testing"

# =========================
# HYPERPARAMETERS
# =========================
IMG_SIZE = 224        # MobileNetV2 requirement
BATCH_SIZE = 16
EPOCHS = 10

# =========================
# DATA GENERATORS
# =========================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    rescale=1./255
)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

print("Class labels:", train_generator.class_indices)

# =========================
# LOAD PRETRAINED MODEL
# =========================
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# =========================
# BUILD FINAL MODEL
# =========================
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(4, activation='softmax')   # 4 classes
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =========================
# TRAIN MODEL
# =========================
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=test_generator
)

# =========================
# EVALUATE MODEL
# =========================
loss, accuracy = model.evaluate(test_generator)
print("✅ Test Accuracy:", round(accuracy * 100, 2), "%")

# =========================
# SAVE MODEL
# =========================
model.save("brain_tumor_model.h5")
print("✅ Model saved as brain_tumor_model.h5")

# =========================
# PLOT ACCURACY
# =========================
plt.figure(figsize=(6,4))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Transfer Learning (MobileNetV2) Accuracy")
plt.show()
# python -m streamlit run app.py
