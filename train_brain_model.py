import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =========================
# PATHS
# =========================
TRAIN_DIR = "dataset/brain_detection/Training"
TEST_DIR  = "dataset/brain_detection/Testing"

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10

# =========================
# DATA GENERATORS
# =========================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.1,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'   # IMPORTANT (2 classes)
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

print("Class labels:", train_generator.class_indices)

# =========================
# CNN MODEL
# =========================
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(1, activation='sigmoid')   # Binary output
])

# =========================
# COMPILE
# =========================
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =========================
# TRAIN
# =========================
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=test_generator
)

# =========================
# EVALUATE
# =========================
loss, acc = model.evaluate(test_generator)
print("✅ Test Accuracy:", round(acc * 100, 2), "%")

# =========================
# SAVE MODEL
# =========================
model.save("brain_model.h5")
print("✅ Model saved as brain_model.h5")