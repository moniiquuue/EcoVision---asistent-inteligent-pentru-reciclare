import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
import matplotlib.pyplot as plt
import os

# --- 1. CONFIGURARE ---
DATA_DIR = 'dataset'
IMG_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 15
os.makedirs('plots', exist_ok=True)

# --- 2. PREPARAREA DATELOR ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

validation_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

class_names = list(train_generator.class_indices.keys())
num_classes = len(class_names)
print("Clase detectate:", class_names)

# --- 3. DEFINIRE MODELE ---
def build_custom_cnn(num_classes):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Conv2D(128, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(num_classes, activation='softmax')
    ])
    return model

def build_transfer_learning_model(num_classes):
    base_model = MobileNetV2(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
                             include_top=False,
                             weights='imagenet')
    base_model.trainable = False
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(num_classes, activation='softmax')
    ])
    return model

# --- 4. ANTRENARE CNN SIMPLU ---
print("\n--- Antrenare CNN simplu ---")
cnn_model = build_custom_cnn(num_classes)
cnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
history_cnn = cnn_model.fit(train_generator, epochs=EPOCHS, validation_data=validation_generator)

# --- 5. ANTRENARE TRANSFER LEARNING ---
print("\n--- Antrenare Transfer Learning (MobileNetV2) ---")
tl_model = build_transfer_learning_model(num_classes)
tl_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
                 loss='categorical_crossentropy',
                 metrics=['accuracy'])
history_tl = tl_model.fit(train_generator, epochs=EPOCHS, validation_data=validation_generator)

# --- 6. GRAFICE COMPARATIVE ---
plt.figure(figsize=(12,5))

# Accuracy
plt.subplot(1,2,1)
plt.plot(history_cnn.history['accuracy'], label='CNN Training')
plt.plot(history_cnn.history['val_accuracy'], label='CNN Validation')
plt.plot(history_tl.history['accuracy'], label='TL Training')
plt.plot(history_tl.history['val_accuracy'], label='TL Validation')
plt.title("Comparatie Accuracy")
plt.xlabel("Epoca")
plt.ylabel("Accuracy")
plt.legend()

# Loss
plt.subplot(1,2,2)
plt.plot(history_cnn.history['loss'], label='CNN Training')
plt.plot(history_cnn.history['val_loss'], label='CNN Validation')
plt.plot(history_tl.history['loss'], label='TL Training')
plt.plot(history_tl.history['val_loss'], label='TL Validation')
plt.title("Comparatie Loss")
plt.xlabel("Epoca")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("plots/comparative_plot.png")
plt.show()

# --- 7. SALVARE MODEL TRANSFER LEARNING + ETICHETE ---
tl_model.save('eco_model.h5')
print("Model Transfer Learning salvat ca 'eco_model.h5'")

with open('labels.txt', 'w') as f:
    for cls in class_names:
        f.write(f"{cls}\n")
print("Etichetele claselor au fost salvate in 'labels.txt'")
