import cv2
import numpy as np
import tensorflow as tf
from lime import lime_image
from skimage.segmentation import slic
from datetime import datetime
import os

# --- 1. SETĂRI ---
MODEL_PATH = 'eco_model.h5'
IMG_SIZE = (128, 128)
CONFIDENCE_THRESHOLD = 30
HEATMAP_DIR = 'lime_heatmaps'
os.makedirs(HEATMAP_DIR, exist_ok=True)

# --- 2. ÎNCĂRCARE ETICHETE ȘI MODEL ---
with open('labels.txt', 'r') as f:
    class_names = [line.strip() for line in f.readlines()]

model = tf.keras.models.load_model(MODEL_PATH)
print("Model încărcat!")

# --- 3. FUNCȚII AUXILIARE ---
def preprocess_frame(frame):
    img = cv2.resize(frame, IMG_SIZE)
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def predict_for_lime(images):
    """
    Funcție compatibilă cu LIME.
    Primește o listă de imagini și returnează predicțiile modelului.
    """
    imgs = np.array([cv2.resize(img, IMG_SIZE).astype('float32') / 255.0 for img in images])
    preds = model.predict(imgs)
    return preds

def generate_lime_explanation(frame, class_idx):
    """
    Generează și salvează o explicație LIME pentru frame-ul curent.
    """
    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        frame,
        classifier_fn=predict_for_lime,
        top_labels=len(class_names),
        hide_color=0,
        num_samples=500
    )

    temp, mask = explanation.get_image_and_mask(
        class_idx,
        positive_only=True,
        num_features=10,
        hide_rest=False
    )

    heatmap = (mask > 0).astype(np.uint8) * 255
    overlay = cv2.addWeighted(frame, 0.6, cv2.cvtColor(heatmap, cv2.COLOR_GRAY2BGR), 0.4, 0)

    # Salvare heatmap cu timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{HEATMAP_DIR}/lime_{class_names[class_idx]}_{timestamp}.png"
    cv2.imwrite(filename, overlay)
    print(f"Heatmap salvat: {filename}")

    return overlay

# --- 4. PORNIRE CAMERĂ ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Nu pot deschide camera.")
    exit()

print("Apasă 'q' sau 'x' pentru a ieși, 's' pentru heatmap LIME.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Predicție
    processed_img = preprocess_frame(frame)
    preds = model.predict(processed_img, verbose=0)
    confidence = np.max(preds[0]) * 100
    class_idx = np.argmax(preds[0])
    label = class_names[class_idx]

    display_label = label if confidence > CONFIDENCE_THRESHOLD else "Necunoscut"
    color = (0, 255, 0) if confidence > CONFIDENCE_THRESHOLD else (0, 0, 255)
    text = f"{display_label}: {confidence:.2f}%"

    # Afișare info pe ecran
    cv2.rectangle(frame, (0, 0), (500, 100), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(frame, "Apasa 's' pentru heatmap | 'q' sau 'x' pentru iesire", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow('EcoVision - Real Time Detection', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == ord('x'):
        break
    elif key == ord('s'):
        overlay = generate_lime_explanation(frame, class_idx)
        cv2.imshow('LIME Explanation', overlay)

cap.release()
cv2.destroyAllWindows()
