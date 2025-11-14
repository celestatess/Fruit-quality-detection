import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from ultralytics import YOLO
from tensorflow.keras.models import Model

# --- Configuration ---
IMG_SIZE = 224
NUM_CLASSES = 3
MODEL_PATH = 'quality_model.keras'
YOLO_MODEL_PATH = 'yolov8n.pt'  # Replace with 'my_best_detector.pt' after custom YOLO training
CLASSES_PATH = 'class_names.txt'
CONFIDENCE_THRESHOLD = 0.30

# Known fruits for filtering YOLO outputs
KNOWN_FRUITS = ['apple', 'banana', 'lemon', 'orange', 'pomegranate', 'guava', 'lime']

# Helper list for mapping model output index to labels
QUALITY_NAMES = ['BAD', 'NORMAL', 'GOOD']

# Quality verdict mapping
QUALITY_MAP = {
    'GOOD': {'verdict': 'Good to eat (good for consumption)', 'color': (0, 255, 0)},
    'NORMAL': {'verdict': 'Eat soon', 'color': (255, 255, 0)},
    'BAD': {'verdict': 'Bad to eat (not preferred for consumption)', 'color': (0, 0, 255)},
}

# --- NEW: Shelf Life Data ---
# Estimated shelf life (in days) based on detected quality
# Format: { 'fruit': { 'QUALITY': {'days': (current), 'max_days': (total)} } }
# These are estimates for demonstration purposes.
SHELF_LIFE_DATA = {
    'apple': {
        'GOOD': {'days': 7, 'max_days': 8},
        'NORMAL': {'days': 3, 'max_days': 8},
        'BAD': {'days': 0, 'max_days': 8}
    },
    'banana': {
        'GOOD': {'days': 5, 'max_days': 7},
        'NORMAL': {'days': 2, 'max_days': 7},
        'BAD': {'days': 0, 'max_days': 7}
    },
    'lemon': {
        'GOOD': {'days': 14, 'max_days': 10},
        'NORMAL': {'days': 7, 'max_days': 10},
        'BAD': {'days': 1, 'max_days': 10}
    },
    'orange': {
        'GOOD': {'days': 14, 'max_days': 10},
        'NORMAL': {'days': 7, 'max_days': 10},
        'BAD': {'days': 1, 'max_days': 10}
    },
    'pomegranate': {
        'GOOD': {'days': 10, 'max_days': 14},
        'NORMAL': {'days': 4, 'max_days': 14},
        'BAD': {'days': 0, 'max_days': 14}
    },
    'guava': {
        'GOOD': {'days': 4, 'max_days': 5},
        'NORMAL': {'days': 2, 'max_days': 5},
        'BAD': {'days': 0, 'max_days': 5}
    },
    'lime': {
        'GOOD': {'days': 14, 'max_days': 10},
        'NORMAL': {'days': 7, 'max_days': 10},
        'BAD': {'days': 1, 'max_days': 10}
    }
}
# --- END NEW ---

# --- Load Models ---
@st.cache_resource
def load_classification_model():
    """Load the classification and detection models once."""
    try:
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
            include_top=False,
            weights=None
        )

        x = base_model.output
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dense(256, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        x = tf.keras.layers.Dense(128, activation='relu')(x)
        predictions = tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)

        model = Model(inputs=base_model.input, outputs=predictions)
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        model.load_weights(MODEL_PATH)

        with open(CLASSES_PATH, "r") as f:
            class_names_full = [line.strip() for line in f.readlines()]

        yolo_model = YOLO(YOLO_MODEL_PATH)
        st.success(" All models and resources loaded successfully!")
        return model, class_names_full, yolo_model

    except Exception as e:
        st.error(f"FATAL ERROR LOADING RESOURCES: Check if '{MODEL_PATH}', '{CLASSES_PATH}', and '{YOLO_MODEL_PATH}' are in the folder.")
        st.error(f"Error details: {e}")
        st.stop()

# Load once
model, class_names_full, yolo_model = load_classification_model()

# --- Streamlit Page Setup ---
st.set_page_config(page_title="AI Fruit Quality Detector", layout="wide", initial_sidebar_state="expanded")
st.title(" AI Fruit Quality Detection System")
st.markdown("---")

col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("Camera Snapshot Section ")
    st.markdown("Use your camera to Take Photo. The image will be analyzed once for fruit quality.")

    captured_image = st.camera_input("Take a picture of the fruit")
    image_container = st.container()

    if captured_image is not None:
        status_placeholder = st.empty()
        status_placeholder.info("Analyzing...")

        try:
            image = Image.open(captured_image).convert('RGB')
            img_np = np.array(image)
            img = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            results = yolo_model(img, verbose=False, imgsz=480)
            current_frame_detections = []

            for r in results:
                boxes = r.boxes.xyxy.cpu().numpy().astype(int)
                yolo_class_ids = r.boxes.cls.cpu().numpy().astype(int)
                yolo_class_names = r.names

                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = box
                    cropped_img_cv = img[y1:y2, x1:x2]

                    if cropped_img_cv.size == 0 or (x2 - x1) < 10 or (y2 - y1) < 10:
                        continue

                    yolo_id = yolo_class_ids[i]
                    fruit_raw_yolo = yolo_class_names.get(yolo_id, "FRUIT").lower()

                    # Check if detected object is known fruit
                    if fruit_raw_yolo in KNOWN_FRUITS:
                        fruit_raw = fruit_raw_yolo
                        is_known = True
                    else:
                        fruit_raw = "FOREIGN OBJECT"
                        is_known = False

                    # ------------------------------------------------
                    # If known fruit → run quality classification
                    # ------------------------------------------------
                    if is_known:
                        try:
                            img_array = cv2.resize(cropped_img_cv, (IMG_SIZE, IMG_SIZE))
                            img_array = tf.keras.utils.img_to_array(img_array) / 255.0
                            img_array = np.expand_dims(img_array, axis=0)

                            predictions = model.predict(img_array, verbose=0)[0]
                            top_idx = np.argmax(predictions)
                            confidence = predictions[top_idx] * 100

                            if confidence >= 80.0:
                                quality = 'GOOD'
                            elif confidence > 50.0:
                                quality = 'NORMAL'
                            else:
                                quality = 'BAD'

                            verdict_info = QUALITY_MAP.get(quality, {'verdict': 'Analyzing...', 'color': (100, 100, 100)})
                            color = verdict_info['color']
                            verdict_text = verdict_info['verdict']

                            # --- MODIFIED: Get Shelf Life Info ---
                            # Get shelf life data, with a safe fallback
                            default_shelf = {'days': 0, 'max_days': 1}
                            shelf_info = SHELF_LIFE_DATA.get(fruit_raw, {}).get(quality, default_shelf)
                            
                            shelf_days = shelf_info['days']
                            shelf_max_days = shelf_info['max_days']
                            # Calculate percentage for the progress bar, handle divide-by-zero
                            shelf_percentage = (shelf_days / shelf_max_days) if shelf_max_days > 0 else 0 
                            # --- END MODIFIED ---

                            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                            text_label = f"{fruit_raw.capitalize()} - {quality} ({confidence:.1f}%)"
                            cv2.putText(img, text_label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                            cv2.putText(img, verdict_text, (x1, y2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                            # --- MODIFIED: Add shelf data to the dictionary ---
                            current_frame_detections.append({
                                'fruit': fruit_raw.capitalize(),
                                'quality': quality,
                                'confidence': confidence,
                                'is_stable': True,
                                'shelf_days': shelf_days,
                                'shelf_max_days': shelf_max_days,
                                'shelf_percentage': shelf_percentage
                            })
                            # --- END MODIFIED ---

                        except Exception as e:
                            cv2.rectangle(img, (x1, y1), (x2, y2), (100, 100, 100), 2)
                            cv2.putText(img, "Error", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)
                            st.error(f"Prediction Error on box: {e}")

                    # ------------------------------------------------
                    # If unknown object → label as FOREIGN OBJECT
                    # ------------------------------------------------
                    else:
                        color = (128, 128, 128)
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                        cv2.putText(img, "Foreign Object", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                        cv2.putText(img, "Not a recognized fruit", (x1, y2 + 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                        # --- MODIFIED: Add shelf data for unknown object ---
                        current_frame_detections.append({
                            'fruit': fruit_raw.capitalize(),
                            'quality': 'UNKNOWN',
                            'confidence': 0.0,
                            'is_stable': False,
                            'shelf_days': 0,
                            'shelf_max_days': 0,
                            'shelf_percentage': 0
                        })
                        # --- END MODIFIED ---

            result_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            image_container.image(result_img, caption="Analyzed Image", use_container_width=True)
            st.session_state['detections'] = current_frame_detections
            status_placeholder.success("Analysis Complete!")

        except Exception as e:
            status_placeholder.error("Analysis Failed!")
            st.error(f"Error processing image: {e}")

# ------------------------------------------------------------------
# RESULT PANEL (MODIFIED)
# ------------------------------------------------------------------
st.markdown("---")
st.subheader("Final Analysis Result")

if 'detections' not in st.session_state:
    st.session_state['detections'] = []

if st.session_state['detections']:
    st.markdown("Analysis Complete:")

    for fruit in st.session_state['detections']:
        if fruit['quality'] == 'UNKNOWN':
            st.markdown(
                f"<div style='background-color:#e0e0e0; padding: 5px; border-radius: 5px; border-left: 5px solid gray;'>"
                f"{fruit['fruit'].upper()}** — Foreign Object Detected</div>",
                unsafe_allow_html=True
            )
            st.write("") # Add space
            continue

        quality_style = {
            'GOOD': 'background-color:#ccffcc; padding: 5px; border-radius: 5px; border-left: 5px solid green;',
            'NORMAL': 'background-color:#ffffe0; padding: 5px; border-radius: 5px; border-left: 5px solid orange;',
            'BAD': 'background-color:#ffcccc; padding: 5px; border-radius: 5px; border-left: 5px solid red;',
        }.get(fruit['quality'], 'padding: 5px;')

        verdict = QUALITY_MAP.get(fruit['quality'], {}).get('verdict', 'Analyzing...')
        
        # Display the quality verdict
        st.markdown(
            f"<div style='{quality_style}'>{fruit['fruit'].upper()}** — {verdict} ({fruit['confidence']:.1f}%)</div>",
            unsafe_allow_html=True
        )

        # --- NEW: Display Shelf Life Bar ---
        st.markdown(f"*Estimated Shelf Life:* {fruit['shelf_days']} / {fruit['shelf_max_days']} days remaining")
        st.progress(fruit['shelf_percentage'])
        st.write("") # Add a little space
        # --- END NEW ---

else:
    st.markdown("Waiting for image capture...")

st.markdown("---")
st.caption("Powered by Powerpuff Team | Capstone Project using Streamlit, YOLOv8, and TensorFlow/Keras.")