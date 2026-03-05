import streamlit as st
import cv2
import os
import numpy as np
import sqlite3
import pandas as pd
from datetime import datetime

# ---------------- DATABASE ----------------
DB_FILE = "database.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            name TEXT,
            date TEXT,
            time TEXT
        )
    """)
    conn.commit()
    conn.close()

def mark_attendance(name):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")
    c.execute("INSERT INTO attendance VALUES (?, ?, ?)", (name, date, time))
    conn.commit()
    conn.close()

init_db()

# ---------------- FACE SETUP ----------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

MODEL_FILE = "face_model.xml"

# Train model and return label map
def train_model():
    faces = []
    labels = []
    label_map = {}
    current_label = 0

    if not os.path.exists("faces"):
        return None

    for person in sorted(os.listdir("faces")):
        person_path = os.path.join("faces", person)
        if not os.path.isdir(person_path):
            continue

        label_map[current_label] = person

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                labels.append(current_label)

        current_label += 1

    if len(faces) == 0:
        return None

    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL_FILE)

    # Save label map
    np.save("label_map.npy", label_map)

    return True


def load_model():
    if not os.path.exists(MODEL_FILE):
        return None, None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)

    if os.path.exists("label_map.npy"):
        label_map = np.load("label_map.npy", allow_pickle=True).item()
    else:
        label_map = None

    return recognizer, label_map


# ---------------- STREAMLIT UI ----------------
st.title("Secure Face Attendance System")

menu = st.sidebar.selectbox(
    "Menu",
    ["Register User", "Train Model", "Take Attendance", "Admin Dashboard"]
)

# -------- REGISTER USER --------
if menu == "Register User":
    st.header("Register New User")
    name = st.text_input("Enter User Name")

    if st.button("Capture Face Images"):
        if name.strip() == "":
            st.error("Enter a valid name")
        else:
            save_path = f"faces/{name}"
            os.makedirs(save_path, exist_ok=True)

            cam = cv2.VideoCapture(0)
            count = 0
            st.info("Capturing 30 images... Look at camera")

            while count < 30:
                ret, frame = cam.read()
                if not ret:
                    break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                detected_faces = face_cascade.detectMultiScale(gray, 1.3, 5)

                for (x, y, w, h) in detected_faces:
                    face = gray[y:y+h, x:x+w]
                    cv2.imwrite(f"{save_path}/{count}.jpg", face)
                    count += 1

            cam.release()
            st.success(f"{name} registered successfully")

# -------- TRAIN MODEL --------
elif menu == "Train Model":
    st.header("Train Face Model")

    if st.button("Train"):
        result = train_model()
        if result:
            st.success("Model trained for multiple users")
        else:
            st.error("No users found. Register users first.")

# -------- TAKE ATTENDANCE --------
elif menu == "Take Attendance":
    st.header("Face Attendance")

    recognizer, label_map = load_model()

    if recognizer is None or label_map is None:
        st.error("Train model first")
    else:
        run = st.checkbox("Start Camera")
        FRAME_WINDOW = st.image([])

        if run:
            cam = cv2.VideoCapture(0)

            while run:
                ret, frame = cam.read()
                if not ret:
                    break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                detected_faces = face_cascade.detectMultiScale(gray, 1.3, 5)

                for (x, y, w, h) in detected_faces:
                    face = gray[y:y+h, x:x+w]

                    label, confidence = recognizer.predict(face)

                    # STRICT THRESHOLD
                    if confidence < 45:
                        name = label_map[label]
                        mark_attendance(name)

                        cv2.putText(frame, f"{name} ({int(confidence)})",
                                    (x, y-10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.9, (0,255,0), 2)
                    else:
                        cv2.putText(frame, "Not Recognized",
                                    (x, y-10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.9, (0,0,255), 2)

                    cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)

                FRAME_WINDOW.image(frame, channels="BGR")

            cam.release()

# -------- ADMIN DASHBOARD --------
elif menu == "Admin Dashboard":
    st.header("Attendance Records")

    if os.path.exists(DB_FILE):
        conn = sqlite3.connect(DB_FILE)
        df = pd.read_sql_query("SELECT * FROM attendance", conn)
        conn.close()

        if df.empty:
            st.warning("No attendance records yet")
        else:
            st.dataframe(df)

            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download CSV",
                csv,
                "attendance.csv",
                "text/csv"
            )
