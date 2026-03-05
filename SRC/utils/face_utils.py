import cv2
import os
import numpy as np

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

model_path = "face_model.xml"

def train_model():
    faces = []
    labels = []
    label_map = {}
    current_label = 0

    if not os.path.exists("faces"):
        os.makedirs("faces")

    for person in os.listdir("faces"):
        person_path = os.path.join("faces", person)
        if not os.path.isdir(person_path):
            continue

        label_map[current_label] = person

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            faces.append(img)
            labels.append(current_label)

        current_label += 1

    if len(faces) == 0:
        return None, None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save(model_path)

    return recognizer, label_map


def recognize_face(frame, recognizer, label_map):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        label, confidence = recognizer.predict(face)

        if confidence < 70:
            return label_map[label]

    return None
