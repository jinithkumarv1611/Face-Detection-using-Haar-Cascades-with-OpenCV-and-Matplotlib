# Face Detection using Haar Cascades

# Import Libraries
import numpy as np
import cv2
import matplotlib.pyplot as plt

# -------------------------------
# I) Load and Display Images
# -------------------------------

with_glass = cv2.imread("with_glass.jpg", 0)
with_out_glass = cv2.imread("with_out_glass.jpg", 0)
group_photo = cv2.imread("group_photo.jpg", 0)

plt.figure(figsize=(5,5))
plt.imshow(with_glass, cmap='gray')
plt.title("With Glass")
plt.axis('off')
plt.show()

plt.figure(figsize=(5,5))
plt.imshow(with_out_glass, cmap='gray')
plt.title("Without Glass")
plt.axis('off')
plt.show()

plt.figure(figsize=(8,6))
plt.imshow(group_photo, cmap='gray')
plt.title("Group Photo")
plt.axis('off')
plt.show()

# -------------------------------
# II) Load Haar Cascade Classifiers
# -------------------------------

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# -------------------------------
# III) Face Detection Function
# -------------------------------

def detect_face(img):

    face_img = img.copy()

    faces = face_cascade.detectMultiScale(
        face_img,
        scaleFactor=1.2,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(face_img, (x, y), (x+w, y+h), (255,255,255), 10)

    return face_img


# Detect Face - With Glass
result = detect_face(with_glass)

plt.figure(figsize=(5,5))
plt.imshow(result, cmap='gray')
plt.title("Face Detection - With Glass")
plt.axis('off')
plt.show()

# Detect Face - Without Glass
result = detect_face(with_out_glass)

plt.figure(figsize=(5,5))
plt.imshow(result, cmap='gray')
plt.title("Face Detection - Without Glass")
plt.axis('off')
plt.show()

# Detect Face - Group Photo
result = detect_face(group_photo)

plt.figure(figsize=(8,6))
plt.imshow(result, cmap='gray')
plt.title("Face Detection - Group")
plt.axis('off')
plt.show()

# -------------------------------
# Improved Face Detection
# -------------------------------

def adj_detect_face(img):

    face_img = img.copy()

    faces = face_cascade.detectMultiScale(
        face_img,
        scaleFactor=1.05,
        minNeighbors=3
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(face_img, (x, y), (x+w, y+h), (255,255,255), 10)

    return face_img


result = adj_detect_face(group_photo)

plt.figure(figsize=(8,6))
plt.imshow(result, cmap='gray')
plt.title("Adjusted Face Detection")
plt.axis('off')
plt.show()

# -------------------------------
# IV) Eye Detection Function
# -------------------------------

def detect_eyes(img):

    face_img = img.copy()

    eyes = eye_cascade.detectMultiScale(
        face_img,
        scaleFactor=1.2,
        minNeighbors=5
    )

    for (x, y, w, h) in eyes:
        cv2.rectangle(face_img, (x, y), (x+w, y+h), (255,255,255), 5)

    return face_img


# Eye Detection - With Glass
result = detect_eyes(with_glass)

plt.figure(figsize=(5,5))
plt.imshow(result, cmap='gray')
plt.title("Eye Detection - With Glass")
plt.axis('off')
plt.show()

# Eye Detection - Without Glass
result = detect_eyes(with_out_glass)

plt.figure(figsize=(5,5))
plt.imshow(result, cmap='gray')
plt.title("Eye Detection - Without Glass")
plt.axis('off')
plt.show()

# Eye Detection - Group Photo
result = detect_eyes(group_photo)

plt.figure(figsize=(8,6))
plt.imshow(result, cmap='gray')
plt.title("Eye Detection - Group")
plt.axis('off')
plt.show()

# -------------------------------
# VI) Real-Time Face Detection
# -------------------------------

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        cv2.putText(frame,
                    "Face",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,255,0),
                    2)

    cv2.imshow("Video Face Detection", frame)

    c = cv2.waitKey(1)

    if c == 27:
        break

cap.release()
cv2.destroyAllWindows()