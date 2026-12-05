# Face-Detection-using-Haar-Cascades-with-OpenCV-and-Matplotlib

## Aim

To write a Python program using OpenCV to perform the following image manipulations:

i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above
- OpenCV library (`opencv-python`)
- Matplotlib library (`matplotlib`)
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers

- Step 1: Load face and eye cascade XML files.

### III) Perform Face Detection in Images

- Step 1: Define a function `detect_face()` that copies the input image.
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces.
- Step 3: Draw white rectangles around detected faces with thickness 10.
- Step 4: Return the processed image with rectangles.

### IV) Perform Eye Detection in Images

- Step 1: Define a function `detect_eyes()` that copies the input image.
- Step 2: Use `eye_cascade.detectMultiScale()` to detect eyes.
- Step 3: Draw white rectangles around detected eyes with thickness 10.
- Step 4: Return the processed image with rectangles.

### V) Display Detection Results on Images

- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images.
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted.

### VI) Perform Face Detection on Real-Time Webcam Video

- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`.
- Step 2: Loop to continuously read frames from webcam.
- Step 3: Apply face detection on each frame.
- Step 4: Display the video frame with rectangles around detected faces.
- Step 5: Exit loop and close windows when ESC key (key code 27) is pressed.
- Step 6: Release video capture and destroy all OpenCV windows.

---

# Project Structure

```
Face-Detection-Haar-Cascade
│
├── FaceDetection.py
├── with_glass.jpg
├── with_out_glass.jpg
├── group_photo.jpg
└── README.md
```

---

## Program
```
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
```

## DEVELOPED BY
## NAME : JINITH KUMAR V
## REGISTER NO : 212225040157

## Output

## 1. Image Loading and Display

The input grayscale images are loaded successfully using OpenCV and displayed using Matplotlib.

The following images are displayed:

- Image with glasses
  
<img width="397" height="286" alt="image" src="https://github.com/user-attachments/assets/493b4c85-a3fe-4c30-8805-59f079292854" />

- Image without glasses

<img width="320" height="423" alt="image" src="https://github.com/user-attachments/assets/6c2c5e36-840f-4ca4-97fb-c6ede4676d7b" />

- Group photo

<img width="646" height="375" alt="image" src="https://github.com/user-attachments/assets/14c12e54-1cd6-4576-bea9-45a2a67b00b8" />

---

## 2. Face Detection Output

The Haar Cascade face classifier detects faces from the input images.

Detected faces are highlighted using rectangular bounding boxes.

Output includes:

- Face detection from image with glasses

<img width="402" height="295" alt="image" src="https://github.com/user-attachments/assets/fd709b22-f2fa-4c10-8f7b-1e0dc6a6abf8" />

- Face detection from image without glasses

<img width="321" height="418" alt="image" src="https://github.com/user-attachments/assets/ef445a95-a72c-40fa-b792-0d69c773110c" />

- Multiple face detection from group photo

<img width="652" height="382" alt="image" src="https://github.com/user-attachments/assets/e8ec3db7-90b0-4d6d-9c25-7907b6a720c0" />

---

## 3. Adjusted Face Detection Output

The detection parameters are modified to improve the detection accuracy.

This helps in detecting additional faces, including some side-facing faces in group images.

<img width="655" height="372" alt="image" src="https://github.com/user-attachments/assets/baf3a6fc-2ce8-4f22-a8bc-c084b746bac6" />

---

## 4. Eye Detection Output

The Haar Cascade eye classifier detects eyes from the given images.

Detected eye regions are highlighted using rectangular boxes.

<img width="407" height="301" alt="image" src="https://github.com/user-attachments/assets/414da8d5-d295-4ccd-93bd-0fca54bc3ebe" />


---

## 5. Real-Time Webcam Face Detection Output

The webcam captures live video frames and performs real-time face detection.

The detected faces are displayed with:

- Bounding rectangles
- Face labels

The webcam detection window closes when the ESC key is pressed.

<img width="287" height="237" alt="image" src="https://github.com/user-attachments/assets/f7d32b9f-792d-4890-9a44-f38e5d1f375a" />

---

# Result

Thus, face and eye detection using Haar Cascade classifiers was successfully implemented using OpenCV.

Faces were detected from static images, eyes were detected using Haar Cascade classifiers, and real-time face detection was performed using webcam video input with appropriate labels.
