import matplotlib.pyplot as plt
from skimage import data
import cv2

# Load astronaut image (RGB)
image = data.astronaut()
image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Detect faces
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

# Draw green bounding boxes
for (x, y, w, h) in faces:
    cv2.rectangle(image_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Green in BGR

# Convert back to RGB for display
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# Show result
plt.figure(figsize=(6, 6))
plt.imshow(image_rgb)
plt.title(f"Detected Faces: {len(faces)}")
plt.axis('off')
plt.show()