import cv2
import numpy as np

img = cv2.imread('D:\\CSE\\4th year 1st semester\\DIP\\Dataset\\4.2.05.tiff')
if img is None:
    raise ValueError("Image not found!")

rows, cols = img.shape[:2]

tx, ty = 100, 50
translation_matrix = np.float32([[1, 0, tx], [0, 1, ty]])
translated = cv2.warpAffine(img, translation_matrix, (cols, rows))

angle = 45
center = (cols // 2, rows // 2)
rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
rotated = cv2.warpAffine(img, rotation_matrix, (cols, rows))

scale_x, scale_y = 1.5, 1.5
scaled = cv2.resize(img, None, fx=scale_x, fy=scale_y, interpolation=cv2.INTER_LINEAR)
scaled_resized = cv2.resize(scaled, (cols, rows))

flip_horizontal = cv2.flip(img, 1)
flip_resized = cv2.resize(flip_horizontal, (cols, rows))
def add_label(image, text):
    labeled = image.copy()
    cv2.putText(labeled, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2, cv2.LINE_AA)
    return labeled

original_label = add_label(img, "Original")
translated_label = add_label(translated, "Translated")

rotated_label = add_label(rotated, "Rotated")
scaled_label = add_label(scaled_resized, "Scaled")
flip_label = add_label(flip_resized, "Flipped")

def add_border(image, border=15, color=(255, 255, 255)):
    return cv2.copyMakeBorder(image, border, border, border, border, cv2.BORDER_CONSTANT, value=color)

original_label = add_border(original_label)
translated_label = add_border(translated_label)
rotated_label = add_border(rotated_label)
scaled_label = add_border(scaled_label)
flip_label = add_border(flip_label)

blank = np.ones_like(flip_label, dtype=np.uint8) * 255

row1 = np.hstack((original_label, translated_label, rotated_label))
row2 = np.hstack((scaled_label, flip_label, blank))
combined = np.vstack((row1, row2))

cv2.imshow("Geometric Transformations", combined)
cv2.waitKey(0)
cv2.destroyAllWindows()
