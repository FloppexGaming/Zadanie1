import urllib.request
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Wczytanie obrazu z URL
url = "https://upload.wikimedia.org/wikipedia/commons/thumb/1/13/Deftones_-_Rock_im_Park_2022_-_IMG_2953_-_4.jpg/1024px-Deftones_-_Rock_im_Park_2022_-_IMG_2953_-_4.jpg"

req = urllib.request.Request(
    url,
    headers={"User-Agent": "Mozilla/5.0"}
)

response = urllib.request.urlopen(req)
image_data = np.asarray(bytearray(response.read()), dtype="uint8")

img = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 2. Wyświetlanie obrazu wejściowego
plt.figure(figsize=(10, 10))
plt.title("Original Image")
plt.imshow(img)
plt.axis('off')
plt.show()

# 3. Zmniejszenie rozdzielczości o 50%
h, w = img.shape[:2]
img_resized = cv2.resize(img, (w//2, h//2))

# 4. Konwersja do grayscale
img_grayscale = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)

# 5. Obrót o 90 stopni
img_rotated = cv2.rotate(img_grayscale, cv2.ROTATE_90_CLOCKWISE)

# 6. Wyświetlenie obrazu końcowego
plt.figure(figsize=(10, 10))
plt.title("Obraz końcowy - grayscale, zmniejszony, obrócony o 90 stopni")
plt.imshow(img_rotated, cmap="gray")
plt.axis('off')
plt.show()

# 7. Wyświetlenie macierzy pikseli
print("Macierz obrazu:")
print(img_rotated)
print("Kształt:", img_rotated.shape)
