import cv2
import numpy as np

# 1) Görüntüyü yükle ve griye çevir
img = cv2.imread("sayfa.jpg")
if img is None:
    raise SystemExit("sayfa.jpg bulunamadı, dosya adını ve klasörü kontrol et.")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 2) Test için 20 derece döndür (Emirhan'ın fonksiyonu gelince burası değişecek)
h, w = gray.shape
M = cv2.getRotationMatrix2D((w / 2, h / 2), 20, 1.0)
rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderValue=255)  # boşlukları beyaz doldur

# 3) Canny ile kenarları bul
edges = cv2.Canny(rotated, 50, 150)

# 4) HoughLinesP ile çizgileri bul
lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=100,
                        minLineLength=w // 8, maxLineGap=10)

# 5) Çizgileri çiz
out = cv2.cvtColor(rotated, cv2.COLOR_GRAY2BGR)
count = 0
if lines is not None:
    for x1, y1, x2, y2 in lines[:, 0]:
        cv2.line(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
        count += 1
print("Bulunan çizgi sayısı:", count)

cv2.imwrite("gun1_edges.png", edges)
cv2.imwrite("gun1_lines.png", out)