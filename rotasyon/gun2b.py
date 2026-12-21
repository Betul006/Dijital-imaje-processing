import cv2
import numpy as np

# 1) Resmi yükle, griye çevir
img = cv2.imread("sayfa.jpg")
if img is None:
    raise SystemExit("sayfa.jpg bulunamadı.")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
h, w = gray.shape

print("Gerçek açı | Tahmin | Hata")

for gercek in range(0, 360, 15):
    # 2) Resmi döndür
    M = cv2.getRotationMatrix2D((w / 2, h / 2), gercek, 1.0)
    rotated = cv2.warpAffine(gray, M, (w, h), borderValue=255)

    # 3) Kenarları ve çizgileri bul
    edges = cv2.Canny(rotated, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100,
                            minLineLength=w // 8, maxLineGap=10)
    if lines is None:
        print(f"{gercek:>10} | çizgi bulunamadı")
        continue

    # 4) Her çizginin açısını hesapla (0-180 arası, çünkü çizgi yönü 180° periyotlu)
    x1, y1, x2, y2 = lines[:, 0].T.astype(float)
    acilar = np.degrees(np.arctan2(-(y2 - y1), x2 - x1)) % 180

    # 5) En çok çizginin toplandığı açıyı bul (histogramın tepesi)
    hist, _ = np.histogram(acilar, bins=180, range=(0, 180))
    tepe = np.argmax(hist) + 0.5

    # 6) Tepeye yakın çizgilerin medyanı = tahmin
    fark = (acilar - tepe + 90) % 180 - 90
    yakin = fark[np.abs(fark) < 5]
    tahmin = (tepe + np.median(yakin)) % 180

    # 7) Hata: 180° periyodu hesaba katılır
    hata = abs((tahmin - gercek + 90) % 180 - 90)
    print(f"{gercek:>10} | {tahmin:6.1f} | {hata:5.1f}")