import cv2
import numpy as np

def tahmin_et(rotated, w):
    """Döndürülmüş görüntüdeki baskın satır yönünü derece olarak (0-180) döndürür."""
    edges = cv2.Canny(rotated, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100,
                            minLineLength=w // 8, maxLineGap=10)
    if lines is None:
        return None

    x1, y1, x2, y2 = lines[:, 0].T.astype(float)
    # Görüntüde y aşağı doğru arttığı için y farkının işaretini çeviriyoruz
    acilar = np.degrees(np.arctan2(-(y2 - y1), x2 - x1)) % 180   # 180 derece periyotlu
    uzunluk = np.hypot(x2 - x1, y2 - y1)                          # uzun çizgiler daha güvenilir

    # Uzunlukla ağırlıklı 1 derecelik histogram, baştan sona dairesel
    hist, _ = np.histogram(acilar, bins=180, range=(0, 180), weights=uzunluk)
    padded = np.concatenate([hist[-1:], hist, hist[:1]])
    smooth = np.convolve(padded, np.ones(3), mode="valid")
    tepe = np.argmax(smooth) + 0.5                                # en baskın yön

    # Tepenin ±3 derece çevresindeki çizgilerin ağırlıklı ortalaması (hassas sonuç)
    fark = (acilar - tepe + 90) % 180 - 90
    maske = np.abs(fark) <= 3
    if not maske.any():
        return float(tepe)
    return float((tepe + np.average(fark[maske], weights=uzunluk[maske])) % 180)

img = cv2.imread("sayfa.jpg")
if img is None:
    raise SystemExit("sayfa.jpg bulunamadı.")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
h, w = gray.shape

print("Gerçek açı | Tahmin | Hata")
hatalar = []
for gercek in range(0, 360, 15):
    M = cv2.getRotationMatrix2D((w / 2, h / 2), gercek, 1.0)
    rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderValue=255)
    tahmin = tahmin_et(rotated, w)
    if tahmin is None:
        print(f"{gercek:>10} | çizgi bulunamadı")
        continue
    # Açısal hata: 180 derece periyodu hesaba katılır
    hata = abs((tahmin - gercek + 90) % 180 - 90)
    hatalar.append(hata)
    print(f"{gercek:>10} | {tahmin:6.1f} | {hata:5.1f}")

if hatalar:
    print(f"\nOrtalama hata: {np.mean(hatalar):.2f} derece, en büyük hata: {np.max(hatalar):.2f} derece")