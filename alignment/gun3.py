import cv2
import numpy as np


def dondur(resim, aci, bosluk=255):
    # Birleştirirken burası Emirhan'ın döndürme fonksiyonu olacak
    h, w = resim.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), aci, 1.0)
    return cv2.warpAffine(resim, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderValue=bosluk)


def aci_tahmin(resim):
    # gun2b'deki yöntemin aynısı, sadece fonksiyon haline geldi
    h, w = resim.shape
    edges = cv2.Canny(resim, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100,
                            minLineLength=w // 8, maxLineGap=10)
    if lines is None or len(lines) == 0:  # newer OpenCV returns an empty array
        return None
    x1, y1, x2, y2 = lines.reshape(-1, 4).T.astype(float)
    acilar = np.degrees(np.arctan2(-(y2 - y1), x2 - x1)) % 180
    hist, _ = np.histogram(acilar, bins=180, range=(0, 180))
    tepe = np.argmax(hist) + 0.5
    fark = (acilar - tepe + 90) % 180 - 90
    yakin = fark[np.abs(fark) < 5]
    return (tepe + np.median(yakin)) % 180


def aci_hatasi(tahmin, gercek, periyot):
    # periyot: şekil kaç derecede bir aynı görünüyor (sayfa 180, kare 90)
    return abs((tahmin - gercek + periyot / 2) % periyot - periyot / 2)


def hizalama_hatasi(orijinal, duzeltilmis, maske):
    # sadece iki resimde de görünen piksellerin ortalama farkı (0-255)
    fark = np.abs(orijinal.astype(float) - duzeltilmis.astype(float))
    return fark[maske].mean()


def hizala(orijinal, donmus, gercek):
    # açıyı bul, ters yöne döndür, hatayı ölç
    tahmin = aci_tahmin(donmus)
    if tahmin is None:
        return None
    # kesilen köşeleri bulmak için bembeyaz bir resmi de aynı şekilde döndür
    beyaz = dondur(np.full_like(orijinal, 255), gercek, 0)
    en_iyi = None
    # çizgiler 0 ile 180'i ayıramaz, ikisini de deneyip orijinale yakın olanı al
    for aday in (tahmin, tahmin + 180):
        duz = dondur(donmus, -aday)
        maske = dondur(beyaz, -aday, 0) == 255
        hata = hizalama_hatasi(orijinal, duz, maske)
        if en_iyi is None or hata < en_iyi[1]:
            en_iyi = (duz, hata, aday % 360)
    return tahmin, en_iyi


if __name__ == "__main__":
    img = cv2.imread("sayfa.jpg", cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit("sayfa.jpg bulunamadı.")

    # 1) Sayfa testi
    print("Gerçek | Tahmin | Açı hatası | Seçilen | Hizalama hatası | Düzeltmeden önce")
    aci_hatalari, hiz_hatalari = [], []
    for gercek in range(0, 360, 15):
        donmus = dondur(img, gercek)
        sonuc = hizala(img, donmus, gercek)
        if sonuc is None:
            print(f"{gercek:>6} | çizgi bulunamadı")
            continue
        tahmin, (duz, hiz, secilen) = sonuc
        ah = aci_hatasi(tahmin, gercek, 180)
        once = hizalama_hatasi(img, donmus, dondur(np.full_like(img, 255), gercek, 0) == 255)
        aci_hatalari.append(ah)
        hiz_hatalari.append(hiz)
        print(f"{gercek:>6} | {tahmin:6.2f} | {ah:10.2f} | {secilen:7.2f} | {hiz:15.2f} | {once:8.2f}")
        if gercek == 30:
            cv2.imwrite("gun3_donmus.png", donmus)
            cv2.imwrite("gun3_duzeltilmis.png", duz)
    print(f"Ortalama açı hatası: {np.mean(aci_hatalari):.2f} derece")
    print(f"Ortalama hizalama hatası: {np.mean(hiz_hatalari):.2f}")

    # 2) Belirsiz yön testi: kare ve daire
    kare = np.full((500, 500), 255, np.uint8)
    cv2.rectangle(kare, (150, 150), (350, 350), 0, -1)
    daire = np.full((500, 500), 255, np.uint8)
    cv2.circle(daire, (250, 250), 100, 0, -1)
    print("\nGerçek | Kare tahmin | 180'e göre hata | 90'a göre hata | Daire tahmin")
    for gercek in range(0, 180, 15):
        k = aci_tahmin(dondur(kare, gercek))
        d = aci_tahmin(dondur(daire, gercek))
        ks = "yok" if k is None else f"{k:.2f} | {aci_hatasi(k, gercek, 180):.2f} | {aci_hatasi(k, gercek, 90):.2f}"
        ds = "çizgi yok" if d is None else f"{d:.2f}"
        print(f"{gercek:>6} | {ks} | {ds}")
