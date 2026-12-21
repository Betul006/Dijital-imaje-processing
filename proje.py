import os
import sys

import cv2
import numpy as np

# diğer klasörlerdeki kodları kullanabilmek için
KLASOR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(KLASOR, "interpolation"))
sys.path.append(os.path.join(KLASOR, "alignment"))

from rotation import rotate                    # döndürme + interpolasyon
from gun3 import aci_tahmin, aci_hatasi        # açı tahmini (alignment)

YONTEMLER = ["nearest", "bilinear", "bicubic"]


def duzelt(orijinal, donmus, gecerli, yontem):
    """Dönmüş sayfanın açısını bulur, geri çevirir, hatayı ölçer."""
    h, w = orijinal.shape
    tahmin = aci_tahmin(donmus)
    if tahmin is None:
        return None

    en_iyi = None
    # çizgiler 0 ile 180'i ayıramadığı için ikisini de deniyoruz
    for aday in (tahmin, tahmin + 180):
        duz, icerde = rotate(donmus, -aday, yontem, fill=255, output_size=(w, h))
        # sadece sayfanın içinden gelen pikselleri karşılaştır
        maske, _ = rotate(gecerli.astype(np.uint8), -aday, "nearest", output_size=(w, h))
        maske = (maske == 1) & icerde
        fark = np.abs(orijinal.astype(float) - duz.astype(float))[maske].mean()
        if en_iyi is None or fark < en_iyi[1]:
            en_iyi = (duz, fark)
    return tahmin, en_iyi[0], en_iyi[1]


# cv2.imread Türkçe karakterli klasörleri (Masaüstü) açamadığı için böyle okuyoruz
yol = os.path.join(KLASOR, "alignment", "sayfa.jpg")
if not os.path.exists(yol):
    raise SystemExit("alignment/sayfa.jpg bulunamadı.")
sayfa = cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_GRAYSCALE)

sonuc_klasoru = os.path.join(KLASOR, "sonuclar")
os.makedirs(sonuc_klasoru, exist_ok=True)


def kaydet(ad, resim):
    cv2.imencode(".png", resim)[1].tofile(os.path.join(sonuc_klasoru, ad))


for yontem in YONTEMLER:
    print(f"\n--- {yontem} ---")
    print("Gerçek | Tahmin | Açı hatası | Hizalama hatası")
    aci_hatalari, hizalama_hatalari = [], []
    for gercek in range(0, 360, 15):
        # 1) sayfayı döndür  2) açıyı bul ve düzelt  3) hatayı yaz
        donmus, gecerli = rotate(sayfa, gercek, yontem, fill=255)
        sonuc = duzelt(sayfa, donmus, gecerli, yontem)
        if sonuc is None:
            print(f"{gercek:>6} | çizgi bulunamadı")
            continue
        tahmin, duz, hizalama = sonuc
        hata = aci_hatasi(tahmin, gercek, 180)
        aci_hatalari.append(hata)
        hizalama_hatalari.append(hizalama)
        print(f"{gercek:>6} | {tahmin:6.2f} | {hata:10.2f} | {hizalama:15.2f}")
        if gercek == 30:
            kaydet(f"{yontem}_donmus.png", donmus)
            kaydet(f"{yontem}_duzeltilmis.png", duz)
    print(f"Ortalama açı hatası: {np.mean(aci_hatalari):.2f} derece, en büyük: {max(aci_hatalari):.2f}")
    print(f"Ortalama hizalama hatası: {np.mean(hizalama_hatalari):.2f}")
