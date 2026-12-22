"""
canli_sanal_eldiven.py — elinizi kamerayla izler, aynı pozu siyah renkli eldiven modeline
verir, eldiveni "elin sırtına bakan sanal webcam" ile görüntüler, bu görüntüde renkli bant
görüntü işlemesini çalıştırır ve sonucu ikinci pencerede normal el modelinde gösterir.

    kamera -> MediaPipe -> parmak başına kapanma (mediapipe_el.py'deki hesabın aynısı)
           -> siyah eldiven modeli -> sanal webcam görüntüsü
           -> renk_hatti (8 adım) -> 0-1000 komut -> UDP -> el_3b (normal el)

eldiven, ilk baştaki mediapipe_el.py + el_3b ile aynı şekilde sürülür: aynı ölçü, aynı
kalibrasyon dosyası (kalibrasyon.json), aynı eklem dağılımı. yani eldiven o sistem kadar
düzgün hareket eder; renk hattı bu eldivenin görüntüsü üzerinde çalışır.

    python canli_sanal_eldiven.py
    python canli_sanal_eldiven.py --uzaklik 60      # sanal webcam 60 cm'de
    python canli_sanal_eldiven.py --3b-yok          # el_3b açılmasın (Blender'a göndermek için)

tuşlar:
    c  renk hattı kalibrasyonu başlat / bitir: parmakları tek tek sonuna kadar kapatıp açın
    e  eğimi aç/kapa: elinizi eğince sanal eldiven de eğilir (dayanıklılık testi)
    n  eğim için düz el referansı: eli düz tutup basın (e'ye ilk basışta otomatik alınır)
    b  bozulma seviyesi 0-3: gürültü, bulanıklık, ışık, jpeg (gerçek kameraya benzetmek için)
    k  kayıt başlat / bitir: kayitlar/<tarih>.csv
    q  çık

mediapipe kalibrasyonu kalibrasyon.json'dan okunur (mediapipe_el.py'de c ile yapılan).

eldiven modeli sağ el. sağ elinizi kullanın.
"""

import argparse
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from el_gonderici import UDPGonderici, goruntuleyiciyi_ac
from collections import deque

import el_3b
from el_gonderici import PARMAK_ADLARI
from mediapipe_el import MODEL, komuta_cevir, modeli_hazirla, noktalari_ciz, olculer
from mediapipe_el import kalibrasyon_yukle as mediapipe_kalibrasyonu
from bozulma import ACIKLAMA, SEVIYELER, boz
from renk_hatti import RenkHatti
from sanal_eldiven_model import EldivenKamerasi, avuc_cercevesi, bant_egrileri, egrileri_kaydet


class CanliSanalEldiven:
    def __init__(self, uzaklik_cm=45):
        self.kamera = EldivenKamerasi(uzaklik_cm)
        self.hat = RenkHatti()
        # bu eldivenin bant eğrisi (L/W oranı -> kapanma); gerçek eldivende menteşe deneyinden gelir
        self.hat.egriler, self.hat.egri_acik = bant_egrileri(self.kamera, el_3b.MAKS_ACILAR)
        egrileri_kaydet(self.hat.egriler)   # bant_egrileri.json
        self.mp_kal = mediapipe_kalibrasyonu()  # mediapipe_el.py'nin kalibrasyon.json'ı
        self.gecmis = {ad: deque(maxlen=3) for ad in PARMAK_ADLARI}  # mediapipe_el.py'deki gibi
        self.u = [0.0] * 5      # mediapipe'tan parmak başına kapanma (0-1)
        self.son_p = None
        self.R0 = None          # eğim için düz el yönelimi
        self.egim = False
        self.kok = None
        self.bozulma = 0        # bozulma.py seviyesi (b tuşu): renk hattı bozulmuş görüntüyü görür
        self.rng = np.random.default_rng()

    def adim(self, p):
        """p: 21x3 mediapipe dünya noktaları ya da None. (eldiven görüntüsü, hat sonucu) döner."""
        if p is not None:
            olcu = olculer(p)
            for i, ad in enumerate(PARMAK_ADLARI):
                self.gecmis[ad].append(komuta_cevir(olcu[ad], *self.mp_kal[ad]) / 1000)
                self.u[i] = sum(self.gecmis[ad]) / len(self.gecmis[ad])
            self.son_p = p
            if self.egim and self.R0 is not None:
                self.kok = self.R0.T @ avuc_cercevesi(p)  # düz elden bu yana avucun dönmesi
        # el_3b'nin yaptığının aynısı: her eklem kendi en büyük açısının u katı kadar bükülür
        parca = {f"{ad}_{j + 1}": el_3b.MAKS_ACILAR[ad][j] * self.u[i]
                 for i, ad in enumerate(PARMAK_ADLARI) for j in range(3)}
        self.kamera.poz(parca, self.kok if self.egim else None)
        goruntu = boz(self.kamera.goruntu(), self.bozulma, self.rng)
        return goruntu, self.hat.isle(goruntu)

    def bozulma_tusu(self):
        self.bozulma = (self.bozulma + 1) % len(SEVIYELER)
        return f"bozulma {self.bozulma}: {ACIKLAMA[self.bozulma]}"

    def notr(self):
        if self.son_p is None:
            return "el görülmeden referans alınamaz"
        self.R0 = avuc_cercevesi(self.son_p)
        return "düz el referansı alındı"

    def egim_tusu(self):
        self.egim = not self.egim
        if self.egim and self.R0 is None and self.son_p is not None:
            self.R0 = avuc_cercevesi(self.son_p)
        return "eğim " + ("açık" if self.egim else "kapalı")


TR_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")  # cv2.putText Türkçe harf çizemiyor


def ekran(eldiven, gercek, metin):
    """eldiven görüntüsü büyük, gerçek kamera sağ üstte küçük."""
    buyuk = cv2.resize(eldiven, (960, 540))
    kucuk = cv2.resize(cv2.flip(gercek, 1), (288, 162))
    buyuk[10:172, 960 - 298:960 - 10] = kucuk
    cv2.rectangle(buyuk, (960 - 299, 9), (960 - 9, 173), (200, 200, 200), 1)
    if metin:
        cv2.putText(buyuk, metin.translate(TR_ASCII)[:80], (300, 525), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1)
    return buyuk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uzaklik", type=float, default=45, help="sanal webcam ile elin sırtı arası (cm)")
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--3b-yok", dest="pencere_yok", action="store_true", help="el_3b penceresini açma")
    args = ap.parse_args()

    modeli_hazirla()
    print("eldiven modeli hazırlanıyor, bant eğrileri ölçülüyor (birkaç saniye)...")
    sistem = CanliSanalEldiven(args.uzaklik)
    pencere = None if args.pencere_yok else goruntuleyiciyi_ac()
    try:
        dongu(sistem, args.kamera)
    finally:
        if pencere is not None:
            pencere.terminate()


def dongu(sistem, kamera_no):
    secenekler = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO, num_hands=1)
    kamera = cv2.VideoCapture(kamera_no)
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    gonderici = UDPGonderici()
    t0, son_zaman = time.monotonic(), -1
    mesaj, mesaj_zamani = "renk hattini kalibre etmek icin c'ye basin", time.time()
    kayit = None  # k ile açılan csv

    with vision.HandLandmarker.create_from_options(secenekler) as bulucu:
        while True:
            ok, kare = kamera.read()
            if not ok:
                print("kameradan görüntü alınamadı")
                break
            goruntu = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
            zaman = max(int((time.monotonic() - t0) * 1000), son_zaman + 1)
            son_zaman = zaman
            sonuc_mp = bulucu.detect_for_video(goruntu, zaman)
            p = None
            if sonuc_mp.hand_world_landmarks:
                p = np.array([[n.x, n.y, n.z] for n in sonuc_mp.hand_world_landmarks[0]])
                noktalari_ciz(kare, sonuc_mp.hand_landmarks[0])

            eldiven, hat = sistem.adim(p)
            gonderici.gonder(hat["komut"], gecerli=hat["gecerli"])
            if kayit is not None:
                kayit_satiri(kayit, time.monotonic() - t0, sistem, hat)

            if time.time() - mesaj_zamani > 4:
                mesaj = ""
            cv2.imshow("sanal renkli eldiven (n: notr, c: kalibrasyon, e: egim, b: bozulma, k: kayit, q: cik)",
                       ekran(sistem.hat.ciz(eldiven, hat, referans=sistem.u), kare, mesaj))

            tus = cv2.waitKey(1) & 0xFF
            if tus == ord("q"):
                break
            elif tus == ord("k"):
                kayit, mesaj = kayit_tusu(kayit)
                mesaj_zamani = time.time()
                print(mesaj)
            elif tus in (ord("n"), ord("c"), ord("e"), ord("b")):
                mesaj = {ord("n"): sistem.notr, ord("c"): sistem.hat.kalibrasyon_tusu,
                         ord("e"): sistem.egim_tusu, ord("b"): sistem.bozulma_tusu}[tus]()
                mesaj_zamani = time.time()
                print(mesaj)

    if kayit is not None:
        kayit.close()
    kamera.release()
    cv2.destroyAllWindows()
    gonderici.kapat()


KAYIT_KLASORU = Path(__file__).resolve().parent / "kayitlar"
BASLIK = (["t", "gecerli"] + [f"mp_{ad}" for ad in PARMAK_ADLARI] + [f"ham_{ad}" for ad in PARMAK_ADLARI]
          + [f"ort_{ad}" for ad in PARMAK_ADLARI])


def kayit_tusu(kayit):
    """k: kaydı başlat / bitir. her kare: zaman, mediapipe (doğru cevap), ham ölçüm, 3 karelik ortalama."""
    if kayit is None:
        KAYIT_KLASORU.mkdir(exist_ok=True)
        yol = KAYIT_KLASORU / time.strftime("%Y%m%d_%H%M%S.csv")
        kayit = open(yol, "w")
        kayit.write(",".join(BASLIK) + "\n")
        return kayit, f"kayit basladi: {yol.name}"
    ad = Path(kayit.name).name
    kayit.close()
    return None, f"kayit bitti: {ad}"


def kayit_satiri(kayit, t, sistem, hat):
    deger = [f"{t:.6f}", str(int(hat["gecerli"]))] + [f"{v:.4f}" for v in sistem.u]
    deger += ["" if v is None else f"{v:.6f}" for v in sistem.hat.ham]
    deger += [f"{v:.4f}" for v in sistem.hat.ort]
    kayit.write(",".join(deger) + "\n")


if __name__ == "__main__":
    main()
