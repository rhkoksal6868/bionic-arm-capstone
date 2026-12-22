"""
mediapipe_el.py — kameradan eli bulur, her parmağın ne kadar kapalı olduğunu
0-1000 komuta çevirir ve UDP ile simülasyona (Blender) gönderir.

    python mediapipe_el.py           # kamera penceresi + 3B el penceresi
    python mediapipe_el.py --3b-yok  # yalnızca gönder (Blender ya da Arduino için)

tuşlar:
    c  kalibrasyonu başlat / bitir
    q  çık

kalibrasyon: c'ye basın, eli tam açın, sonra her parmağı TEK TEK sonuna kadar
kapatıp açın ve tekrar c'ye basın. yumruk YAPMAYIN: her parmağın "kapalı" değeri
tek başına kapanabildiği en son nokta olsun; yumrukta zaten 1000'e oturur.
kalibrasyon.json'a kaydedilir, bir sonraki açılışta otomatik yüklenir.
"""

import argparse
import json
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from el_gonderici import PARMAK_ADLARI, UDPGonderici, goruntuleyiciyi_ac

KLASOR = Path(__file__).resolve().parent
MODEL = KLASOR / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
KALIBRASYON = KLASOR / "kalibrasyon.json"

# mediapipe nokta numaraları:
#   0 bilek | başparmak 1-4 | işaret 5-8 | orta 9-12 | yüzük 13-16 | serçe 17-20
ZINCIRLER = {
    "isaret": [0, 5, 6, 7, 8],
    "orta":   [0, 9, 10, 11, 12],
    "yuzuk":  [0, 13, 14, 15, 16],
    "serce":  [0, 17, 18, 19, 20],
}

# kalibrasyon yapılmadan önce kullanılan kaba değerler: (açık, kapalı)
VARSAYILAN_KALIBRASYON = {
    "bas":    [1.20, 0.55],   # oran (aşağıda bas_olcusu)
    "isaret": [20.0, 200.0],  # derece (aşağıda bukulme)
    "orta":   [20.0, 210.0],
    "yuzuk":  [20.0, 210.0],
    "serce":  [20.0, 200.0],
}


KALIBRASYON_PAYI = 0.08  # uçlarda bırakılan pay: tam açık/kapalı kolayca 0/1000'e ulaşsın
EN_AZ_KARE = 60          # kalibrasyon için en az kare sayısı (~2 s)


# ---------------------------------------------------------------- ölçüler
def bukulme(p, zincir):
    """parmak boyunca her eklemde, segmentin bir öncekinden ne kadar saptığını
    (derece) toplar. düz parmak ~0 derece, yumrukta ~200 derece civarı."""
    toplam = 0.0
    for a, b, c in zip(zincir, zincir[1:], zincir[2:]):
        v1 = p[b] - p[a]
        v2 = p[c] - p[b]
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        toplam += np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return float(toplam)


def bas_olcusu(p):
    """başparmak ucu (4) ile serçe kökü (17) arası uzaklık / avuç boyu (0-9).
    başparmak avuca kapandıkça küçülür. oran olduğu için kameraya uzaklıktan bağımsız."""
    return float(np.linalg.norm(p[4] - p[17]) / (np.linalg.norm(p[9] - p[0]) + 1e-9))


def olculer(p):
    """21x3 nokta dizisinden her parmak için tek bir ölçü."""
    sonuc = {"bas": bas_olcusu(p)}
    for ad, zincir in ZINCIRLER.items():
        sonuc[ad] = bukulme(p, zincir)
    return sonuc


def komuta_cevir(olcu, acik, kapali):
    """ölçüyü doğrusal olarak 0 (açık) - 1000 (kapalı) aralığına taşır."""
    if abs(kapali - acik) < 1e-9:
        return 0.0
    u = (olcu - acik) / (kapali - acik)
    return 1000.0 * min(1.0, max(0.0, u))


# ---------------------------------------------------------------- yardımcılar
def modeli_hazirla():
    if not MODEL.exists():
        print("el modeli indiriliyor (bir kere, ~8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)


def kalibrasyon_yukle():
    if KALIBRASYON.exists():
        print("kalibrasyon yüklendi:", KALIBRASYON.name)
        return json.loads(KALIBRASYON.read_text())
    return {ad: list(d) for ad, d in VARSAYILAN_KALIBRASYON.items()}


def kalibrasyon_hesapla(kayit):
    """kalibrasyon sırasında kaydedilen ölçülerden her parmağın açık/kapalı değerini bulur.
    her parmak kendi en açık ve en kapalı halinden ayrı ayrı kalibre edilir. kayıtta yumruk
    olmadığı için "kapalı", parmağın tek başına kapanabildiği yerdir; böylece yumruktaki
    kadar bükülemeyen parmak da (ör. yüzük) tek başına kapanınca 1000 olur."""
    yeni = {}
    for ad in PARMAK_ADLARI:
        x = np.array([o[ad] for o in kayit])
        # 5 karelik medyan: mediapipe'ın tek karelik sıçramaları uç değer sayılmasın
        x = np.array([np.median(x[max(0, i - 2):i + 3]) for i in range(len(x))])
        # başparmak ölçüsü kapanınca azalır, diğerleri artar
        artan = VARSAYILAN_KALIBRASYON[ad][1] > VARSAYILAN_KALIBRASYON[ad][0]
        acik, kapali = (x.min(), x.max()) if artan else (x.max(), x.min())
        pay = KALIBRASYON_PAYI * (kapali - acik)
        yeni[ad] = [float(acik + pay), float(kapali - pay)]
    return yeni


def noktalari_ciz(kare, noktalar):
    h, w = kare.shape[:2]
    xy = [(int(n.x * w), int(n.y * h)) for n in noktalar]
    for b in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(kare, xy[b.start], xy[b.end], (255, 255, 255), 2)
    for x, y in xy:
        cv2.circle(kare, (x, y), 4, (0, 200, 255), -1)


def cubuklari_ciz(kare, komutlar, el_var, olcu=None):
    """sol altta her parmak için kapanma çubuğu; altında ham ölçü (derece ya da oran)."""
    h = kare.shape[0]
    for i, (ad, k) in enumerate(zip(PARMAK_ADLARI, komutlar)):
        x = 20 + i * 70
        boy = int(150 * k / 1000)
        cv2.rectangle(kare, (x, h - 50 - 150), (x + 40, h - 50), (80, 80, 80), 2)
        cv2.rectangle(kare, (x, h - 50 - boy), (x + 40, h - 50), (0, 200, 0), -1)
        cv2.putText(kare, str(int(k)), (x, h - 55 - 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(kare, ad, (x - 4, h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if olcu is not None:
            ham = f"{olcu[ad]:.2f}" if ad == "bas" else f"{olcu[ad]:.0f}"
            cv2.putText(kare, ham, (x, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1)
    if not el_var:
        cv2.putText(kare, "el yok - son komut tutuluyor", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)


# ---------------------------------------------------------------- ana döngü
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--3b-yok", dest="pencere_yok", action="store_true", help="3B pencereyi açma")
    args = ap.parse_args()

    modeli_hazirla()
    kalibrasyon = kalibrasyon_yukle()
    pencere = None if args.pencere_yok else goruntuleyiciyi_ac()
    try:
        takip_et(kalibrasyon)
    finally:  # kamera kapanınca (q, Ctrl+C ya da hata) 3B pencere de kapansın
        if pencere is not None:
            pencere.terminate()


def takip_et(kalibrasyon):
    secenekler = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )

    kamera = cv2.VideoCapture(0)
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    gonderici = UDPGonderici()
    gecmis = {ad: deque(maxlen=3) for ad in PARMAK_ADLARI}  # 3 karelik hareketli ortalama
    kayit = None  # kalibrasyon sürerken ham ölçülerin listesi
    olcu = None
    komutlar = [0.0] * 5
    t0 = time.monotonic()
    son_zaman = -1

    with vision.HandLandmarker.create_from_options(secenekler) as bulucu:
        while True:
            ok, kare = kamera.read()
            if not ok:
                print("kameradan görüntü alınamadı")
                break

            rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
            goruntu = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            zaman = max(int((time.monotonic() - t0) * 1000), son_zaman + 1)  # artan olmalı
            son_zaman = zaman
            sonuc = bulucu.detect_for_video(goruntu, zaman)

            el_var = len(sonuc.hand_world_landmarks) > 0
            if el_var:
                # dünya noktaları metre cinsinden 3B: açılar ve oranlar kameradan bağımsız
                p = np.array([[n.x, n.y, n.z] for n in sonuc.hand_world_landmarks[0]])
                olcu = olculer(p)
                if kayit is not None:
                    kayit.append(olcu)
                for i, ad in enumerate(PARMAK_ADLARI):
                    gecmis[ad].append(komuta_cevir(olcu[ad], *kalibrasyon[ad]))
                    komutlar[i] = sum(gecmis[ad]) / len(gecmis[ad])
                noktalari_ciz(kare, sonuc.hand_landmarks[0])

            # el görülmezse bayrak 0 gider, simülasyon son pozu tutar
            gonderici.gonder(komutlar, gecerli=el_var)

            goster = cv2.flip(kare, 1)  # ayna görüntü, el daha doğal görünsün
            cubuklari_ciz(goster, komutlar, el_var, olcu)
            if kayit is not None:
                cv2.putText(goster, f"KALIBRASYON ({len(kayit)} kare): eli acin, her parmagi tek tek",
                            (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(goster, "sonuna kadar kapatip acin (yumruk yapmayin), bitince c",
                            (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow("el takibi (c: kalibrasyon, q: cik)", goster)

            tus = cv2.waitKey(1) & 0xFF
            if tus == ord("q"):
                break
            if tus == ord("c"):
                if kayit is None:
                    kayit = []
                    print("kalibrasyon başladı")
                elif len(kayit) < EN_AZ_KARE:
                    print(f"kalibrasyon iptal: yalnızca {len(kayit)} kare kaydedildi, en az {EN_AZ_KARE} gerekli")
                    kayit = None
                else:
                    kalibrasyon.update(kalibrasyon_hesapla(kayit))
                    KALIBRASYON.write_text(json.dumps(kalibrasyon, indent=2))
                    print("kalibrasyon kaydedildi (açık, kapalı):",
                          {ad: (round(a, 2), round(k, 2)) for ad, (a, k) in kalibrasyon.items()})
                    kayit = None

    kamera.release()
    cv2.destroyAllWindows()
    gonderici.kapat()


if __name__ == "__main__":
    main()
