"""
renk_hatti.py — renkli bant görüntü işleme hattı (bionic-vision planındaki 8 adım).

    1 görüntü          (sanal kamera ya da gerçek webcam, BGR)
    2 BGR -> HSV
    3 renk maskeleri   (yeşil: 4 parmak bandı, magenta: başparmak, mavi: R1/R2)
    4 morfoloji        (açma + kapama: kırıntıları sil, delikleri kapat)
    5 bloblar          (bağlı bileşenler, alan filtresi)
    6 el çerçevesi     (R1 -> R2 ekseni; bantlar eksene dik "boğum çizgisi" üzerinde sıralanır)
    7 bant ölçümü      (minAreaRect: L eksene paralel kenar, W dik kenar; x = L/W ≈ cos φ)
    8 komut            (u = (x_açık - x)/(x_açık - x_kapalı), 3 karelik ortalama, 0-1000)

başparmak için L/W tepeden bakan kamerada değişmiyor (başparmak kameranın kısalma
göremediği bir düzlemde kapanıyor). onun yerine bandın R1-R2 eksenine uzaklığı / s kullanılır.

bant kaybolursa: son değer yüksekse (> 0.8) parmak kapalı sayılır (yumrukta bantlar
görünmez olur), değilse son değer tutulur.

HSV aralıkları sanal eldivene göre. gerçek eldivende yeniden ayarlanmalı.
"""

import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ARALIKLAR = {
    "yesil":   ((40, 80, 40), (85, 255, 255)),
    "magenta": ((140, 80, 40), (175, 255, 255)),
    "mavi":    ((100, 80, 40), (130, 255, 255)),
}
MIN_ALAN = 15
PAY = 0.08           # kalibrasyonda uçlarda bırakılan pay
EN_AZ_KARE = 60      # kalibrasyon için en az kare
PARMAKLAR = ["isaret", "orta", "yuzuk", "serce"]
KALIBRASYON = Path(__file__).resolve().parent / "renk_kalibrasyon.json"


def _kirp(u):
    return min(1.0, max(0.0, u))


class RenkHatti:
    def __init__(self):
        # kalibrasyondan önce kaba değerler
        self.x_acik, self.x_kapali = [2.4] * 4, [0.45] * 4
        self.bas_acik, self.bas_kapali = 0.60, 0.45
        self.yuvalar = None          # açık elde bantların boğum çizgisindeki yerleri (s biriminde)
        self.son_R2, self.son_n = None, None
        self.gecmis = [deque(maxlen=3) for _ in range(5)]
        self.ham = [None] * 5
        self.ort = [0.0] * 5         # 0-1, 3 karelik ortalama (komut)
        self.kayit = None
        # bant eğrisi: parmak başına (x/x_açık oranları, kapanma değerleri). varsa L/W bu eğriyle
        # kapanmaya çevrilir (oran ile kapanma doğrusal değil). gerçek eldivende eğri 3B baskı
        # menteşe deneyinden, sanal eldivende modelden ölçülür. yoksa doğrusal eşleme kullanılır.
        self.egriler = None
        # eğri ölçülürken görülen açık el değeri (parmak başına L/W, başparmakta d). eğri bu değere
        # bölünerek kurulduğu için ölçüm de aynı değere bölünmeli. kalibrasyondaki x_acik bunun yerine
        # geçmez: varsayılanı bütün parmaklarda aynı (2.4) ve kalibre edilince uçlarda %8 pay içerir.
        # eğrinin açık ucu çok düz olduğundan küçük bir fark bile (yüzükte 2.32 yerine 2.4, %3)
        # açık eli %20 kapalı gösteriyordu.
        self.egri_acik = {}
        if KALIBRASYON.exists():
            d = json.loads(KALIBRASYON.read_text())
            self.x_acik, self.x_kapali = d["x_acik"], d["x_kapali"]
            self.bas_acik, self.bas_kapali = d["bas_acik"], d["bas_kapali"]

    # ------------------------------------------------------------ adım 2-4
    def maskeler(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        cekirdek = np.ones((3, 3), np.uint8)
        sonuc = {}
        for ad, (alt, ust) in ARALIKLAR.items():
            m = cv2.inRange(hsv, alt, ust)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cekirdek)
            sonuc[ad] = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cekirdek)
        return sonuc

    # ------------------------------------------------------------ adım 5
    def bloblar(self, maske):
        n, lab, st, cen = cv2.connectedComponentsWithStats(maske)
        sonuc = []
        for i in range(1, n):
            x, y, w, h, alan = st[i]
            if alan < MIN_ALAN:
                continue
            yy, xx = np.where(lab[y:y + h, x:x + w] == i)
            noktalar = np.column_stack([xx + x, yy + y]).astype(np.float32)
            sonuc.append({"merkez": np.array(cen[i]), "alan": int(alan), "rect": cv2.minAreaRect(noktalar)})
        return sonuc

    # ------------------------------------------------------------ adım 6
    def el_cercevesi(self, mavi, yesil, magenta):
        if len(mavi) < 2:
            return None
        a, b = sorted(mavi, key=lambda m: -m["alan"])[:2]
        # R2: yeşil bantlara yakın olan mavi; yumrukta bant yoksa önceki karedeki R2'ye yakın olan
        if yesil:
            hedef = np.mean([g["merkez"] for g in yesil], axis=0)
        elif self.son_R2 is not None:
            hedef = self.son_R2
        else:
            return None
        if np.linalg.norm(a["merkez"] - hedef) > np.linalg.norm(b["merkez"] - hedef):
            a, b = b, a
        R2, R1 = a["merkez"], b["merkez"]
        s = float(np.linalg.norm(R2 - R1))
        if s < 5:
            return None
        e = (R2 - R1) / s
        n = np.array([-e[1], e[0]])
        # n, başparmaktan (işaret parmağı tarafından) serçeye doğru baksın
        if magenta:
            if (magenta[0]["merkez"] - R1) @ n > 0:
                n = -n
        elif self.son_n is not None and n @ self.son_n < 0:
            n = -n
        self.son_R2, self.son_n = R2, n
        return {"R1": R1, "R2": R2, "s": s, "e": e, "n": n}

    def yuvalara_dagit(self, yesil, c):
        """her yeşil bandı bir parmağa (işaret..serçe) atar; eksik bant olabilir."""
        konum = [((g["merkez"] - c["R2"]) @ c["n"]) / c["s"] for g in yesil]
        if len(yesil) == 4:
            sira = np.argsort(konum)
            yeni = [konum[i] for i in sira]
            self.yuvalar = yeni if self.yuvalar is None else [0.9 * a + 0.1 * b for a, b in zip(self.yuvalar, yeni)]
            return {int(j): yesil[i] for j, i in enumerate(sira)}
        if self.yuvalar is None:
            return {}
        atama, bos = {}, set(range(4))
        for i in np.argsort([min(abs(k - y) for y in self.yuvalar) for k in konum]):
            j = min(bos, key=lambda j: abs(konum[i] - self.yuvalar[j]), default=None)
            if j is not None:
                atama[j] = yesil[i]
                bos.discard(j)
        return atama

    # ------------------------------------------------------------ adım 7
    @staticmethod
    def L_W(rect, eksen):
        (_, _), (w, h), aci = rect
        a = math.radians(aci)
        w_yonu = np.array([math.cos(a), math.sin(a)])
        L, W = (w, h) if abs(w_yonu @ eksen) >= abs(np.array([-w_yonu[1], w_yonu[0]]) @ eksen) else (h, w)
        return L / max(W, 1e-6)

    # ------------------------------------------------------------ tüm hat
    def isle(self, bgr):
        m = self.maskeler(bgr)
        yesil, magenta, mavi = self.bloblar(m["yesil"]), self.bloblar(m["magenta"]), self.bloblar(m["mavi"])
        magenta = sorted(magenta, key=lambda b: -b["alan"])[:1]
        c = self.el_cercevesi(mavi, yesil, magenta)
        sonuc = {"gecerli": c is not None, "cerceve": c, "bantlar": {}, "bas": None, "x": [None] * 4, "d": None}
        if c is None:  # R1/R2 yok: el kadrajda değil ya da çerçeve kurulamadı; son komut tutulur
            self.ham = [None] * 5
            sonuc["komut"] = [1000 * v for v in self.ort]
            return sonuc
        sonuc["bantlar"] = self.yuvalara_dagit(yesil, c)
        for j, g in sonuc["bantlar"].items():
            sonuc["x"][j] = self.L_W(g["rect"], c["e"])
        if magenta:
            sonuc["bas"] = magenta[0]
            sonuc["d"] = abs(float((magenta[0]["merkez"] - c["R1"]) @ c["n"])) / c["s"]
        if self.kayit is not None:
            self.kayit.append((sonuc["x"], sonuc["d"]))
        sonuc["komut"] = self.komutlar(sonuc["x"], sonuc["d"])
        return sonuc

    # ------------------------------------------------------------ adım 8
    def acik_deger(self, anahtar):
        """oranın bölüneceği açık el değeri: varsa eğriyle birlikte ölçülen, yoksa kalibrasyondaki."""
        if anahtar in self.egri_acik:
            return self.egri_acik[anahtar]
        return self.bas_acik if anahtar == "bas" else self.x_acik[anahtar]

    def komutlar(self, x, d):
        u = [None] * 5
        if d is not None:
            if self.egriler is not None and "bas" in self.egriler:
                oranlar, kapanmalar = self.egriler["bas"]
                u[0] = float(np.interp(d / self.acik_deger("bas"), oranlar, kapanmalar))
            else:
                u[0] = _kirp((self.bas_acik - d) / (self.bas_acik - self.bas_kapali))
        for i in range(4):
            if x[i] is None:
                continue
            if self.egriler is not None and i in self.egriler:
                oranlar, kapanmalar = self.egriler[i]  # oranlar artan sırada
                u[i + 1] = float(np.interp(x[i] / self.acik_deger(i), oranlar, kapanmalar))
            else:
                u[i + 1] = _kirp((self.x_acik[i] - x[i]) / (self.x_acik[i] - self.x_kapali[i]))
        self.ham = list(u)  # süzülmemiş ölçüm (bant görünmüyorsa None); kayda yazılır
        # 3 karelik ortalama: bant görünmüyorsa 0.8 üstü kapalı, altı son değer
        for i in range(5):
            v = u[i]
            if v is None:
                v = 1.0 if self.ort[i] > 0.8 else self.ort[i]
            self.gecmis[i].append(v)
            self.ort[i] = sum(self.gecmis[i]) / len(self.gecmis[i])
        return [1000 * v for v in self.ort]

    # ------------------------------------------------------------ kalibrasyon
    def kalibrasyon_tusu(self):
        """c: başlat / bitir. eli açın, parmakları tek tek sonuna kadar kapatıp açın."""
        if self.kayit is None:
            self.kayit = []
            return "kalibrasyon başladı"
        kayit, self.kayit = self.kayit, None
        if len(kayit) < EN_AZ_KARE:
            return f"kalibrasyon iptal: {len(kayit)} kare (en az {EN_AZ_KARE})"

        def suzulmus(degerler):  # 5 karelik medyan: tek karelik hatalar uç değer sayılmasın
            v = np.array(degerler)
            return np.array([np.median(v[max(0, i - 2):i + 3]) for i in range(len(v))])

        for i in range(4):
            v = [x[i] for x, _ in kayit if x[i] is not None]
            if len(v) > 10:
                v = suzulmus(v)
                if v.max() - v.min() > 0.3:
                    pay = PAY * (v.max() - v.min())
                    self.x_acik[i], self.x_kapali[i] = float(v.max() - pay), float(v.min() + pay)
        v = [d for _, d in kayit if d is not None]
        if len(v) > 10:
            v = suzulmus(v)
            if v.max() - v.min() > 0.02:
                pay = PAY * (v.max() - v.min())
                self.bas_acik, self.bas_kapali = float(v.max() - pay), float(v.min() + pay)
        KALIBRASYON.write_text(json.dumps({"x_acik": self.x_acik, "x_kapali": self.x_kapali,
                                           "bas_acik": self.bas_acik, "bas_kapali": self.bas_kapali}, indent=2))
        return ("kalibrasyon kaydedildi: L/W açık " + str([round(a, 2) for a in self.x_acik])
                + " kapalı " + str([round(k, 2) for k in self.x_kapali])
                + f" | başparmak {self.bas_acik:.3f}/{self.bas_kapali:.3f}")

    # ------------------------------------------------------------ çizim
    def ciz(self, bgr, sonuc, referans=None):
        """referans: 5 değer (0-1), verilirse her çubukta mavi çizgiyle gösterilir (ör. mediapipe)."""
        img = bgr.copy()
        c = sonuc["cerceve"]
        if c is not None:
            for ad in ("R1", "R2"):
                p = tuple(int(v) for v in c[ad])
                cv2.circle(img, p, 9, (0, 255, 255), 2)
                cv2.putText(img, ad, (p[0] + 12, p[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.line(img, tuple(int(v) for v in c["R1"]), tuple(int(v) for v in c["R2"]), (0, 255, 255), 1)
        for j, g in sonuc["bantlar"].items():
            kutu = cv2.boxPoints(g["rect"]).astype(np.int32)
            cv2.polylines(img, [kutu], True, (255, 255, 255), 1)
            p = tuple(int(v) for v in g["merkez"])
            cv2.putText(img, f"{PARMAKLAR[j][:3]} {sonuc['x'][j]:.2f}", (p[0] - 25, p[1] - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        if sonuc["bas"] is not None:
            kutu = cv2.boxPoints(sonuc["bas"]["rect"]).astype(np.int32)
            cv2.polylines(img, [kutu], True, (255, 255, 255), 1)
            p = tuple(int(v) for v in sonuc["bas"]["merkez"])
            cv2.putText(img, f"bas d={sonuc['d']:.3f}", (p[0] - 90, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (255, 255, 255), 1)
        # komut çubukları
        h = img.shape[0]
        for i, (ad, k) in enumerate(zip(["bas"] + PARMAKLAR, sonuc["komut"])):
            x = 20 + i * 60
            boy = int(120 * k / 1000)
            cv2.rectangle(img, (x, h - 40 - 120), (x + 34, h - 40), (90, 90, 90), 2)
            cv2.rectangle(img, (x, h - 40 - boy), (x + 34, h - 40), (60, 200, 60), -1)
            cv2.putText(img, ad, (x, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.putText(img, str(int(k)), (x, h - 46 - 120), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            if referans is not None:
                yr = h - 40 - int(120 * referans[i])
                cv2.line(img, (x - 4, yr), (x + 38, yr), (255, 150, 40), 3)
        if referans is not None:
            cv2.putText(img, "yesil: renk hatti (3 kare ort.)   mavi cizgi: mediapipe", (20, h - 185),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        if not sonuc["gecerli"]:
            cv2.putText(img, "el cercevesi yok (R1/R2) - son komut tutuluyor", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if self.kayit is not None:
            cv2.putText(img, f"KALIBRASYON ({len(self.kayit)} kare): parmaklari tek tek sonuna kadar "
                        "kapatip acin, bitince c", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return img
