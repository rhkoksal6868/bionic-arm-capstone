"""
sanal_eldiven_model.py — siyah, renkli bantlı eldiven modeli ve onu elin sırtından
gören sanal webcam.

el_3b.py'deki elin aynısı (aynı ölçüler, aynı eklemler), şu farklarla:
    - el koyu kumaş renginde (eldiven), önkol koyu gri (kol)
    - ilk boğumların sırtında yeşil bant (28 mm boy, 13 mm en), başparmakta magenta bant
    - elin sırtında iki mavi referans: R1 bileğe yakın, R2 orta parmak kökünden 15 mm önce
    - kamera elin sırtına tepeden bakar (1280x720, ~70° yatay görüş), görüntüde parmaklar yukarıda

her eklem doğrudan açıyla (derece) sürülür, böylece MediaPipe'ın ölçtüğü açılar
olduğu gibi modele aktarılır.
"""

import json
import math
from pathlib import Path

import numpy as np
import pyvista as pv

import el_3b

BIRIM_CM = 10.0  # el_3b'deki el: 1 birim ~ 10 cm
KUMAS = (0.05, 0.05, 0.06)
KOL = (0.16, 0.16, 0.18)
YESIL = (0.05, 0.60, 0.12)
MAGENTA = (0.75, 0.05, 0.60)
MAVI = (0.05, 0.20, 0.85)

def _egri_bant(L, r, M):
    """ilk boğumun sırtında, silindir yüzeyini izleyen şerit (yerel çerçevede kurulup M ile taşınır)."""
    rr = r * 1.06
    yari_aci = (0.65 / BIRIM_CM) / rr
    n = 10
    noktalar = []
    for y in (L / 2 - 1.4 / BIRIM_CM, L / 2 + 1.4 / BIRIM_CM):
        for i in range(n + 1):
            a = -yari_aci + 2 * yari_aci * i / n
            noktalar.append([rr * math.sin(a), y, rr * math.cos(a)])
    yuzler = []
    for i in range(n):
        yuzler += [4, i, i + 1, n + 2 + i, n + 1 + i]
    return pv.PolyData(np.array(noktalar), np.array(yuzler)).transform(M, inplace=False)


def eldiven_parcalari():
    parcalar = el_3b.prosedurel_el()
    for ad, p in parcalar.items():
        renk = KOL if ad == "kol" else KUMAS
        p["meshler"] = [(m, renk) for m, _ in p["meshler"]]

    # bantlar: el_3b'nin zincir kurulumundaki ilk boğum çerçevesinin aynısı
    for ad, x, y, uzunluklar, r in el_3b.PARMAK_OLCULERI:
        M = el_3b.oteleme((x, y, 0))
        parcalar[f"{ad}_1"]["meshler"].append((_egri_bant(uzunluklar[0], r, M), YESIL))
    M = el_3b.oteleme(el_3b.BAS_KOK) @ el_3b.euler_xyz(*el_3b.BAS_YONU)
    parcalar["bas_1"]["meshler"].append((_egri_bant(el_3b.BAS_UZUNLUKLAR[0], el_3b.BAS_YARICAP, M), MAGENTA))

    # referanslar (elin sırtı z = 0.13)
    orta_kok_y = [y for ad, x, y, *_ in el_3b.PARMAK_OLCULERI if ad == "orta"][0]
    for konum in ((-0.10, 0.12), (-0.10, orta_kok_y - 1.5 / BIRIM_CM)):
        disk = pv.Cylinder(center=(konum[0], konum[1], 0.133), direction=(0, 0, 1),
                           radius=0.06, height=0.006, resolution=32)
        parcalar["avuc"]["meshler"].append((disk, MAVI))
    return parcalar


def avuc_cercevesi(p):
    """mediapipe dünya noktalarından avucun yönelimi (3x3): x işaret->serçe kökü, y bilek->orta kök."""
    x = p[17] - p[5]
    y = p[9] - p[0]
    z = np.cross(x, y)
    y = np.cross(z, x)
    return np.column_stack([v / np.linalg.norm(v) for v in (x, y, z)])


class EldivenKamerasi:
    def __init__(self, uzaklik_cm=45, boyut=(1280, 720)):
        self.parcalar = eldiven_parcalari()
        self.sira = el_3b.sirala(self.parcalar)
        self.pl = pv.Plotter(off_screen=True, window_size=boyut)
        self.pl.set_background((0.33, 0.33, 0.34))  # oda duvarı / masa
        self.aktorler = {
            ad: [self.pl.add_mesh(m, color=renk, smooth_shading=True, ambient=0.25, diffuse=0.8,
                                  specular=0.15, specular_power=10) for m, renk in p["meshler"]]
            for ad, p in self.parcalar.items()
        }
        self.pl.remove_all_lights()
        self.pl.add_light(pv.Light(position=(1.5, 0.5, 8.0), focal_point=(0, 0.6, 0), intensity=0.9,
                                   light_type="scene light"))
        self.pl.add_light(pv.Light(light_type="headlight", intensity=0.35))
        odak = (-0.05, 0.6, 0.0)
        self.pl.camera_position = [(odak[0], odak[1], uzaklik_cm / BIRIM_CM), odak, (0, 1, 0)]
        # ~70° yatay görüş, 16:9 -> dikey görüş açısı
        self.pl.camera.view_angle = math.degrees(2 * math.atan(math.tan(math.radians(35)) * boyut[1] / boyut[0]))
        self.poz({})

    def poz(self, parca_acilari, kok=None):
        """parca_acilari: {'isaret_1': derece, ...}; kok: elin bilek etrafındaki 3x3 dönmesi."""
        K = np.eye(4)
        if kok is not None:
            K[:3, :3] = kok
        hareket = {}
        for ad in self.sira:
            p = self.parcalar[ad]
            D = hareket[p["ust"]] if p["ust"] else K
            if p["komut"] is not None and ad in parca_acilari:
                pim = np.asarray(p["pim"])
                D = D @ el_3b.oteleme(pim) @ el_3b.eksen_etrafinda(p["eksen"], math.radians(parca_acilari[ad])) \
                    @ el_3b.oteleme(-pim)
            hareket[ad] = D
            for aktor in self.aktorler[ad]:
                aktor.user_matrix = D

    def goruntu(self):
        """o anki pozun kameradan görüntüsü, OpenCV'nin beklediği BGR biçiminde."""
        self.pl.render()
        rgb = self.pl.screenshot(return_img=True)
        return np.ascontiguousarray(rgb[:, :, ::-1])


EN_AZ_ADIM = 0.01  # bant eğrisinde ardışık iki nokta arasındaki en küçük oran farkı


def bant_egrileri(kamera, maks_acilar, adim=21):
    """her parmağı tek başına açıktan kapalıya getirip bandın L/W oranını ölçer.
    gerçek eldivende aynı eğriyi 3B baskı menteşe deneyi verir.
    döner: (egriler, acik). egriler renk_hatti.egriler biçiminde (oranlar açık eldeki değere
    bölünmüş); acik her parmağın açık eldeki mutlak değeri (L/W, başparmakta d), renk_hatti.egri_acik."""
    from renk_hatti import RenkHatti

    # anahtar: 0-3 dört parmak (L/W oranı), "bas" başparmak (d oranı)
    egriler, acik = {}, {}
    for anahtar, ad in [(0, "isaret"), (1, "orta"), (2, "yuzuk"), (3, "serce"), ("bas", "bas")]:
        hat = RenkHatti()
        olcumler = []
        for u in np.linspace(0, 1, adim):
            kamera.poz({f"{ad}_{j + 1}": maks_acilar[ad][j] * u for j in range(3)})
            sonuc = hat.isle(kamera.goruntu())
            x = sonuc["d"] if anahtar == "bas" else sonuc["x"][anahtar]
            if x is not None:
                olcumler.append((x, u))
        x = np.array([v for v, _ in olcumler])
        u = np.array([k for _, k in olcumler])
        # oran kapanırken azalmalı; ölçüm gürültüsüyle küçük geri dönüşleri düzelt
        x = np.minimum.accumulate(x)
        # her nokta bir öncekinden en az EN_AZ_ADIM (açık eldeki değere göre) düşük olsun. neredeyse
        # düz basamaklarda ölçüm kapanma hakkında bilgi taşımaz (ör. ortada 0.966 iki kez ölçülmüştü)
        tut = [0]
        for k in range(1, len(x)):
            if x[tut[-1]] - x[k] >= EN_AZ_ADIM * x[0]:
                tut.append(k)
        x, u = x[tut], u[tut]
        if len(x) < 3:
            print(f"uyarı: {ad} bant eğrisi ölçülemedi, doğrusal eşleme kullanılacak")
            continue
        egriler[anahtar] = (list(x[::-1] / x[0]), list(u[::-1]))   # np.interp için artan sıra
        acik[anahtar] = float(x[0])
    kamera.poz({})
    return egriler, acik


EGRI_DOSYASI = Path(__file__).resolve().parent / "bant_egrileri.json"
EGRI_ADLARI = {"bas": "bas", 0: "isaret", 1: "orta", 2: "yuzuk", 3: "serce"}


def egrileri_kaydet(egriler, yol=EGRI_DOSYASI):
    """renk_hatti.egriler -> json (parmak adıyla): {"isaret": [oranlar, kapanmalar], ...}"""
    yol.write_text(json.dumps({EGRI_ADLARI[k]: [list(map(float, o)), list(map(float, u))]
                               for k, (o, u) in egriler.items()}, indent=1))


def egrileri_yukle(yol=EGRI_DOSYASI):
    """json -> renk_hatti.egriler biçimi (anahtarlar "bas", 0-3)."""
    ters = {v: k for k, v in EGRI_ADLARI.items()}
    return {ters[ad]: (o, u) for ad, (o, u) in json.loads(Path(yol).read_text()).items()}
