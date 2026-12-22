"""
el_3b.py — Blender'sız 3B el görüntüleyici.

UDP'den gelen "$1,....,CS" komutlarıyla eli kendi penceresinde canlı oynatır.
mediapipe_el.py ve test_gonderici.py bunu otomatik açar; tek başına da çalışır:

    python el_3b.py

fare: sol tuş döndür, teker yakınlaştır, shift+sol tuş kaydır | r: görünümü sıfırla | q: kapat

CAD modeli: parcalar/ klasörüne her parçanın STL'i ve eklemler.json konursa
prosedürel el yerine o kullanılır (README'ye bakın).
"""

import argparse
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import pyvista as pv

from el_gonderici import PARMAK_ADLARI, mesaj_coz

PORT = 5005
YUMUSATMA = 0.35  # 0-1: her adımda hedef açıya ne kadar yaklaşılsın (1 = anında)
KLASOR = Path(__file__).resolve().parent
CAD_KLASORU = KLASOR / "parcalar"

RENK_PLASTIK = (0.85, 0.86, 0.88)
RENK_EKLEM = (0.12, 0.12, 0.13)
RENK_KOL = (0.22, 0.23, 0.26)


# ================================================================ dönüşüm yardımcıları
def oteleme(p):
    T = np.eye(4)
    T[:3, 3] = p
    return T


def euler_xyz(rx, ry, rz):
    """blender'ın XYZ euler'i: önce x, sonra y, sonra z ekseni etrafında."""
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    R = np.eye(4)
    R[:3, :3] = Rz @ Ry @ Rx
    return R


def eksen_etrafinda(eksen, aci):
    """birim eksen etrafında aci kadar dönme (rodrigues)."""
    k = np.asarray(eksen, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(4)
    R[:3, :3] = np.eye(3) + np.sin(aci) * K + (1 - np.cos(aci)) * K @ K
    return R


# ================================================================ el modeli
# her parça:
#   ust   : bağlı olduğu parça (zincirde bir önceki)
#   pim   : eklemin dünya koordinatındaki yeri (el açıkken)
#   eksen : eklemin dönme ekseni (el açıkken); pozitif yön = kapanma yönü
#   maks  : komut 1000 iken eklemin döneceği açı (derece)
#   komut : mesajdaki kaçıncı komut (0 başparmak ... 4 serçe, 5 bilek); None = sabit
#   meshler: [(mesh, renk)] — dünya koordinatında, el açıkken

# ölçüler blender_el.py'dekiyle aynı (1 birim ~ 10 cm)
PARMAK_OLCULERI = [
    ("isaret", -0.30, 0.98, [0.42, 0.26, 0.21], 0.085),
    ("orta",   -0.10, 1.00, [0.46, 0.29, 0.22], 0.088),
    ("yuzuk",   0.10, 0.98, [0.43, 0.27, 0.21], 0.085),
    ("serce",   0.30, 0.92, [0.34, 0.22, 0.19], 0.075),
]
BAS_KOK = (-0.40, 0.30, -0.04)
BAS_UZUNLUKLAR = [0.36, 0.28, 0.24]
BAS_YARICAP = 0.095
BAS_YONU = (0, np.radians(-35), np.radians(38))
MAKS_ACILAR = {  # eklem başına en büyük bükülme (derece): kök, orta, uç
    "bas": [35, 40, 60], "isaret": [80, 95, 65], "orta": [80, 95, 65],
    "yuzuk": [80, 95, 65], "serce": [80, 95, 65],
}
BILEK_MAKS = 90


def _falanks_meshleri(L, r, uc, M):
    """yerel çerçevede (eklem orijinde, +y boyunca) parça kurar, M ile dünyaya taşır."""
    meshler = [
        (pv.Cylinder(center=(0, L / 2, 0), direction=(0, 1, 0), radius=r, height=L, resolution=32), RENK_PLASTIK),
        (pv.Sphere(radius=r * 1.12, center=(0, 0, 0)), RENK_EKLEM),
    ]
    if uc:
        meshler.append((pv.Sphere(radius=r * 0.93, center=(0, L, 0)), RENK_PLASTIK))
    return [(m.transform(M, inplace=False), renk) for m, renk in meshler]


def prosedurel_el():
    parcalar = {}
    kol = pv.Cylinder(center=(0, -0.53, 0), direction=(0, 1, 0), radius=0.255, height=0.94, resolution=48)
    parcalar["kol"] = dict(ust=None, komut=None, meshler=[(kol, RENK_KOL)])

    avuc = pv.ParametricSuperEllipsoid(xradius=0.43, yradius=0.475, zradius=0.13, n1=0.25, n2=0.25)
    avuc.translate((0, 0.475, 0), inplace=True)
    parcalar["avuc"] = dict(ust="kol", pim=(0, 0, 0), eksen=(0, 1, 0), maks=BILEK_MAKS, komut=5,
                            meshler=[(avuc, RENK_PLASTIK)])

    zincirler = [(ad, oteleme((x, y, 0)), L, r) for ad, x, y, L, r in PARMAK_OLCULERI]
    zincirler.insert(0, ("bas", oteleme(BAS_KOK) @ euler_xyz(*BAS_YONU), BAS_UZUNLUKLAR, BAS_YARICAP))

    for ad, M, uzunluklar, r in zincirler:
        ust = "avuc"
        for i, L in enumerate(uzunluklar):
            parca = f"{ad}_{i + 1}"
            parcalar[parca] = dict(
                ust=ust,
                pim=M[:3, 3].copy(),
                eksen=M[:3, :3] @ np.array([-1.0, 0, 0]),  # kendi -x ekseni: avuç tarafına kapanır
                maks=MAKS_ACILAR[ad][i],
                komut=PARMAK_ADLARI.index(ad),
                meshler=_falanks_meshleri(L, r * (1 - 0.06 * i), i == 2, M),
            )
            ust = parca
            M = M @ oteleme((0, L, 0))
    return parcalar


def cad_el():
    """parcalar/eklemler.json + parcalar/<ad>.stl. STL'ler montaj koordinatında, el açık pozda."""
    tanim = json.loads((CAD_KLASORU / "eklemler.json").read_text())
    olcek = tanim.get("olcek", 1.0)
    parcalar = {}
    for ad, p in tanim["parcalar"].items():
        mesh = pv.read(CAD_KLASORU / f"{ad}.stl").scale(olcek, inplace=False)
        parcalar[ad] = dict(ust=p.get("ust"), komut=p.get("komut"), maks=p.get("maks", 0),
                            pim=np.array(p.get("pim", (0, 0, 0))) * olcek, eksen=p.get("eksen", (1, 0, 0)),
                            meshler=[(mesh, p.get("renk", RENK_PLASTIK))])
    return parcalar


def sirala(parcalar):
    """her parça kendi üst parçasından sonra gelsin."""
    sira, kalan = [], dict(parcalar)
    while kalan:
        ilerleme = False
        for ad, p in list(kalan.items()):
            if p["ust"] is None or p["ust"] in sira:
                sira.append(ad)
                del kalan[ad]
                ilerleme = True
        if not ilerleme:
            raise ValueError(f"üst parçası bulunamayan parçalar: {list(kalan)}")
    return sira


# ================================================================ sahne
class ElSahnesi:
    def __init__(self, plotter, parcalar):
        self.pl = plotter
        self.parcalar = parcalar
        self.sira = sirala(parcalar)
        self.aktorler = {
            ad: [plotter.add_mesh(m, color=renk, smooth_shading=True, specular=0.4, specular_power=20)
                 for m, renk in p["meshler"]]
            for ad, p in parcalar.items()
        }

    def poz_uygula(self, degerler):
        """degerler: 6 sayı, 0 (açık) - 1 (kapalı).
        her parçanın hareketi = üst parçanın hareketi x kendi pimi etrafında dönme."""
        hareket = {}
        for ad in self.sira:
            p = self.parcalar[ad]
            D = hareket[p["ust"]] if p["ust"] else np.eye(4)
            if p["komut"] is not None:
                aci = np.radians(p["maks"]) * degerler[p["komut"]]
                D = D @ oteleme(p["pim"]) @ eksen_etrafinda(p["eksen"], aci) @ oteleme(-np.asarray(p["pim"]))
            hareket[ad] = D
            for aktor in self.aktorler[ad]:
                aktor.user_matrix = D


def kamerayi_yerlestir(pl, cad):
    if cad:
        pl.reset_camera()
        return
    pl.camera_position = [(-3.05, 3.8, 2.05), (-0.15, 0.7, -0.1), (0, 0, 1)]


def el_yukle():
    cad = (CAD_KLASORU / "eklemler.json").exists()
    return (cad_el() if cad else prosedurel_el()), cad


# ================================================================ ana döngü
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ebeveyn", type=int, default=None, help="(otomatik) bu pencereyi açan sürecin numarası")
    args = ap.parse_args()

    soket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        soket.bind(("127.0.0.1", PORT))
    except OSError:
        print(f"port {PORT} kullanımda: başka bir alıcı (Blender ya da başka bir el_3b) açık olabilir")
        return
    soket.setblocking(False)

    parcalar, cad = el_yukle()
    pl = pv.Plotter(title="bionic el - 3B", window_size=(1000, 750))
    pl.set_background("#2b2b2b", top="#4a4a4a")
    pl.enable_lightkit()
    sahne = ElSahnesi(pl, parcalar)
    kamerayi_yerlestir(pl, cad)
    yazi = pl.add_text("veri bekleniyor", position=(12, 12), font_size=11, color="white")

    hedef = [0.0] * 6
    simdiki = [0.0] * 6
    d = dict(son_mesaj=0.0, sayac=0, son_yazi=time.time())

    def adim(_):
        son = None
        while True:  # kuyruktaki en son mesaj kullanılır
            try:
                son, _ = soket.recvfrom(128)
                d["sayac"] += 1
            except (BlockingIOError, OSError):
                break
        if son is not None:
            cozum = mesaj_coz(son.decode("ascii", "ignore"))
            if cozum is not None:
                d["son_mesaj"] = time.time()
                if cozum[0]:  # bayrak 0 ise (el görülmedi) son poz tutulur
                    hedef[:] = [k / 1000 for k in cozum[1]]

        for i in range(6):
            simdiki[i] += (hedef[i] - simdiki[i]) * YUMUSATMA
        sahne.poz_uygula(simdiki)

        simdi = time.time()
        if simdi - d["son_yazi"] > 0.5:
            hz = d["sayac"] / (simdi - d["son_yazi"])
            veri_var = simdi - d["son_mesaj"] < 0.5  # arduino'daki 0.5 s bekçiyle aynı
            durum = f"port {PORT}, " + (f"{hz:.0f} mesaj/s" if veri_var else "veri yok, son poz tutuluyor")
            degerler = "   ".join(f"{ad} {int(1000 * u):4d}" for ad, u in zip(PARMAK_ADLARI, simdiki))
            yazi.input = durum + "\n" + degerler
            d["sayac"], d["son_yazi"] = 0, simdi
            # bizi açan program (mediapipe_el / test_gonderici) kapandıysa pencere de kapansın
            if args.ebeveyn and os.getppid() != args.ebeveyn:
                pl.close()
                return
        pl.render()

    pl.add_timer_event(max_steps=10**9, duration=16, callback=adim)  # ~60 Hz
    print(f"el_3b: 127.0.0.1:{PORT} dinleniyor" + (" (CAD modeli)" if cad else ""))
    pl.show()
    soket.close()


if __name__ == "__main__":
    main()
