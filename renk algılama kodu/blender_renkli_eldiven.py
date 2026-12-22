"""
blender_renkli_eldiven.py — sanal renkli eldiven: gerçek eldiven yokken görüntü işleme
hattını denemek için, parmak açıları BİLİNEN webcam görüntüleri üretir.

ne yapar:
    - blender_el.py'nin kurduğu eli koyu bir eldivene çevirir
    - ilk boğumların sırtına yeşil bant, başparmağa magenta bant, elin sırtına
      iki mavi referans (R1 bileğe yakın, R2 orta parmak kökünden ~15 mm önce) koyar
    - elin sırtına tepeden bakan, webcam gibi bir kamera kurar (1280x720, ~70° yatay görüş)
    - parmakları belirli pozlara getirip her kareyi PNG olarak kaydeder ve her karedeki
      gerçek eklem açılarını CSV'ye yazar (görüntü işlemenin sonucunu bununla karşılaştırırsınız)

kullanım:
    1. önce blender_el.py'yi çalıştırın (el kurulur)
    2. sonra bu scripti açıp Run Script. RENDER = False ise yalnızca sahne hazırlanır,
       kamerayı görmek için viewport'ta numpad 0.
"""

import csv
import math
import os
import random

import bmesh
import bpy
from mathutils import Euler, Matrix

# ================================================================ ayarlar
CIKTI_KLASORU = os.path.expanduser("~/Desktop/bionic-vision/data/sentetik")
RENDER = True            # False: sadece sahneyi hazırla, render alma
MOD = "tarama"           # "tarama": parmaklar tek tek, sonra hep birlikte açılıp kapanır
                         # "rastgele": her karede her parmak rastgele bir pozda
KARE_SAYISI = 120        # yalnızca "rastgele" modda
ADIM = 24                # "tarama"da bir açılıp kapanma kaç kare sürsün
KAMERA_UZAKLIK_CM = 55   # webcam ile elin sırtı arası (planınızda 40-70 cm)
EGIM_DERECE = 0          # >0 ise el her karede bu kadara kadar rastgele eğilir (dayanıklılık testi)
TOHUM = 1                # aynı tohum = aynı rastgele pozlar
MOTOR = "EEVEE"          # "EEVEE" hızlı, "CYCLES" daha gerçekçi ama yavaş

# blender_el.py'deki PARMAKLAR tablosuyla AYNI olmalı (eklem başına en büyük açı, derece)
PARMAKLAR = [
    ("bas",    ["bas_1", "bas_2", "bas_3"],          [35, 40, 60]),
    ("isaret", ["isaret_1", "isaret_2", "isaret_3"], [80, 95, 65]),
    ("orta",   ["orta_1", "orta_2", "orta_3"],       [80, 95, 65]),
    ("yuzuk",  ["yuzuk_1", "yuzuk_2", "yuzuk_3"],    [80, 95, 65]),
    ("serce",  ["serce_1", "serce_2", "serce_3"],    [80, 95, 65]),
]
BIRIM_CM = 10.0  # blender_el.py'deki el: 1 blender birimi ~ 10 cm


# ================================================================ malzemeler
def malzeme(ad, renk, puruz=0.6):
    m = bpy.data.materials.get(ad) or bpy.data.materials.new(ad)
    m.diffuse_color = (*renk, 1.0)
    if m.node_tree is None:
        m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*renk, 1.0)
        bsdf.inputs["Roughness"].default_value = puruz
        bsdf.inputs["Metallic"].default_value = 0.0
    return m


def eldiveni_giydir():
    """avuç ve parmak parçalarının malzemesini koyu kumaşla değiştirir (eskisini saklar)."""
    kumas = malzeme("eldiven_kumas", (0.025, 0.025, 0.03), 0.95)
    adlar = ["avuc"] + [p for _, parcalar, _ in PARMAKLAR for p in parcalar]
    adlar += [a + "_eklem" for a in adlar]
    for ad in adlar:
        obj = bpy.data.objects.get(ad)
        if obj is None or not obj.data.materials:
            continue
        if "eski_malzeme" not in obj:
            obj["eski_malzeme"] = obj.data.materials[0].name
        obj.data.materials[0] = kumas


# ================================================================ bantlar ve referanslar
def egri_bant(ad, parca, yaricap, y_orta, uzunluk, genislik, mal):
    """parçanın sırtına (yerel +z) oturan, silindir yüzeyini izleyen ince bir şerit."""
    if bpy.data.objects.get(ad):
        return
    r = yaricap * 1.04  # yüzeyin hemen üstünde
    yari_aci = (genislik / 2) / r
    bm = bmesh.new()
    n = 10
    satirlar = []
    for y in (y_orta - uzunluk / 2, y_orta + uzunluk / 2):
        satir = []
        for i in range(n + 1):
            a = -yari_aci + 2 * yari_aci * i / n
            satir.append(bm.verts.new((r * math.sin(a), y, r * math.cos(a))))
        satirlar.append(satir)
    for i in range(n):
        bm.faces.new((satirlar[0][i], satirlar[0][i + 1], satirlar[1][i + 1], satirlar[1][i]))
    me = bpy.data.meshes.new(ad)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mal)
    obj = bpy.data.objects.new(ad, me)
    bpy.data.collections["BionicEl"].objects.link(obj)
    obj.parent = parca


def disk(ad, ust, konum, yaricap, mal):
    if bpy.data.objects.get(ad):
        return
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=yaricap, radius2=yaricap, depth=0.006)
    me = bpy.data.meshes.new(ad)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mal)
    obj = bpy.data.objects.new(ad, me)
    bpy.data.collections["BionicEl"].objects.link(obj)
    obj.parent = ust
    obj.location = konum


def parca_olculeri(obj):
    """falanks mesh'inden yarıçap ve uzunluk (blender_el.py'de +y boyunca kurulu)."""
    xs = [abs(v.co.x) for v in obj.data.vertices]
    ys = [v.co.y for v in obj.data.vertices]
    return max(xs), max(ys)


def isaretleri_koy():
    yesil = malzeme("bant_yesil", (0.03, 0.55, 0.08), 0.5)
    magenta = malzeme("bant_magenta", (0.65, 0.02, 0.50), 0.5)
    mavi = malzeme("bant_mavi", (0.02, 0.12, 0.75), 0.5)
    for ad, parcalar, _ in PARMAKLAR:
        p = bpy.data.objects[parcalar[0]]  # ilk boğum
        r, L = parca_olculeri(p)
        # 28 mm boyunda, 13 mm eninde şerit, boğumun ortasında
        egri_bant(f"bant_{ad}", p, r, L / 2, 2.8 / BIRIM_CM, 1.3 / BIRIM_CM, magenta if ad == "bas" else yesil)
    avuc = bpy.data.objects["avuc"]
    ust_yuz = max(v.co.z for v in avuc.data.vertices) + 0.003
    orta_kok_y = bpy.data.objects["orta_1"].location.y
    disk("R1", avuc, (-0.10, 0.12, ust_yuz), 0.06, mavi)                       # bileğe yakın
    disk("R2", avuc, (-0.10, orta_kok_y - 1.5 / BIRIM_CM, ust_yuz), 0.06, mavi)  # orta parmak kökünden 15 mm önce


# ================================================================ kamera ve ışık
def webcam_kur():
    kam = bpy.data.objects.get("Webcam")
    if kam is None:
        kam = bpy.data.objects.new("Webcam", bpy.data.cameras.new("Webcam"))
        bpy.data.collections["BionicEl"].objects.link(kam)
    # elin sırtına tepeden bakar; görüntüde parmaklar yukarıda
    kam.location = (-0.05, 0.7, KAMERA_UZAKLIK_CM / BIRIM_CM)
    kam.rotation_euler = (0, 0, 0)
    kam.data.sensor_fit = "HORIZONTAL"
    kam.data.sensor_width = 36
    kam.data.lens = 18 / math.tan(math.radians(35))  # ~70° yatay görüş, tipik webcam
    sahne = bpy.context.scene
    sahne.camera = kam
    sahne.render.resolution_x, sahne.render.resolution_y = 1280, 720
    sahne.render.resolution_percentage = 100

    isik = bpy.data.objects.get("Oda_Isigi")
    if isik is None:
        isik = bpy.data.objects.new("Oda_Isigi", bpy.data.lights.new("Oda_Isigi", "AREA"))
        bpy.data.collections["BionicEl"].objects.link(isik)
    isik.location = (1.5, 0.0, 7.0)
    isik.rotation_euler = (math.radians(10), math.radians(12), 0)
    isik.data.size = 6.0
    isik.data.energy = 250
    # blender_el.py'nin sunum ışıkları eski kameraya göre ayarlı: bu görüntüde kullanılmasın
    for ad in ("El_Gunes", "El_Dolgu", "Light"):
        obj = bpy.data.objects.get(ad)
        if obj is not None:
            obj.hide_render = True


def motoru_sec():
    sahne = bpy.context.scene
    if MOTOR == "CYCLES":
        sahne.render.engine = "CYCLES"
        sahne.cycles.samples = 32
        sahne.cycles.use_denoising = True
        return
    for ad in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):  # blender 5.x / 4.2-4.4
        try:
            sahne.render.engine = ad
            return
        except TypeError:
            continue


# ================================================================ poz
def dinlenme_kaydet():
    for _, parcalar, _ in PARMAKLAR:
        for ad in parcalar:
            obj = bpy.data.objects[ad]
            if "el_dinlenme" not in obj:
                obj["el_dinlenme"] = list(obj.rotation_euler)
    kol = bpy.data.objects["kol"]
    if "el_dinlenme" not in kol:
        kol["el_dinlenme"] = list(kol.rotation_euler)


def poz_ver(u, egim=(0.0, 0.0)):
    """u: 5 değer 0 (açık) - 1 (kapalı). eklem açıları (derece) sözlüğünü döndürür."""
    acilar = {}
    for (ad, parcalar, maks), ui in zip(PARMAKLAR, u):
        acilar[ad] = []
        for parca, m in zip(parcalar, maks):
            obj = bpy.data.objects[parca]
            r = list(obj["el_dinlenme"])
            r[0] -= math.radians(m) * ui  # blender_el.py ile aynı: x ekseni, avuç tarafına
            obj.rotation_euler = r
            acilar[ad].append(m * ui)
    kol = bpy.data.objects["kol"]
    r = list(kol["el_dinlenme"])
    kol.rotation_euler = (r[0] + math.radians(egim[0]), r[1] + math.radians(egim[1]), r[2])
    return acilar


def pozlar():
    rng = random.Random(TOHUM)
    if MOD == "rastgele":
        for _ in range(KARE_SAYISI):
            yield [rng.random() for _ in range(5)], (rng.uniform(-EGIM_DERECE, EGIM_DERECE),
                                                   rng.uniform(-EGIM_DERECE, EGIM_DERECE))
        return
    # tarama: her parmak tek başına 0 -> 1 -> 0, sonunda hepsi birlikte
    dalga = [0.5 - 0.5 * math.cos(2 * math.pi * k / ADIM) for k in range(ADIM)]
    for i in range(6):
        for d in dalga:
            u = [d] * 5 if i == 5 else [d if j == i else 0.0 for j in range(5)]
            egim = (rng.uniform(-EGIM_DERECE, EGIM_DERECE), rng.uniform(-EGIM_DERECE, EGIM_DERECE))
            yield u, egim


# ================================================================ çalıştır
if bpy.data.objects.get("avuc") is None:
    raise RuntimeError("önce blender_el.py'yi çalıştırın (el kurulmadı)")

# blender_el.py'nin canlı alıcısı açıksa durdur: render sırasında pozu o değiştirmesin
durum = bpy.app.driver_namespace.get("bionic_el", {})
if durum.get("zamanlayici") and bpy.app.timers.is_registered(durum["zamanlayici"]):
    bpy.app.timers.unregister(durum["zamanlayici"])
    print("blender_el alıcısı durduruldu")

eldiveni_giydir()
isaretleri_koy()
webcam_kur()
motoru_sec()
dinlenme_kaydet()
etiket = bpy.data.objects.get("el_etiketler")
if etiket is not None:
    etiket.hide_render = True  # sentetik görüntüde yazı olmasın

if RENDER:
    os.makedirs(CIKTI_KLASORU, exist_ok=True)
    yol = os.path.join(CIKTI_KLASORU, "gercek_acilar.csv")
    with open(yol, "w", newline="") as f:
        yazar = csv.writer(f)
        baslik = ["kare", "dosya", "egim_x", "egim_y"]
        for ad, _, _ in PARMAKLAR:
            baslik += [f"komut_{ad}", f"mcp_{ad}", f"pip_{ad}", f"dip_{ad}"]
        yazar.writerow(baslik)
        for k, (u, egim) in enumerate(pozlar()):
            acilar = poz_ver(u, egim)
            dosya = f"kare_{k:04d}.png"
            sahne = bpy.context.scene
            sahne.render.filepath = os.path.join(CIKTI_KLASORU, dosya)
            bpy.ops.render.render(write_still=True)
            satir = [k, dosya, round(egim[0], 2), round(egim[1], 2)]
            for (ad, _, _), ui in zip(PARMAKLAR, u):
                satir += [round(1000 * ui)] + [round(a, 2) for a in acilar[ad]]
            yazar.writerow(satir)
            print(f"{k + 1} kare", end="\r")
    poz_ver([0.0] * 5)
    print(f"\nbitti: {CIKTI_KLASORU}")
