"""
blender_el.py — Blender'da robot el kurar ve UDP'den gelen komutlarla canlı oynatır.

kullanım:
    1. Blender > Scripting sekmesi > Open > blender_el.py > Run Script (Alt+P)
    2. terminalde (3B pencere açılmasın diye hepsinde --3b-yok):
              python test_gonderici.py --3b-yok        (kamerasız deneme)
              python mediapipe_el.py --3b-yok          (kamera + mediapipe)
              python canli_sanal_eldiven.py --3b-yok   (sanal renkli eldiven + renk hattı)
    3. durdurmak için: aşağıda CALISTIR = False yapıp tekrar Run Script

yapı (her parça rijit bir obje, orijini kendi ekleminde):
    kol -> avuc -> isaret_1 -> isaret_2 -> isaret_3
                -> orta_1 ...  yuzuk_1 ...  serce_1 ...  bas_1 ...
bir parçayı kendi x ekseni etrafında döndürmek, o eklemi bükmek demek;
çocuk parçalar zincirde birlikte gelir.

CAD modeli kullanmak için: parçaları aynı isimlerle içe aktarın, her parçanın
orijinini eklem pimine taşıyın, zincir halinde parent'layın, EL_KUR = False yapın.
dönme ekseni ve yönü PARMAKLAR tablosundan ayarlanır.
"""

import math
import socket
import time

import bmesh
import bpy
from mathutils import Matrix, Vector

# ================================================================ ayarlar
PORT = 5005
CALISTIR = True    # False: alıcıyı durdurur
EL_KUR = True      # sahnede "avuc" yoksa prosedürel el kurar (CAD kullanırken False)
YUMUSATMA = 0.35   # 0-1: her adımda hedef açıya ne kadar yaklaşılsın (1 = anında)
KAYIT = False      # True: her adımda keyframe ekler, sonra animasyon olarak render edilir
ETIKETLER = True   # görüntünün alt kenarında her parmağın ölçülen değerini (0-1000) yazar
ETIKET_KONUMU = (0.0, -0.42, -2.0)  # kameraya göre konum (x, y, -uzaklık)
ETIKET_BOYU = 0.06

# her parmak: 3 parçanın adı, eklem başına en büyük bükülme (derece),
# dönme ekseni (0 = x, 1 = y, 2 = z) ve yönü (+1 / -1).
# komut 1000 olunca her eklem kendi en büyük açısına gider. tendonlu parmakta
# eklemler eşit bükülmediği için oranları buradan ayarlayın.
PARMAKLAR = [
    # sıra mesajdaki sırayla aynı: başparmak, işaret, orta, yüzük, serçe
    ("bas",    ["bas_1", "bas_2", "bas_3"],          [35, 40, 60],  0, -1),
    ("isaret", ["isaret_1", "isaret_2", "isaret_3"], [80, 95, 65],  0, -1),
    ("orta",   ["orta_1", "orta_2", "orta_3"],       [80, 95, 65],  0, -1),
    ("yuzuk",  ["yuzuk_1", "yuzuk_2", "yuzuk_3"],    [80, 95, 65],  0, -1),
    ("serce",  ["serce_1", "serce_2", "serce_3"],    [80, 95, 65],  0, -1),
]
# bilek (mesajdaki 6. komut): avuç kol ekseni etrafında döner
BILEK = ("avuc", 90, 1, +1)  # parça, en büyük açı (derece), eksen, yön


# ================================================================ protokol
def mesaj_coz(satir):
    """'$1,0000,0412,0998,1000,0750,0000,13' -> (gecerli_mi, [6 komut]); bozuksa None.
    (el_gonderici.py'dekinin aynısı; Blender'ın içinde ayrı dosya import etmemek için burada)"""
    satir = satir.strip()
    if not satir.startswith("$"):
        return None
    govde, _, cs = satir[1:].rpartition(",")
    govde += ","
    try:
        if int(cs, 16) != sum(govde.encode("ascii")) % 256:
            return None
        alanlar = govde[:-1].split(",")
        if len(alanlar) != 7:
            return None
        return alanlar[0] == "1", [int(a) for a in alanlar[1:]]
    except ValueError:
        return None


# ================================================================ prosedürel el
# ölçüler blender biriminde (1 birim ~ 10 cm)
AVUC_EN, AVUC_BOY, AVUC_KALINLIK = 0.86, 0.95, 0.26
# parmak: (ad, kök konumu x, kök y, uzunluklar, yarıçap)
PARMAK_OLCULERI = [
    ("isaret", -0.30, 0.98, [0.42, 0.26, 0.21], 0.085),
    ("orta",   -0.10, 1.00, [0.46, 0.29, 0.22], 0.088),
    ("yuzuk",   0.10, 0.98, [0.43, 0.27, 0.21], 0.085),
    ("serce",   0.30, 0.92, [0.34, 0.22, 0.19], 0.075),
]
BAS_KOK = (-0.40, 0.30, -0.04)
BAS_UZUNLUKLAR = [0.36, 0.28, 0.24]
BAS_YARICAP = 0.095
BAS_YONU = (0, math.radians(-35), math.radians(38))  # (bükülme, kendi ekseni etrafında, yana açılma)


def _malzeme(ad, renk, metal, puruz):
    m = bpy.data.materials.get(ad) or bpy.data.materials.new(ad)
    m.diffuse_color = (*renk, 1.0)  # viewport'ta solid modda görünen renk
    if m.node_tree is None:
        m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*renk, 1.0)
        bsdf.inputs["Metallic"].default_value = metal
        bsdf.inputs["Roughness"].default_value = puruz
    return m


def _mesh_objesi(ad, bm, malzeme, koleksiyon):
    me = bpy.data.meshes.new(ad)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    if hasattr(me, "set_sharp_from_angle"):
        me.set_sharp_from_angle(angle=math.radians(40))
    me.materials.append(malzeme)
    obj = bpy.data.objects.new(ad, me)
    koleksiyon.objects.link(obj)
    return obj


def _silindir_y(bm, y0, y1, r0, r1):
    """y ekseni boyunca y0'dan y1'e silindir (kesik koni) ekler."""
    g = bmesh.ops.create_cone(bm, cap_ends=True, segments=24,
                              radius1=r0, radius2=r1, depth=y1 - y0)
    bmesh.ops.rotate(bm, verts=g["verts"], cent=(0, 0, 0),
                     matrix=Matrix.Rotation(-math.pi / 2, 3, "X"))  # z -> y
    bmesh.ops.translate(bm, verts=g["verts"], vec=(0, (y0 + y1) / 2, 0))


def _kure(bm, merkez, r):
    g = bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=r)
    bmesh.ops.translate(bm, verts=g["verts"], vec=merkez)


def _falanks(ad, uzunluk, r, uc, mal_govde, mal_eklem, koleksiyon):
    """orijini eklemde, +y yönünde uzanan bir parmak parçası.
    eklem küresi ayrı obje (aynı parçaya bağlı) ki farklı renkte olsun."""
    bm = bmesh.new()
    _silindir_y(bm, 0.0, uzunluk, r, r * 0.93)
    if uc:
        _kure(bm, (0, uzunluk, 0), r * 0.93)  # parmak ucu
    govde = _mesh_objesi(ad, bm, mal_govde, koleksiyon)

    bm = bmesh.new()
    _kure(bm, (0, 0, 0), r * 1.12)
    eklem = _mesh_objesi(ad + "_eklem", bm, mal_eklem, koleksiyon)
    eklem.parent = govde
    return govde


def el_kur():
    kol_adi = "BionicEl"
    koleksiyon = bpy.data.collections.get(kol_adi)
    if koleksiyon is None:
        koleksiyon = bpy.data.collections.new(kol_adi)
        bpy.context.scene.collection.children.link(koleksiyon)

    # başlangıç sahnesindeki varsayılan küpü kaldır
    kup = bpy.data.objects.get("Cube")
    if kup and kup.type == "MESH" and len(kup.data.vertices) == 8:
        bpy.data.objects.remove(kup, do_unlink=True)

    mal_plastik = _malzeme("el_plastik", (0.82, 0.83, 0.85), 0.0, 0.45)
    mal_eklem = _malzeme("el_eklem", (0.08, 0.08, 0.09), 0.6, 0.35)
    mal_kol = _malzeme("el_kol", (0.15, 0.16, 0.18), 0.3, 0.5)

    # kol (önkol): bilekten aşağı doğru
    bm = bmesh.new()
    _silindir_y(bm, -1.0, -0.06, 0.24, 0.27)
    kol = _mesh_objesi("kol", bm, mal_kol, koleksiyon)

    # avuç: orijini bilekte, +y yönünde
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * AVUC_EN, (v.co.y + 0.5) * AVUC_BOY, v.co.z * AVUC_KALINLIK))
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.07, segments=4, profile=0.5,
                    affect="EDGES", clamp_overlap=True)
    avuc = _mesh_objesi("avuc", bm, mal_plastik, koleksiyon)
    avuc.parent = kol

    # dört parmak
    for ad, x, y, uzunluklar, r in PARMAK_OLCULERI:
        ust = avuc
        konum = (x, y, 0.0)
        for i, L in enumerate(uzunluklar):
            p = _falanks(f"{ad}_{i + 1}", L, r * (1 - 0.06 * i), i == 2,
                         mal_plastik, mal_eklem, koleksiyon)
            p.parent = ust
            p.location = konum
            ust, konum = p, (0, L, 0)

    # başparmak: avucun yanından, yana açık ve kendi ekseninde dönük
    ust, konum = avuc, BAS_KOK
    for i, L in enumerate(BAS_UZUNLUKLAR):
        p = _falanks(f"bas_{i + 1}", L, BAS_YARICAP * (1 - 0.06 * i), i == 2,
                     mal_plastik, mal_eklem, koleksiyon)
        p.parent = ust
        p.location = konum
        if i == 0:
            p.rotation_euler = BAS_YONU
        ust, konum = p, (0, L, 0)

    _kamera_ve_isik(koleksiyon)


def _kamera_ve_isik(koleksiyon):
    sahne = bpy.context.scene
    hedef = Vector((-0.15, 0.7, -0.1))

    kam = bpy.data.objects.get("El_Kamera")
    if kam is None:
        kam = bpy.data.objects.new("El_Kamera", bpy.data.cameras.new("El_Kamera"))
        koleksiyon.objects.link(kam)
    kam.location = Vector((-2.3, 3.0, 1.5))  # başparmak tarafından, önden ve yukarıdan
    kam.rotation_euler = (hedef - kam.location).to_track_quat("-Z", "Y").to_euler()
    kam.data.lens = 40
    sahne.camera = kam

    for ad, tip, konum, guc in [("El_Gunes", "SUN", (2, -2, 4), 3.0),
                                ("El_Dolgu", "AREA", (-3, -1, 2), 300.0)]:
        isik = bpy.data.objects.get(ad)
        if isik is None:
            veri = bpy.data.lights.new(ad, tip)
            isik = bpy.data.objects.new(ad, veri)
            koleksiyon.objects.link(isik)
        isik.location = konum
        isik.rotation_euler = (hedef - Vector(konum)).to_track_quat("-Z", "Y").to_euler()
        isik.data.energy = guc
        if tip == "AREA":
            isik.data.size = 3.0


# ================================================================ poz
def dinlenme_kaydet():
    """her parçanın başlangıç dönüşünü saklar; komut bunun üstüne eklenir.
    (CAD parçaları sıfırdan farklı bir dönüşle gelse bile doğru çalışsın diye)"""
    adlar = [p for _, parcalar, *_ in PARMAKLAR for p in parcalar] + [BILEK[0]]
    for ad in adlar:
        obj = bpy.data.objects.get(ad)
        if obj is not None and "el_dinlenme" not in obj:
            obj["el_dinlenme"] = list(obj.rotation_euler)


def poz_uygula(degerler, kayit_karesi=None):
    """degerler: 6 sayı, 0 (açık) - 1 (kapalı)."""
    hedefler = [(p, m, eksen, yon, degerler[i])
                for i, (_, parcalar, maks, eksen, yon) in enumerate(PARMAKLAR)
                for p, m in zip(parcalar, maks)]
    hedefler.append((BILEK[0], BILEK[1], BILEK[2], BILEK[3], degerler[5]))

    for ad, maks, eksen, yon, u in hedefler:
        obj = bpy.data.objects.get(ad)
        if obj is None or "el_dinlenme" not in obj:
            continue
        r = list(obj["el_dinlenme"])
        r[eksen] += yon * math.radians(maks) * u
        obj.rotation_euler = r
        if kayit_karesi is not None:
            obj.keyframe_insert("rotation_euler", frame=kayit_karesi)


# ================================================================ değer etiketleri
def etiketleri_kur():
    """kameraya bağlı tek satırlık bir yazı: kamera nereye bakarsa baksın görüntünün altında durur."""
    kamera = bpy.context.scene.camera
    if kamera is None or bpy.data.objects.get("el_etiketler") is not None:
        return
    yazi = bpy.data.curves.new("el_etiketler", "FONT")
    yazi.size = ETIKET_BOYU
    yazi.align_x = "CENTER"
    mal = _malzeme("el_yazi", (0.92, 0.92, 0.95), 0.0, 0.6)
    bsdf = mal.node_tree.nodes.get("Principled BSDF")
    if bsdf and "Emission Strength" in bsdf.inputs:  # ışıktan bağımsız parlak yazı
        bsdf.inputs["Emission Color"].default_value = (1, 1, 1, 1)
        bsdf.inputs["Emission Strength"].default_value = 0.8
    yazi.materials.append(mal)
    obj = bpy.data.objects.new("el_etiketler", yazi)
    obj.parent = kamera
    obj.location = ETIKET_KONUMU
    (bpy.data.collections.get("BionicEl") or bpy.context.scene.collection).objects.link(obj)
    etiketleri_yaz([0] * 5)


def etiketleri_yaz(degerler):
    """degerler: 5 sayı, 0-1."""
    obj = bpy.data.objects.get("el_etiketler")
    if obj is None:
        return
    yeni = "     ".join(f"{ad} {int(round(u * 1000))}" for (ad, *_), u in zip(PARMAKLAR, degerler))
    if obj.data.body != yeni:  # yalnızca değişince yaz
        obj.data.body = yeni


def _etiket_kare(sahne, *args):
    """animasyon oynatılırken / render alınırken her karede, o karede kaydedilmiş değerleri yazar
    (yazı içeriği keyframe'lenemediği için kayıt sırasında sahnede saklanır)."""
    kayit = sahne.get("el_etiket_kayit")
    if kayit is not None:
        degerler = kayit.get(str(sahne.frame_current))
        if degerler is not None:
            etiketleri_yaz([v / 1000 for v in degerler])


def etiket_isleyiciyi_kaydet():
    isleyiciler = bpy.app.handlers.frame_change_pre
    for h in list(isleyiciler):  # script tekrar çalıştırılınca eskisi silinsin
        if getattr(h, "__name__", "") == "_etiket_kare":
            isleyiciler.remove(h)
    isleyiciler.append(_etiket_kare)


# ================================================================ alıcı
def _durum():
    # script her çalıştırıldığında modül yeniden yüklenir; eski soketi ve
    # zamanlayıcıyı bulup kapatabilmek için Blender'ın kalıcı sözlüğünde tutulur
    return bpy.app.driver_namespace.setdefault("bionic_el", {})


def _durum_yazisi(metin):
    if bpy.app.background:
        return
    try:
        for pencere in bpy.context.window_manager.windows:
            pencere.workspace.status_text_set(metin)
    except Exception:
        pass


def alici_durdur():
    d = _durum()
    f = d.get("zamanlayici")
    if f is not None and bpy.app.timers.is_registered(f):
        bpy.app.timers.unregister(f)
    if d.get("soket") is not None:
        d["soket"].close()
    if d.get("son_kayit_karesi"):
        bpy.context.scene.frame_end = d["son_kayit_karesi"]
    d.clear()
    _durum_yazisi(None)


def alici_baslat():
    alici_durdur()
    dinlenme_kaydet()

    soket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    soket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    soket.bind(("127.0.0.1", PORT))
    soket.setblocking(False)

    hedef = [0.0] * 6   # son gelen komut (0-1)
    simdiki = [0.0] * 6  # ekranda gösterilen (yumuşatılmış)
    d = _durum()
    d.update(soket=soket, son_mesaj=0.0, sayac=0, son_yazi=0.0, son_kayit_karesi=0)
    if KAYIT:  # yeni kayıt eskisinin etiket değerlerini siler
        bpy.context.scene["el_etiket_kayit"] = {}

    def guncelle():
        # kuyrukta biriken mesajlardan yalnızca en sonuncusu kullanılır
        son = None
        while True:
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

        kare = None
        if KAYIT:
            kare = bpy.context.scene.frame_current
        poz_uygula(simdiki, kare)
        if ETIKETLER:
            etiketleri_yaz(hedef[:5])  # etikette ölçülen değer (yumuşatılmamış)
        if KAYIT:
            bpy.context.scene["el_etiket_kayit"][str(kare)] = [int(round(v * 1000)) for v in hedef[:5]]
            d["son_kayit_karesi"] = kare
            bpy.context.scene.frame_current = kare + 1

        simdi = time.time()
        if simdi - d["son_yazi"] > 0.5:
            hz = d["sayac"] / (simdi - d["son_yazi"]) if d["son_yazi"] else 0
            veri_var = simdi - d["son_mesaj"] < 0.5  # arduino'daki 0.5 s bekçiyle aynı
            _durum_yazisi(f"el sim | port {PORT} | "
                          + (f"{hz:.0f} mesaj/s" if veri_var else "veri yok, son poz tutuluyor")
                          + (" | KAYIT" if KAYIT else ""))
            d["sayac"], d["son_yazi"] = 0, simdi

        return 1 / 30 if KAYIT else 1 / 60

    d["zamanlayici"] = guncelle
    bpy.app.timers.register(guncelle, first_interval=0.0)
    print(f"el sim: 127.0.0.1:{PORT} dinleniyor")


# ================================================================ çalıştır
if EL_KUR and bpy.data.objects.get("avuc") is None:
    el_kur()

if ETIKETLER:
    etiketleri_kur()
    etiket_isleyiciyi_kaydet()

if CALISTIR:
    alici_baslat()
else:
    alici_durdur()
    print("el sim durduruldu")
