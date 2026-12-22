"""sanal webcam görüntüsünü gerçek kameraya benzetmek için bozulmalar.

seviye 0: temiz render
seviye 1: iyi webcam, iyi ışık        (az gürültü, hafif sıkıştırma)
seviye 2: sıradan webcam, oda ışığı   (gürültü, hafif bulanıklık, biraz karanlık, soğuk ışık)
seviye 3: kötü koşul                  (çok gürültü, bulanıklık, karanlık + titreyen ışık,
                                       sıcak ışık, güçlü sıkıştırma)

sıra gerçek kameradaki gibidir: ışık -> renk sıcaklığı -> optik bulanıklık -> sensör gürültüsü
-> jpeg sıkıştırma (webcamler görüntüyü sıkıştırarak gönderir; renk yarım çözünürlükte kalır).
"""
import cv2
import numpy as np

SEVIYELER = {
    0: {},
    1: {"gurultu": 4, "jpeg": 90},
    2: {"gurultu": 8, "bulaniklik": 3, "isik": 0.85, "renk": (1.08, 1.0, 1.0), "jpeg": 75},
    3: {"gurultu": 14, "bulaniklik": 5, "isik": 0.65, "titreme": 0.08, "renk": (0.9, 1.0, 1.1), "jpeg": 60},
}
ACIKLAMA = {0: "temiz", 1: "iyi kamera", 2: "siradan kamera", 3: "kotu kosul"}


def boz(bgr, seviye, rng=np.random.default_rng()):
    a = SEVIYELER[seviye]
    if not a:
        return bgr
    img = bgr.astype(np.float32)
    isik = a.get("isik", 1.0) * (1 + a.get("titreme", 0.0) * rng.uniform(-1, 1))  # kare kare titreyen ışık
    img *= isik * np.array(a.get("renk", (1.0, 1.0, 1.0)), np.float32)             # B, G, R kazançları
    if a.get("bulaniklik"):
        img = cv2.GaussianBlur(img, (a["bulaniklik"], a["bulaniklik"]), 0)
    img += rng.normal(0, a.get("gurultu", 0), img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if a.get("jpeg"):
        _, veri = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, a["jpeg"]])
        img = cv2.imdecode(veri, cv2.IMREAD_COLOR)
    return img
