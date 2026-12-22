"""
test_gonderici.py — kamerasız test: parmakları sinüs dalgasıyla açıp kapatır.

    python test_gonderici.py              # 3B pencere açılır, parmaklar sırayla dalgalanır
    python test_gonderici.py --sabit 500  # bütün parmaklar yarı kapalı
    python test_gonderici.py --3b-yok     # pencere açma (Blender ya da başka alıcı kullanırken)
"""

import argparse
import math
import time

from el_gonderici import UDPGonderici, goruntuleyiciyi_ac

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=5005)
ap.add_argument("--sabit", type=int, default=None, help="bütün parmaklara sabit komut (0-1000)")
ap.add_argument("--periyot", type=float, default=3.0, help="bir açılıp kapanma süresi (s)")
ap.add_argument("--3b-yok", dest="pencere_yok", action="store_true", help="3B pencereyi açma")
args = ap.parse_args()

pencere = None if args.pencere_yok else goruntuleyiciyi_ac()
gonderici = UDPGonderici(port=args.port)
print(f"127.0.0.1:{args.port} adresine gönderiliyor, durdurmak için Ctrl+C")

t0 = time.time()
try:
    while True:
        t = time.time() - t0
        if args.sabit is not None:
            parmaklar = [args.sabit] * 5
        else:
            # her parmak bir öncekinden biraz geride: dalga gibi kapanır
            parmaklar = [500 - 500 * math.cos(2 * math.pi * t / args.periyot - 0.6 * i) for i in range(5)]
        satir = gonderici.gonder(parmaklar)
        print("\r" + satir.strip(), end="", flush=True)
        time.sleep(1 / 30)  # kamera gibi saniyede 30 mesaj
except KeyboardInterrupt:
    print()
finally:
    gonderici.kapat()
    if pencere is not None:
        pencere.terminate()
