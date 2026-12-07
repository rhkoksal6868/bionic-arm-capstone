import socket

PARMAK_ADLARI = ("bas", "isaret", "orta", "yuzuk", "serce")


def checksum(govde: str) -> int:
    return sum(govde.encode("ascii")) % 256

def mesaj_olustur(komutlar, gecerli=True) -> str:
    """6 komuttan (0-1000) protokol satırını kurar."""
    if len(komutlar) != 6:
        raise ValueError(f"6 komut bekleniyordu, {len(komutlar)} geldi")
    alanlar = ["1" if gecerli else "0"]
    for k in komutlar:
        k = max(0, min(1000, int(round(k))))
        alanlar.append(f"{k:04d}")
    govde = ",".join(alanlar) + ","
    return f"${govde}{checksum(govde):02X}\n"


def mesaj_coz(satir: str):
   
    satir = satir.strip()
    if not satir.startswith("$"):
        return None
    govde, _, cs = satir[1:].rpartition(",")
    govde += ","
    try:
        if int(cs, 16) != checksum(govde):
            return None
        alanlar = govde[:-1].split(",")
        if len(alanlar) != 7:
            return None
        return alanlar[0] == "1", [int(a) for a in alanlar[1:]]
    except ValueError:
        return None


def goruntuleyiciyi_ac():

    import os
    import subprocess
    import sys
    from pathlib import Path

    yol = Path(__file__).resolve().parent / "el_3b.py"
   
    return subprocess.Popen([sys.executable, str(yol), "--ebeveyn", str(os.getpid())],
                            start_new_session=True)


class UDPGonderici:

    def __init__(self, host="127.0.0.1", port=5005):
        self.adres = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def gonder(self, parmaklar, bilek=0, gecerli=True) -> str:
        satir = mesaj_olustur(list(parmaklar) + [bilek], gecerli)
        self.sock.sendto(satir.encode("ascii"), self.adres)
        return satir

    def kapat(self):
        self.sock.close()


if __name__ == "__main__":
    ornek = mesaj_olustur([0, 412, 998, 1000, 750, 0])
    print(ornek.strip())
    assert ornek.strip() == "$1,0000,0412,0998,1000,0750,0000,13"
    assert mesaj_coz(ornek) == (True, [0, 412, 998, 1000, 750, 0])
    assert mesaj_coz("$1,0000,0412,0998,1000,0750,0000,14") is None
    print("protokol testi geçti")
