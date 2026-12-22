"""
el_gonderici.py — robot ele ya da simülasyona komut gönderen küçük modül.

Mesaj biçimi, Arduino için belirlenen satırın aynısı:

    $1,0000,0412,0998,1000,0750,0000,13\n
     |  '----------- 6 komut ----------' '- checksum (2 hex)
     '- geçerlilik bayrağı (1 = el görüldü, 0 = görülmedi)

komut sırası : başparmak, işaret, orta, yüzük, serçe, bilek
komut aralığı: 0 = tam açık, 1000 = tam kapalı
checksum     : '$'tan sonraki karakterlerin (son virgül dahil) ASCII toplamı mod 256

Simülasyon bu satırı UDP'den alır; Arduino aynı satırı seri porttan alır.
Böylece komutu üreten taraf (MediaPipe ya da eldiven) hiç değişmeden ikisine de gönderebilir.
"""

import socket

PARMAK_ADLARI = ("bas", "isaret", "orta", "yuzuk", "serce")


def checksum(govde: str) -> int:
    """'$'tan sonraki kısmın (son virgül dahil) ASCII toplamı mod 256."""
    return sum(govde.encode("ascii")) % 256


def mesaj_olustur(komutlar, gecerli=True) -> str:
    """6 komuttan (0-1000) protokol satırını kurar."""
    if len(komutlar) != 6:
        raise ValueError(f"6 komut bekleniyordu, {len(komutlar)} geldi")
    alanlar = ["1" if gecerli else "0"]
    for k in komutlar:
        k = max(0, min(1000, int(round(k))))  # 0-1000 aralığına kırp
        alanlar.append(f"{k:04d}")
    govde = ",".join(alanlar) + ","
    return f"${govde}{checksum(govde):02X}\n"


def mesaj_coz(satir: str):
    """Satırı çözer. Bozuksa None, sağlamsa (gecerli_mi, [6 komut]) döner."""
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
    """el_3b.py'yi (3B el penceresi) ayrı bir süreç olarak başlatır."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    yol = Path(__file__).resolve().parent / "el_3b.py"
    # start_new_session: terminalde basılan Ctrl+C pencereye gitmesin, onu biz kapatalım
    return subprocess.Popen([sys.executable, str(yol), "--ebeveyn", str(os.getpid())],
                            start_new_session=True)


class UDPGonderici:
    """Komutları UDP ile gönderir (varsayılan: aynı bilgisayar, port 5005)."""

    def __init__(self, host="127.0.0.1", port=5005):
        self.adres = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def gonder(self, parmaklar, bilek=0, gecerli=True) -> str:
        """parmaklar: 5 değer, 0 (açık) - 1000 (kapalı). Gönderilen satırı döndürür."""
        satir = mesaj_olustur(list(parmaklar) + [bilek], gecerli)
        self.sock.sendto(satir.encode("ascii"), self.adres)
        return satir

    def kapat(self):
        self.sock.close()


if __name__ == "__main__":
    # küçük öz-test: protokoldeki örnek satırın checksum'u 13 çıkmalı
    ornek = mesaj_olustur([0, 412, 998, 1000, 750, 0])
    print(ornek.strip())
    assert ornek.strip() == "$1,0000,0412,0998,1000,0750,0000,13"
    assert mesaj_coz(ornek) == (True, [0, 412, 998, 1000, 750, 0])
    assert mesaj_coz("$1,0000,0412,0998,1000,0750,0000,14") is None  # bozuk checksum
    print("protokol testi geçti")
