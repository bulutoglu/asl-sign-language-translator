import os
import csv
import random
import cv2
import mediapipe as mp
from ortak import ozellik_cikar

KOK = "dataset"
HER_HARFTEN = 400
EN_FAZLA_DENEME = 1500
ATLA = {"nothing", "del", "space"}
DOSYA = "veri/veri.csv"

def egitim_klasorunu_bul(kok):
    for yol, klasorler, _ in os.walk(kok):
        if "A" in klasorler and "B" in klasorler and "test" not in yol.lower():
            return yol
    return None

egitim = egitim_klasorunu_bul(KOK)
if egitim is None:
    print("Harf klasorleri bulunamadi. 'dataset' klasorunu kontrol et.")
    raise SystemExit

os.makedirs("veri", exist_ok=True)
print("Egitim klasoru:", egitim)
random.seed(42)
mp_hands = mp.solutions.hands

with open(DOSYA, "w", newline="") as f, \
     mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5) as eller:
    yazici = csv.writer(f)

    for harf in sorted(os.listdir(egitim)):
        if harf in ATLA:
            continue
        klasor = os.path.join(egitim, harf)
        resimler = os.listdir(klasor)
        random.shuffle(resimler)

        bulunan = 0
        for ad in resimler[:EN_FAZLA_DENEME]:
            if bulunan >= HER_HARFTEN:
                break
            resim = cv2.imread(os.path.join(klasor, ad))
            if resim is None:
                continue
            sonuc = eller.process(cv2.cvtColor(resim, cv2.COLOR_BGR2RGB))
            oz = ozellik_cikar(sonuc)
            if oz is not None:
                yazici.writerow([harf] + list(oz))
                bulunan += 1

        print(f"{harf}: {bulunan} ornek")

print("Bitti, veriler veri/veri.csv dosyasina kaydedildi.")