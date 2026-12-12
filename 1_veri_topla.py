import os
import csv
import cv2
import mediapipe as mp
from ortak import ozellik_cikar

TUR = 2              # her harf kac tur alinsin
ORNEK_SAYISI = 100   # her turda kac ornek
DOSYA = "veri/kendi.csv"
OZELLIK = 212

girdi = input("Hangi harfleri toplayalim? (ornek: MNST): ").upper()
HARFLER = [h for h in girdi if h.isalpha()]
if not HARFLER:
    print("Harf girmedin.")
    raise SystemExit
print("Toplanacak harfler:", HARFLER)

os.makedirs("veri", exist_ok=True)
mp_hands = mp.solutions.hands
mp_ciz = mp.solutions.drawing_utils
eller = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

kamera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Eski formatta dosya varsa uzerine yaz, yeni formattaysa sonuna ekle
mod = "w"
if os.path.exists(DOSYA):
    with open(DOSYA, "r") as kontrol:
        if len(kontrol.readline().strip().split(",")) == OZELLIK + 1:
            mod = "a"

with open(DOSYA, mod, newline="") as f:
    yazici = csv.writer(f)

    for tur in range(1, TUR + 1):
        for harf in HARFLER:
            sayac = 0
            basladi = False

            while sayac < ORNEK_SAYISI:
                ok, kare = kamera.read()
                if not ok:
                    break
                kare = cv2.flip(kare, 1)
                sonuc = eller.process(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))

                if sonuc.multi_hand_landmarks:
                    mp_ciz.draw_landmarks(kare, sonuc.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)
                    if basladi:
                        oz = ozellik_cikar(sonuc)
                        if oz is not None:
                            yazici.writerow([harf] + list(oz))
                            sayac += 1

                if not basladi:
                    yazi = f"Tur {tur}/{TUR} - '{harf}' goster, hazirsan SPACE"
                else:
                    yazi = f"Tur {tur}/{TUR} - {harf}: {sayac}/{ORNEK_SAYISI} (eli yavasca oynat)"
                cv2.putText(kare, yazi, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Veri Toplama", kare)

                tus = cv2.waitKey(1) & 0xFF
                if tus == 32:
                    basladi = True
                if tus == ord("q"):
                    kamera.release()
                    cv2.destroyAllWindows()
                    raise SystemExit

kamera.release()
cv2.destroyAllWindows()
print("Bitti! veri/kendi.csv guncellendi.")