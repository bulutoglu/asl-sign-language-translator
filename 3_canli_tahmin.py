import cv2
import joblib
import numpy as np
import mediapipe as mp
from collections import deque, Counter
from ortak import ozellik_cikar

model = joblib.load("model.pkl")
mp_hands = mp.solutions.hands
mp_ciz = mp.solutions.drawing_utils

nokta_stili = mp_ciz.DrawingSpec(color=(235, 190, 100), thickness=2, circle_radius=2)
cizgi_stili = mp_ciz.DrawingSpec(color=(220, 220, 225), thickness=1)

ESIK = 0.6
GEREKEN_KARE = 15

son_tahminler = deque(maxlen=7)

metin = ""
son_harf = None
sayac = 0
eklendi = False

kamera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as eller:
    while True:
        basarili, kare = kamera.read()
        if not basarili:
            break
        kare = cv2.flip(kare, 1)
        yukseklik, genislik, _ = kare.shape
        sonuc = eller.process(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))

        harf = None
        guven = 0
        if sonuc.multi_hand_landmarks:
            for el in sonuc.multi_hand_landmarks:
                mp_ciz.draw_landmarks(kare, el, mp_hands.HAND_CONNECTIONS, nokta_stili, cizgi_stili)

            oz = ozellik_cikar(sonuc)
            if oz is not None:
                olasiliklar = model.predict_proba(oz.reshape(1, -1))[0]
                en_iyi = np.argmax(olasiliklar)
                if olasiliklar[en_iyi] >= ESIK:
                    son_tahminler.append((model.classes_[en_iyi], int(olasiliklar[en_iyi] * 100)))
                else:
                    son_tahminler.append((None, 0))   # emin degilse eski harfi tutma
            else:
                son_tahminler.append((None, 0))

            gecerli = [h for h, _ in son_tahminler if h is not None]
            if gecerli:
                aday, adet = Counter(gecerli).most_common(1)[0]
                if adet >= 4:   # son 7 karenin en az 4'unde ayni harf
                    harf = aday
                    guven = max(g for h, g in son_tahminler if h == harf)
        else:
            son_tahminler.clear()

        # Ayni harf belli bir sure sabit kalirsa metne 1 kez ekle
        if harf is not None and harf == son_harf:
            sayac += 1
        else:
            son_harf = harf
            sayac = 1 if harf else 0
            eklendi = False

        if harf and sayac >= GEREKEN_KARE and not eklendi:
            metin += harf
            eklendi = True

        # Yari saydam koyu antrasit ust ve alt paneller
        katman = kare.copy()
        cv2.rectangle(katman, (0, 0), (genislik, 95), (24, 24, 28), -1)
        cv2.rectangle(katman, (0, yukseklik - 32), (genislik, yukseklik), (24, 24, 28), -1)
        cv2.addWeighted(katman, 0.78, kare, 0.22, 0, kare)

        # Ince cerceveli bilgi kutulari
        cerceve_rengi = (75, 75, 82)
        cv2.rectangle(kare, (15, 12), (175, 83), cerceve_rengi, 1)
        cv2.rectangle(kare, (188, 12), (genislik - 15, 83), cerceve_rengi, 1)
        cv2.line(kare, (0, yukseklik - 32), (genislik, yukseklik - 32), cerceve_rengi, 1)

        # Sol kutu: Aktif Harf ve Guven Orani
        baslik = f"HARF  %{guven}" if harf else "HARF"
        cv2.putText(kare, baslik, (28, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (165, 170, 175), 1, cv2.LINE_AA)
        gosterilen_harf = harf if harf else "-"
        cv2.putText(kare, gosterilen_harf, (28, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (235, 190, 100), 2, cv2.LINE_AA)

        # Sag kutu: Olusan Metin
        cv2.putText(kare, "METIN", (203, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (165, 170, 175), 1, cv2.LINE_AA)
        cv2.putText(kare, metin[-22:], (203, 69),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, (245, 245, 245), 2, cv2.LINE_AA)

        # Alt kisayol bilgi bandi
        cv2.putText(kare, "SPACE: Bosluk  |  BACKSPACE: Sil  |  C: Temizle  |  Q: Cikis", (18, yukseklik - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 190, 195), 1, cv2.LINE_AA)

        cv2.imshow("Isaret Dili Cevirici", kare)

        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        elif tus == 32:
            metin += " "
        elif tus == 8:
            metin = metin[:-1]
        elif tus == ord("c"):
            metin = ""

kamera.release()
cv2.destroyAllWindows()