import os
import csv
import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

OZELLIK = 212
KENDI_AGIRLIK = 2.0           # senin verin, veri setinden 2 kat onemli
HAREKETLILER = ["J", "Z"]     # veri setindeki kareleri sorunlu olabilecek harfler
MIN_BASARI = 0.85             # bunun altindaysa o harf icin veri seti birakilir

def csv_oku(yol):
    X, y = [], []
    if os.path.exists(yol):
        with open(yol, "r") as f:
            for satir in csv.reader(f):
                if len(satir) == OZELLIK + 1:
                    y.append(satir[0])
                    X.append([float(d) for d in satir[1:]])
    return np.array(X).reshape(-1, OZELLIK), np.array(y)

def yeni_model():
    return make_pipeline(
        StandardScaler(),
        SVC(C=10, gamma="scale", probability=True, random_state=42),
    )

def egit(X_d, y_d, X_k, y_k, birakilan):
    """Veri seti (birakilan harfler haric) + kendi veri ile model egitir."""
    tut = ~np.isin(y_d, list(birakilan))
    X = np.vstack([X_d[tut], X_k])
    y = np.concatenate([y_d[tut], y_k])
    w = np.concatenate([np.ones(int(tut.sum())), np.full(len(y_k), KENDI_AGIRLIK)])
    m = yeni_model()
    m.fit(X, y, svc__sample_weight=w)
    return m

X_d, y_d = csv_oku("veri/veri.csv")
X_k, y_k = csv_oku("veri/kendi.csv")
if len(y_d) == 0:
    print("veri/veri.csv bos. Once python 0_veri_hazirla.py calistir.")
    raise SystemExit

print(f"Veri seti: {len(y_d)} ornek | Kendi veri: {len(y_k)} ornek")
print("Veri setindeki harfler:", "".join(sorted(set(y_d))))
if len(y_k):
    print("Kendi verindeki harfler:", "".join(sorted(set(y_k))))

# ---------- Kendi veri yoksa: sadece veri seti ----------
if len(y_k) == 0:
    print("\nKendi veri yok, sadece veri setiyle egitiliyor.")
    X_e, X_t, y_e, y_t = train_test_split(X_d, y_d, test_size=0.2, stratify=y_d, random_state=42)
    m = egit(X_e, y_e, X_k, y_k, set())
    tahmin = m.predict(X_t)
    print(f"Dogruluk (veri seti): {accuracy_score(y_t, tahmin):.2%}")
    print(classification_report(y_t, tahmin))
    son = egit(X_d, y_d, X_k, y_k, set())
    joblib.dump(son, "model.pkl", compress=3)
    print("Model kaydedildi: model.pkl")
    raise SystemExit

# ---------- Kendi veriyi zaman sirasina gore bol: ilk %75 egitim, son %25 test ----------
egit_idx, test_idx = [], []
for harf in np.unique(y_k):
    idx = np.where(y_k == harf)[0]
    kesim = int(len(idx) * 0.75)
    egit_idx += list(idx[:kesim])
    test_idx += list(idx[kesim:])
X_ke, y_ke = X_k[egit_idx], y_k[egit_idx]
X_kt, y_kt = X_k[test_idx], y_k[test_idx]

# ---------- 1. deneme: veri seti + kendi veri ----------
birakilan = set()
print("\nDogrulama icin egitiliyor (biraz surebilir)...")
model = egit(X_d, y_d, X_ke, y_ke, birakilan)
tahmin = model.predict(X_kt)

# J ve Z veri setiyle kotu calisiyorsa, onlar icin sadece kendi veriyi kullan
for h in HAREKETLILER:
    maske = y_kt == h
    if maske.sum() == 0:
        continue
    basari = float((tahmin[maske] == h).mean())
    print(f"  {h}: veri seti + kendi veri basarisi = {basari:.0%}")
    if basari < MIN_BASARI:
        birakilan.add(h)

if birakilan:
    print(f"\n{sorted(birakilan)} icin veri seti birakiliyor, sadece senin verin kullanilacak.")
    model = egit(X_d, y_d, X_ke, y_ke, birakilan)
    tahmin = model.predict(X_kt)

print(f"\nGERCEK DOGRULUK (senin elinden, gorulmemis kareler): {accuracy_score(y_kt, tahmin):.2%}")
print(classification_report(y_kt, tahmin))

# ---------- Son model: butun veriyle ----------
print("Son model tum veriyle egitiliyor...")
son_model = egit(X_d, y_d, X_k, y_k, birakilan)
joblib.dump(son_model, "model.pkl", compress=3)
print("Model kaydedildi: model.pkl")