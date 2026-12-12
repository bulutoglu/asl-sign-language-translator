import numpy as np

_I, _J = np.triu_indices(21, 1)   # 210 nokta çifti

def ozellik_cikar(sonuc):
    """Tek el için 212 özellik: 210 nokta arası mesafe + 2 yön değeri.
    El yoksa None döner."""
    if not sonuc.multi_hand_landmarks or not sonuc.multi_hand_world_landmarks:
        return None

    # Gerçek dünya (metre) koordinatları: kamera açısından az etkilenir
    p = np.array([[n.x, n.y, n.z] for n in sonuc.multi_hand_world_landmarks[0].landmark])
    olcek = np.linalg.norm(p[9] - p[0])          # bilek - orta parmak kökü
    if olcek < 1e-6:
        return None
    fark = p[:, None, :] - p[None, :, :]
    mesafeler = np.linalg.norm(fark, axis=2)[_I, _J] / olcek

    # Elin ekrandaki yönü
    g = np.array([[n.x, n.y] for n in sonuc.multi_hand_landmarks[0].landmark])
    yon = g[9] - g[0]
    yon = yon / (np.linalg.norm(yon) + 1e-6)

    return np.concatenate([mesafeler, [abs(yon[0]), yon[1]]])