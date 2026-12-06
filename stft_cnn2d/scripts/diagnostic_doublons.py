"""Diagnostic des doublons PhysioNet/CinC 2016.

Par défaut LECTURE SEULE : tout est affiché sur la sortie standard.
Avec --ecrire, écrit uniquement les deux tables de traçabilité des recouvrements
partiels (training-a..f) lues par opti_cardial.ipynb :
  metadonnees/recouvrements_composantes.csv  (chemin_relatif -> composante)
  metadonnees/recouvrements_paires.csv       (paires, positions et longueurs en échantillons)
Usage : python scripts/diagnostic_doublons.py [--ecrire]  (depuis stft_cnn2d/ ; données : donnees/challenge-2016/)
Sans le dossier validation/ (non versionné), les sections 1 et 2, les quasi-doublons de validation (4)
et la variante « validation incluse » (5) sont sautées avec un message ; --ecrire n'en dépend pas.
"""
import argparse
import csv
import hashlib
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from sklearn.model_selection import StratifiedGroupKFold

racine = Path("donnees/challenge-2016")
assert racine.is_dir(), f"Dossier introuvable : {racine.resolve()} (lancer depuis stft_cnn2d/)."
VALIDATION_PRESENTE = (racine / "validation" / "REFERENCE.csv").is_file()
MESSAGE_SANS_VALIDATION = ("dossier validation/ absent de donnees/challenge-2016/ (non versionné) : "
                           "section sautée")
GRAINE, N_PLIS = 42, 5
FREQUENCE = 2000
TAILLE_FENETRE, PAS = 5 * FREQUENCE, int(2.5 * FREQUENCE)
PREFIXE = 2 * FREQUENCE  # 2 s pour les quasi-doublons

_args = argparse.ArgumentParser()
_args.add_argument("--ecrire", action="store_true")
ECRIRE = _args.parse_args().ecrire
pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 200)


def nb_fenetres(n):
    dernier = n - TAILLE_FENETRE
    debuts = list(range(0, dernier + 1, PAS))
    if debuts[-1] != dernier:
        debuts.append(dernier)
    return len(debuts)


# 0. Manifeste
lignes = []
for dossier in sorted(racine.iterdir()):
    ref = dossier / "REFERENCE.csv"
    if not ref.is_file():
        continue
    with ref.open(newline="") as f:
        for l in csv.reader(f):
            if not l:
                continue
            rid = Path(l[0].strip()).stem
            label = l[-1].strip()
            chemin = dossier / f"{rid}.wav"
            brut = chemin.read_bytes()
            fs, sig = wavfile.read(chemin)
            with wave.open(str(chemin), "rb") as w:
                frames_wave = w.getnframes()
            lignes.append({
                "partition": dossier.name, "record_id": rid, "label": int(label),
                "chemin": chemin.relative_to(racine).as_posix(),
                "sha_fichier": hashlib.sha256(brut).hexdigest(),
                "md5_fichier": hashlib.md5(brut).hexdigest(),
                "sha_audio": hashlib.sha256(np.ascontiguousarray(sig).tobytes()
                                            + str(sig.dtype).encode()).hexdigest(),
                "sha_prefixe": hashlib.sha256(np.ascontiguousarray(sig[:PREFIXE]).tobytes()).hexdigest(),
                "fs": fs, "n": len(sig), "dtype": str(sig.dtype), "ndim": sig.ndim,
                "frames_wave": frames_wave,
            })
m = pd.DataFrame(lignes)
print("== 0. Manifeste mesuré ==")
print(m.groupby("partition").agg(n=("record_id", "size"),
                                 fs=("fs", lambda s: dict(Counter(s))),
                                 dtype=("dtype", lambda s: dict(Counter(s))),
                                 ndim=("ndim", lambda s: dict(Counter(s)))))
print("frames wave == n scipy :", (m.frames_wave == m.n).all())

val = m[m.partition == "validation"]
trn = m[m.partition != "validation"]

if VALIDATION_PRESENTE:
    # 1. Par nom
    print("\n== 1. Correspondance par nom (validation -> training) ==")
    par_nom = trn.set_index("record_id")
    assert par_nom.index.is_unique, "record_id non unique dans training-a..f"
    v1 = val.join(par_nom[["partition", "label", "sha_audio"]], on="record_id", rsuffix="_trn")
    trouves = v1.partition_trn.notna()
    print(f"trouvés par nom : {trouves.sum()} / {len(val)}")
    print("partition d'origine :", dict(Counter(v1.loc[trouves, "partition_trn"])))
    desacc = v1[trouves & (v1.label != v1.label_trn)]
    print(f"désaccords de label : {len(desacc)}")
    if len(desacc):
        print(desacc[["record_id", "label", "partition_trn", "label_trn"]].to_string())
    meme_contenu_nom = (v1.loc[trouves, "sha_audio"] == v1.loc[trouves, "sha_audio_trn"])
    print(f"même nom ET mêmes échantillons : {meme_contenu_nom.sum()} / {trouves.sum()}")

    # 2. Par contenu
    print("\n== 2. Correspondance par contenu (validation x training) ==")
    idx_trn = trn.groupby("sha_audio")["chemin"].apply(list)
    v2 = val.assign(match=val.sha_audio.map(idx_trn))
    exact = v2.match.notna()
    print(f"validation avec échantillons identiques dans training : {exact.sum()} / {len(val)}")
    print(f"... dont fichier complet identique (SHA-256) : "
          f"{val.sha_fichier.isin(set(trn.sha_fichier)).sum()}")
    nb_cibles = v2.loc[exact, "match"].map(len)
    print("nombre de correspondances par copie :", dict(Counter(nb_cibles)))
    coherent = v2.loc[exact].apply(
        lambda r: any(Path(c).stem == r.record_id for c in r.match), axis=1)
    print(f"correspondance contenu == correspondance nom : {coherent.sum()} / {exact.sum()}")
    lbl_trn = trn.set_index("chemin")["label"]
    desacc_c = v2.loc[exact].apply(lambda r: any(lbl_trn[c] != r.label for c in r.match), axis=1)
    print(f"désaccords de label (contenu) : {desacc_c.sum()}")
else:
    print("\n== 1. Correspondance par nom (validation -> training) ==")
    print(MESSAGE_SANS_VALIDATION)
    print("\n== 2. Correspondance par contenu (validation x training) ==")
    print(MESSAGE_SANS_VALIDATION)

# 3. Doublons internes
print("\n== 3. Doublons internes à training-a..f ==")
for cle in ["sha_audio", "sha_fichier", "md5_fichier"]:
    g = trn.groupby(cle).filter(lambda x: len(x) > 1)
    print(f"{cle}: {g[cle].nunique()} groupes, {len(g)} fichiers")
g = trn.groupby("sha_audio").filter(lambda x: len(x) > 1).sort_values(["sha_audio", "chemin"])
for h, x in g.groupby("sha_audio"):
    print(f"  {h[:12]}  {list(x.chemin)}  labels={list(x.label)}  n={list(x.n)}")

# 4. Quasi-doublons
print("\n== 4. Quasi-doublons ==")
if VALIDATION_PRESENTE:
    sans_exact = val[~exact]
    print(f"validation sans correspondance exacte : {len(sans_exact)}")
else:
    sans_exact = val   # vide
    print(f"validation sans correspondance exacte : {MESSAGE_SANS_VALIDATION}")


def charger(chemin):
    return wavfile.read(racine / chemin)[1].astype(np.float64)


def meilleure_corr(a, b):
    """Corrélation normalisée max de a[:PREFIXE] glissé dans b (sous-segment)."""
    t = a[:PREFIXE]
    if len(b) < len(t):
        return np.nan, -1
    t = (t - t.mean()) / (t.std() + 1e-12)
    from scipy.signal import correlate
    num = correlate(b, t, mode="valid")
    c1 = np.cumsum(np.r_[0, b]); c2 = np.cumsum(np.r_[0, b ** 2])
    L = len(t)
    mu = (c1[L:] - c1[:-L]) / L
    sd = np.sqrt(np.maximum((c2[L:] - c2[:-L]) / L - mu ** 2, 1e-12))
    r = num / (L * sd)
    k = int(np.argmax(r))
    return float(r[k]), k


for r in sans_exact.itertuples():
    a = charger(r.chemin)
    best = max(((meilleure_corr(a, charger(c)), c) for c in trn.chemin), key=lambda z: z[0][0])
    print(f"  {r.chemin}: corr max={best[0][0]:.4f} décalage={best[0][1]} avec {best[1]}")

# Préfixe identique mais contenu différent (troncature / extension), toutes partitions
pf = m.groupby("sha_prefixe").filter(lambda x: x.sha_audio.nunique() > 1)
print(f"préfixe 2 s identique mais échantillons différents : {pf.sha_prefixe.nunique()} groupes")
for h, x in pf.groupby("sha_prefixe"):
    print(f"  {list(x.chemin)}  n={list(x.n)}")

# Sous-segment exact à position quelconque (hash glissant), toutes partitions.
# Sondes de W échantillons prises à 10/30/50/70/90 % de chaque fichier ;
# on cherche chaque sonde à toutes les positions de tous les autres fichiers.
W, BASE = 400, np.uint64(1_000_003)
puiss = np.r_[np.uint64(1),
               np.cumprod(np.full(int(m.n.max()), BASE, dtype=np.uint64))]  # B^j mod 2^64
inv = pow(int(BASE), -1, 2 ** 64)
puiss_inv = np.ones_like(puiss)
for j in range(1, len(puiss_inv)):  # B^-j
    puiss_inv[j] = (int(puiss_inv[j - 1]) * inv) % 2 ** 64


def hash_glissant(x):
    x = x.astype(np.int64).astype(np.uint64) + np.uint64(40000)
    p = np.r_[np.uint64(0), np.cumsum(x * puiss[:len(x)], dtype=np.uint64)]
    return (p[W:] - p[:-W]) * puiss_inv[:len(x) - W + 1]


signaux = {c: wavfile.read(racine / c)[1] for c in m.chemin}
sondes = {}
for c, s in signaux.items():
    for q in (0.1, 0.3, 0.5, 0.7, 0.9):
        i = int(q * (len(s) - W))
        seg = s[i:i + W]
        if np.unique(seg).size > 20:  # éviter silences / saturation
            sondes.setdefault(int(hash_glissant(seg)[0]), []).append((c, i))
cles = np.fromiter(sondes, dtype=np.uint64)
liens = defaultdict(set)
for c, s in signaux.items():
    h = hash_glissant(s)
    for pos in np.flatnonzero(np.isin(h, cles)):
        for (c2, i2) in sondes[int(h[pos])]:
            if c2 != c and np.array_equal(s[pos:pos + W], signaux[c2][i2:i2 + W]):
                liens[tuple(sorted((c, c2)))].add(
                    (pos, i2) if c < c2 else (i2, pos))  # (pos dans a, pos dans b)


def longueur_recouvrement(a, b, pa, pb):
    """Étend la correspondance exacte autour de (pa, pb) : (début a, début b, longueur)."""
    x, y = signaux[a], signaux[b]
    g = 0
    while pa - g - 1 >= 0 and pb - g - 1 >= 0 and x[pa - g - 1] == y[pb - g - 1]:
        g += 1
    L = min(len(x) - pa, len(y) - pb)
    d = np.flatnonzero(x[pa:pa + L] != y[pb:pb + L])
    fin = d[0] if len(d) else L
    return pa - g, pb - g, g + fin


sha = m.set_index("chemin").sha_audio
lbl = m.set_index("chemin").label
recouv = []
for (a, b), positions in sorted(liens.items()):
    if sha[a] == sha[b]:
        continue
    segs = {longueur_recouvrement(a, b, pa, pb) for pa, pb in positions}
    total = sum(s[2] for s in segs)
    recouv.append({"a": a, "b": b, "n_a": len(signaux[a]), "n_b": len(signaux[b]),
                   "segments": len(segs), "recouv_s": total / FREQUENCE,
                   "%court": round(100 * total / min(len(signaux[a]), len(signaux[b])), 1),
                   "decalage_s": sorted((sb - sa) / FREQUENCE for sa, sb, _ in segs),
                   "labels": f"{lbl[a]}/{lbl[b]}"})
recouv = pd.DataFrame(recouv)
print(f"paires à recouvrement exact (≥{W} éch.) hors doublons exacts : {len(recouv)}")
print(recouv.to_string(index=False))

# 5. Fuite
annot = pd.read_csv(racine / "annotations" / "Online_Appendix_training_set.csv",
                    dtype=str, keep_default_na=False)
annot.columns = annot.columns.str.strip()
meta = annot[["Challenge record name", "Database", "Subject ID"]].apply(lambda s: s.str.strip())
meta.columns = ["record_id", "partition", "subject_id"]


def construire_plis(partitions):
    d = m[m.partition.isin(partitions)].merge(meta, on=["partition", "record_id"],
                                              how="left", validate="one_to_one")
    d = d.reset_index(drop=True)
    d["subject_id"] = d["subject_id"].fillna("")
    d["groupe"] = "record:" + d.partition + ":" + d.record_id
    b = d.partition.eq("training-b")
    assert d.loc[b, "subject_id"].ne("").all()
    d.loc[b, "groupe"] = "patient:training-b:" + d.loc[b, "subject_id"]
    d["pli"] = -1
    kf = StratifiedGroupKFold(n_splits=N_PLIS, shuffle=True, random_state=GRAINE)
    for p, (_, iv) in enumerate(kf.split(d, d.label, d.groupe)):
        d.loc[iv, "pli"] = p
    d["fenetres"] = d.n.map(nb_fenetres)
    return d


def fenetres_touchees(n, debut, fin):
    dernier = n - TAILLE_FENETRE
    debuts = list(range(0, dernier + 1, PAS))
    if debuts[-1] != dernier:
        debuts.append(dernier)
    return {k for k, s in enumerate(debuts) if s < fin and s + TAILLE_FENETRE > debut}


def recouvrements_coupes(d, p):
    """Paires à recouvrement partiel séparées app/test au pli p, et fenêtres de test touchées."""
    pli = d.set_index("chemin").pli
    paires, fen = 0, set()
    for (a, b), positions in liens.items():
        if a not in pli.index or b not in pli.index or sha[a] == sha[b]:
            continue
        if (pli[a] == p) == (pli[b] == p):
            continue
        paires += 1
        t = a if pli[a] == p else b
        for pa, pb in positions:
            sa, sb, L = longueur_recouvrement(a, b, pa, pb)
            s = sa if t == a else sb
            fen |= {(t, k) for k in fenetres_touchees(len(signaux[t]), s, s + L)}
    return {"recouv_coupés": paires, "fen_test_recouv": len(fen)}


def mesurer_fuite(d, titre):
    print(f"\n== 5. Fuite : {titre} ==")
    print(f"enregistrements={len(d)}  labels={d.label.value_counts().to_dict()}  "
          f"fenêtres={d.fenetres.sum()}")
    lignes = []
    for p in range(N_PLIS):
        test, app = d[d.pli == p], d[d.pli != p]
        h_app = set(app.sha_audio)
        fuite = test[test.sha_audio.isin(h_app)]
        app_f = app[app.sha_audio.isin(set(test.sha_audio))]
        lignes.append({
            "pli": p, "test_enr": len(test), "test_fen": test.fenetres.sum(),
            "app_fen": app.fenetres.sum(),
            "paires_coupées": fuite.sha_audio.nunique(),
            "enr_test_fuyants": len(fuite), "fen_test_fuyantes": fuite.fenetres.sum(),
            "enr_app_fuyants": len(app_f), "fen_app_fuyantes": app_f.fenetres.sum(),
            "%fen_test": round(100 * fuite.fenetres.sum() / test.fenetres.sum(), 2),
            "groupes_partagés": len(set(test.groupe) & set(app.groupe)),
            **recouvrements_coupes(d, p),
        })
    t = pd.DataFrame(lignes)
    print(t.to_string(index=False))
    tot = d.groupby("sha_audio").pli.nunique()
    print(f"hash présents dans >1 pli : {(tot > 1).sum()} ; "
          f"paires dans le même pli : {(d.groupby('sha_audio').size().gt(1) & tot.eq(1)).sum()}")
    return d


if VALIDATION_PRESENTE:
    validation_incluse = mesurer_fuite(construire_plis([f"training-{x}" for x in "abcdef"] + ["validation"]),
                                       "variante : validation incluse (a..f + validation, 3541)")
    pli0 = validation_incluse[validation_incluse.pli == 0]
    print(f"contrôle variante validation incluse, pli 0 : test_fen={pli0.fenetres.sum()}, "
          f"app_fen={validation_incluse[validation_incluse.pli != 0].fenetres.sum()}")
else:
    print("\n== 5. Fuite : variante : validation incluse (a..f + validation, 3541) ==")
    print(MESSAGE_SANS_VALIDATION)
sans_regroupement = mesurer_fuite(construire_plis([f"training-{x}" for x in "abcdef"]),
                       "variante : sans regroupement (a..f, 3240)")
print("\nCopies de validation par partition d'origine et label :")
if VALIDATION_PRESENTE:
    print(pd.crosstab(v1.loc[trouves, "partition_trn"], v1.loc[trouves, "label"], margins=True))
else:
    print(MESSAGE_SANS_VALIDATION)


# 6. Traçabilité
# Composantes connexes des recouvrements partiels, restreintes à training-a..f
paires_trn = []
for (a, b), positions in sorted(liens.items()):
    if a.startswith("validation/") or b.startswith("validation/") or sha[a] == sha[b]:
        continue
    for sa, sb, L in sorted({longueur_recouvrement(a, b, pa, pb) for pa, pb in positions}):
        paires_trn.append({"chemin_a": a, "chemin_b": b, "debut_a": sa, "debut_b": sb,
                           "longueur": L})
paires_trn = pd.DataFrame(paires_trn)

parent = {}


def racine_uf(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for r in paires_trn.itertuples():
    parent[racine_uf(r.chemin_a)] = racine_uf(r.chemin_b)
membres = defaultdict(list)
for x in list(parent):
    membres[racine_uf(x)].append(x)
composantes = pd.DataFrame(
    [{"chemin_relatif": c,
      "composante": f"overlap:{Path(min(v)).parent.name}:{Path(min(v)).stem}",
      "taille_composante": len(v),
      "hash_audio": sha[c]}
     for v in membres.values() for c in sorted(v)]
).sort_values(["composante", "chemin_relatif"]).reset_index(drop=True)
assert set(paires_trn.chemin_a.str.split("/").str[0]) | set(
    paires_trn.chemin_b.str.split("/").str[0]) == {"training-e"}
print(f"\n== 6. Traçabilité : {len(paires_trn)} paires, {len(composantes)} fichiers, "
      f"{composantes.composante.nunique()} composantes ==")
print(composantes.groupby("composante").size().to_string())
if ECRIRE:
    sortie = Path("metadonnees")
    sortie.mkdir(exist_ok=True)
    composantes.to_csv(sortie / "recouvrements_composantes.csv", index=False)
    paires_trn.to_csv(sortie / "recouvrements_paires.csv", index=False)
    print(f"écrit : {sortie}/recouvrements_composantes.csv, {sortie}/recouvrements_paires.csv")
