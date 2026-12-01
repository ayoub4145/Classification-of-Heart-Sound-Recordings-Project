"""Exécute les cellules de code d'opti_cardial.ipynb hors Jupyter, dans l'ordre, dans un seul espace
de noms. Les cellules dont la première ligne commence par « # Lancement » sont sautées, sauf en mode
« reel » où seule la cellule « # Lancement baseline » est exécutée à la fin.
Le notebook n'est pas modifié (aucune sortie n'y est écrite).

Usage (depuis stft_cnn2d/ ; données : variable d'environnement RACINE_DONNEES) :
  python scripts/executer_notebook.py test <dossier_mini>   # mini-pli 2 époques, pli 0
  python scripts/executer_notebook.py reel                  # baseline réelle (N7 + N8)
"""
import json
import sys
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from IPython.display import display  # noqa: E402

plt.show = lambda *a, **k: plt.close("all")
mode = sys.argv[1]
assert mode in {"test", "reel"}

cellules = [c for c in json.load(open("opti_cardial.ipynb", encoding="utf-8"))["cells"]
            if c["cell_type"] == "code"]
ns = {"__name__": "__main__", "display": display}

for numero, cellule in enumerate(cellules):
    source = "".join(cellule["source"])
    titre = source.splitlines()[0][:90] if source.strip() else "(vide)"
    if titre.startswith("# Lancement baseline"):
        # Les cellules suivantes (ancien essai 3 époques du pli 0, hors protocole) ne sont pas exécutées
        print(f"\n[arrêt des cellules préparatoires] {titre}", flush=True)
        break
    if titre.startswith("# Lancement") or not source.strip():
        print(f"\n[saut] {titre}", flush=True)
        continue
    print(f"\n========== [{numero}] {titre}", flush=True)
    debut = perf_counter()
    exec(compile(source, f"<cellule {numero}: {titre[:40]}>", "exec"), ns)
    print(f"---------- [{numero}] {perf_counter() - debut:.1f} s", flush=True)

if mode == "reel":
    lancement = [c for c in cellules if "".join(c["source"]).startswith("# Lancement baseline")]
    assert len(lancement) == 1
    exec(compile("".join(lancement[0]["source"]), "<lancement baseline>", "exec"), ns)
else:
    ns["DOSSIER_MINI"] = Path(sys.argv[2])
    exec(compile(r'''
from types import MappingProxyType
assert not DOSSIER_MINI.exists(), DOSSIER_MINI
CONFIG_MINI = MappingProxyType({**CONFIG_BASELINE, "nom": "mini_test", "dossier": DOSSIER_MINI, "epoques": 2})
# Mini-pli : ~40 enregistrements par pli, stratifiés ; les plis du découpage réel sont conservés
mini_enr = (developpement.groupby(["pli", "label"], group_keys=False)
            .sample(frac=0.062, random_state=GRAINE).reset_index(drop=True))
mini_fen = fenetres[fenetres["chemin_relatif"].isin(mini_enr["chemin_relatif"])]
print("mini :", len(mini_enr), "enregistrements,", len(mini_fen), "fenêtres")

# 1) Premier passage : entraînement 2 époques + évaluation + sauvegarde
r1 = executer_baseline(mini_enr, mini_fen, CONFIG_MINI, plis=(0,))
display(r1)
fichiers = sorted(p.name for p in (DOSSIER_MINI / "pli_0").iterdir())
print("fichiers pli_0 :", fichiers)
assert fichiers == sorted([*FICHIERS_BASELINE, "metriques.json"])
meta = json.loads((DOSSIER_MINI / "pli_0" / "metriques.json").read_text())
assert meta["reserve_choix_e"] == RESERVE_CHOIX_E and len(pd.read_csv(DOSSIER_MINI / "pli_0" / "historique.csv")) == 2

# 2) Reprise : le pli terminé n'est pas relancé (fichiers inchangés)
md5_avant = {n: md5_fichier(DOSSIER_MINI / "pli_0" / n) for n in FICHIERS_BASELINE}
from time import perf_counter as _pc
t = _pc(); executer_baseline(mini_enr, mini_fen, CONFIG_MINI, plis=(0,)); t = _pc() - t
assert md5_avant == {n: md5_fichier(DOSSIER_MINI / "pli_0" / n) for n in FICHIERS_BASELINE}
print(f"Reprise OK ({t:.1f} s, aucun réentraînement)")

# 3) Configuration différente : refus sans écrasement
try:
    executer_baseline(mini_enr, mini_fen, MappingProxyType({**CONFIG_MINI, "epoques": 3}), plis=(0,))
    raise AssertionError("refus attendu")
except EtatPliInvalide as e:
    print("Refus attendu (configuration) :", str(e)[:120])

# 4) Découpage différent : refus
mini_autre = mini_enr.copy(); mini_autre.loc[mini_autre.index[0], "pli"] = (mini_autre["pli"].iloc[0] + 1) % N_PLIS
try:
    etat_pli_baseline(0, mini_autre, mini_fen.assign(pli=mini_fen["chemin_relatif"].map(mini_autre.set_index("chemin_relatif")["pli"])), CONFIG_MINI)
    raise AssertionError("refus attendu")
except EtatPliInvalide as e:
    print("Refus attendu (découpage) :", str(e)[:120])

# 5) Empreinte sur le modèle mini (vérifie N8 ; valeurs de latence indicatives)
emp = mesurer_empreinte(CONFIG_MINI, 0, fenetres, developpement)
print(json.dumps({k: emp[k] for k in ("parametres", "taille_fichier_fp32_octets", "cnn")}, indent=1))
print("TEST MINI-PLI : OK")
''', "<test mini>", "exec"), ns)
