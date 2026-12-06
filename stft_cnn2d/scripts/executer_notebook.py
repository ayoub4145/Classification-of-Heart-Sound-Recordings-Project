"""Exécute les cellules de code d'opti_cardial.ipynb hors Jupyter, dans l'ordre, dans un seul espace
de noms. Les cellules dont la première ligne commence par « # Lancement » sont sautées, sauf en mode
« reel » où la cellule de lancement demandée est exécutée à la fin.
Le notebook n'est pas modifié (aucune sortie n'y est écrite).

Usage (depuis stft_cnn2d/ ; données : variable d'environnement RACINE_DONNEES) :
  python scripts/executer_notebook.py test <dossier_mini>   # mini-pli 2 époques, pli 0
  python scripts/executer_notebook.py reel ["# Lancement C1"]   # baseline (défaut) ou autre lancement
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
    if titre.startswith("# Lancement") or not source.strip():
        print(f"\n[saut] {titre}", flush=True)
        continue
    print(f"\n========== [{numero}] {titre}", flush=True)
    debut = perf_counter()
    exec(compile(source, f"<cellule {numero}: {titre[:40]}>", "exec"), ns)
    print(f"---------- [{numero}] {perf_counter() - debut:.1f} s", flush=True)

if mode == "reel":
    # Cellule de lancement à exécuter : « # Lancement baseline » par défaut, ou préfixe donné
    prefixe = sys.argv[2] if len(sys.argv) > 2 else "# Lancement baseline"
    lancement = [c for c in cellules if "".join(c["source"]).startswith(prefixe)]
    assert len(lancement) == 1, prefixe
    exec(compile("".join(lancement[0]["source"]), f"<{prefixe}>", "exec"), ns)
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

# 6) C2 (N10) sur le modèle mini : pruning 30/50 %, 1 époque de fine-tuning, reprise, refus, durée
import hashlib as _h
def _md5_dossiers(*dossiers):
    return {str(p): _h.md5(p.read_bytes()).hexdigest() for d in dossiers for p in sorted(Path(d).rglob("*"))
            if p.is_file()}
md5_proteges = _md5_dossiers(CONFIG_BASELINE["dossier"], CONFIG_C1["dossier"])
md5_fp32_mini = md5_fichier(DOSSIER_MINI / "pli_0" / "modele.pt")
CONFIG_C2_MINI = MappingProxyType({**CONFIG_C2, "nom": "mini_test_c2", "dossier": DOSSIER_MINI / "C2",
                                   "source_fp32": str(DOSSIER_MINI), "source_int8": None, "epoques": 1})
t = _pc(); resume_c2, comparaison_c2 = executer_c2(mini_enr, mini_fen, CONFIG_C2_MINI, plis=(0,)); t_c2 = _pc() - t
assert md5_fichier(DOSSIER_MINI / "pli_0" / "modele.pt") == md5_fp32_mini, "modele.pt FP32 modifié"
fichiers = sorted(p.name for p in (DOSSIER_MINI / "C2" / "pli_0").iterdir())
print("fichiers C2 pli_0 :", fichiers)
assert fichiers == sorted([*fichiers_c2(CONFIG_C2_MINI), "metriques.json"])
meta_c2 = json.loads((DOSSIER_MINI / "C2" / "pli_0" / "metriques.json").read_text())
for cle in ("30", "50"):
    r = meta_c2["resultats"][cle]
    print(f"pruning {cle} % : canaux cachés {r['canaux_caches_conserves']}")
md5_c2 = {n: md5_fichier(DOSSIER_MINI / "C2" / "pli_0" / n) for n in fichiers_c2(CONFIG_C2_MINI)}
t = _pc(); executer_c2(mini_enr, mini_fen, CONFIG_C2_MINI, plis=(0,)); t = _pc() - t
assert md5_c2 == {n: md5_fichier(DOSSIER_MINI / "C2" / "pli_0" / n) for n in fichiers_c2(CONFIG_C2_MINI)}
print(f"Reprise C2 OK ({t:.1f} s, aucun réentraînement)")
try:
    executer_c2(mini_enr, mini_fen, MappingProxyType({**CONFIG_C2_MINI, "epoques": 2}), plis=(0,))
    raise AssertionError("refus attendu")
except EtatPliInvalide as e:
    print("Refus attendu (configuration C2) :", str(e)[:120])
assert _md5_dossiers(CONFIG_BASELINE["dossier"], CONFIG_C1["dossier"]) == md5_proteges, "B2 ou C1 modifié"
print(f"B2 et C1 inchangés ({len(md5_proteges)} fichiers, MD5 identiques)")

# Durée estimée d'un pli réel : temps par lot mesuré ici × lots réels × époques × taux, plus le reste
meta_b2 = json.loads((CONFIG_BASELINE["dossier"] / "pli_0" / "metriques.json").read_text())
lots_reels = meta_b2["preparation"]["lots_par_epoque"]
s_par_lot_mini = np.mean([meta_c2["resultats"][c]["duree_affinage_sec"] / meta_c2["resultats"][c]["lots_par_epoque"]
                          for c in ("30", "50")])
s_par_lot_b2 = meta_b2["duree_entrainement_sec"] / (CONFIG_BASELINE["epoques"] * lots_reels)
n_lots = lots_reels * CONFIG_C2["epoques"] * len(CONFIG_C2["taux"])
hors_affinage = t_c2 - sum(meta_c2["resultats"][c]["duree_affinage_sec"] for c in ("30", "50"))
eval_b2 = 2 * meta_b2["duree_evaluation_sec"]
print(f"Mini C2 : {t_c2:.0f} s au total, dont {hors_affinage:.0f} s hors fine-tuning (latences, chargements)")
print(f"Estimation par pli réel ({n_lots} lots) : fine-tuning {n_lots * s_par_lot_mini / 60:.1f} min "
      f"(temps par lot du mini : {s_par_lot_mini:.3f} s) ou {n_lots * s_par_lot_b2 / 60:.1f} min "
      f"(temps par lot de la baseline : {s_par_lot_b2:.3f} s), + évaluation ≈ {eval_b2:.0f} s, "
      f"+ mesures ≈ {hors_affinage:.0f} s")
print("TEST MINI-PLI : OK")
''', "<test mini>", "exec"), ns)
