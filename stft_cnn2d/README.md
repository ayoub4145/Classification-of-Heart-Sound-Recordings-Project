# STFT + CNN 2D (MobileNetV2) — PhysioNet/CinC Challenge 2016

Classification normal/anormal par enregistrement, à partir de fenêtres de 5 s (pas de 2,5 s), d'une STFT (Hann, 256 points, saut de 64) et d'un MobileNetV2 à une entrée. Le notebook principal est `opti_cardial.ipynb`.

## Données : variable `RACINE_DONNEES`

Les données ne sont pas versionnées. Le notebook et `scripts/diagnostic_doublons.py` lisent leur emplacement dans la variable d'environnement **`RACINE_DONNEES`**. Elle doit pointer vers le dossier `challenge-2016/1.0.0` de PhysioNet, qui contient `training-a` à `training-f`, `validation` et `annotations`.

```bash
# Téléchargement (≈ 1,2 Go) puis lancement de Jupyter avec la variable
wget -r -N -c -np https://physionet.org/files/challenge-2016/1.0.0/
export RACINE_DONNEES="$PWD/physionet.org/files/challenge-2016/1.0.0"
cd stft_cnn2d && jupyter lab
```

Sans la variable, le code utilise une valeur par défaut, le chemin local de l'auteur : `/home/haitam/master_up8/opti_tech/physionet.org/files/challenge-2016/1.0.0`. Si ce dossier est introuvable, une assertion le signale.

Les autres chemins sont relatifs à `stft_cnn2d/`, qui doit donc être le répertoire de travail : `metadonnees/` et `resultats/`.

## Protocole d'évaluation sans fuite

- **Partitions :** `training-a` à `training-f`, soit 3 240 enregistrements (2 575 normaux, 665 anormaux). Le dossier `validation` est exclu : ses 301 fichiers sont des copies exactes d'enregistrements de training (même nom, mêmes échantillons, mêmes labels).
- **Plis :** 5 plis avec `StratifiedGroupKFold` et la graine 42.
- **Groupes :**
  - un groupe par patient pour `training-b`, et un par enregistrement ailleurs ;
  - les 45 fichiers de `training-e` qui partagent des segments audio exacts (37 paires, 8 composantes) forment un groupe par composante, `overlap:training-e:<id>`, tracé dans `metadonnees/recouvrements_*.csv` ;
  - les fichiers de même `hash_audio` (SHA-256 des échantillons) sont fusionnés dans un même groupe.
- **Contrôle par pli :** aucun groupe, aucun `hash_audio` et aucune paire à recouvrement partiel ne sont partagés entre apprentissage et test.
- **Régénérer les tables de recouvrement :** `python scripts/diagnostic_doublons.py --ecrire`. Sans `--ecrire`, le script ne fait que lire.

## Baseline (N7) et empreinte (N8)

- **Entraînement :** MobileNetV2 entraîné de zéro, graine 42 sur chaque pli, **10 époques fixes**, taux d'apprentissage en décroissance cosinus de 1e-3 à 0 (par lot), Adam, lots de 16. On garde les poids de la dernière époque : il n'y a ni sélection ni arrêt anticipé, et le pli de test n'est lu qu'à l'évaluation finale.
- **Préparation par pli :** normalisation et poids de classes (méthode C : un enregistrement, une contribution) calculés sur l'apprentissage du pli uniquement.
- **Réserve sur E :** le choix de E = 10 s'appuie sur les courbes de validation interne des anciens plis (`resultats/B2_mobilenetv2_obsolete`), qui contiennent des enregistrements aujourd'hui en test.

| Métrique (par enregistrement, seuil 0,5) | Moyenne ± écart-type (5 plis) |
|---|---|
| MAcc | 0,892 ± 0,030 |
| Sensibilité | 0,850 ± 0,052 |
| Spécificité | 0,934 ± 0,019 |
| F1 | 0,807 ± 0,046 |
| ROC AUC | 0,967 ± 0,011 |

**Empreinte** (`resultats/B2_mobilenetv2/empreinte.json`) :
- 2 225 858 paramètres ;
- 8,7 Mio en FP32 ;
- 133,2 M MACs pour le CNN (`torch.utils.flop_counter` ; thop donne 144,5 M parce qu'il compte en plus les BatchNorm) ;
- STFT ≈ 0,9 MFLOPs ;
- latence CPU en batch 1 sur la chaîne STFT + modèle : 15,9 ms par fenêtre avec 1 thread (i7-10850H).

## Arborescence

| Chemin | Contenu |
|---|---|
| `opti_cardial.ipynb` | Audit, plis, fenêtres, STFT, entraînement (N1 à N8) |
| `scripts/diagnostic_doublons.py` | Diagnostic des doublons et des recouvrements ; `--ecrire` génère `metadonnees/` |
| `scripts/executer_notebook.py` | Exécute les cellules du notebook hors Jupyter : `test <dossier>` (mini-pli) ou `reel` |
| `metadonnees/` | Tables de recouvrements partiels (traçabilité des groupes) |
| `resultats/B2_mobilenetv2/` | Baseline par pli (`metriques.json`, `predictions.csv`, `historique.csv`, `courbes.png`), `resume.csv`, `empreinte.json` |
| `resultats/B2_mobilenetv2_obsolete/` | Anciens résultats B2, obtenus sur des plis avec recouvrements : **à ne pas citer** |

Les poids `modele.pt` (≈ 8,8 Mo par pli) ne sont pas versionnés. Il faut relancer la cellule « # Lancement baseline » pour les régénérer : environ 2 h sur une Quadro T1000. Un pli déjà terminé avec le même découpage n'est pas relancé.

## Limites

- L'indépendance par patient n'est garantie que pour `training-b`, la seule partition où l'identifiant du sujet est disponible.
- La détection des recouvrements partiels est une borne inférieure (5 sondes de 0,2 s par fichier).
- Il n'y a pas de jeu de test externe indépendant : `validation` n'est qu'une copie de training.
