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

Sans la variable, le code utilise le chemin relatif `../../physionet.org/files/challenge-2016/1.0.0`, compté depuis `stft_cnn2d/`. Les données sont alors attendues dans le dossier parent du dépôt. Si ce dossier est introuvable, une assertion le signale.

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

## Historique du protocole

| Étape | Constat | Décision |
|---|---|---|
| Exclusion de `validation` | Les 301 enregistrements de `validation` sont des copies exactes d'enregistrements de `training-a` à `training-e` (même nom, mêmes échantillons, mêmes labels). Avec un groupe distinct par copie, 250 paires original/copie étaient séparées entre apprentissage et test, soit 12 à 17 % des fenêtres de test selon le pli. | Le dossier est exclu, ce qui ramène le jeu à 3 240 enregistrements. |
| Regroupement des recouvrements | 37 paires de `training-e` partagent des segments audio exacts (troncatures, sous-segments, chevauchements ; 45 fichiers, tous normaux). Le MD5 du fichier entier ne les détecte pas. Avec un groupe par enregistrement, 29 de ces paires étaient séparées entre apprentissage et test. | Un groupe par composante connexe. Le MD5 du fichier est remplacé par `hash_audio`, le SHA-256 des échantillons, indépendant de l'en-tête WAV. Les plis sont recalculés avec la même graine. |
| Baseline à époques fixes | Le protocole B2 initial choisissait E* par validation interne dans chaque pli, et ses résultats provenaient de l'ancien découpage. | Remplacement par la baseline N7, à 10 époques fixes. Les anciens résultats B2 ne sont pas versionnés et ne doivent pas être cités. |

## Baseline (N7) et empreinte (N8)

- **Entraînement :** MobileNetV2 entraîné de zéro, graine 42 sur chaque pli, **10 époques fixes**, taux d'apprentissage en décroissance cosinus de 1e-3 à 0 (par lot), Adam, lots de 16. On garde les poids de la dernière époque : il n'y a ni sélection ni arrêt anticipé, et le pli de test n'est lu qu'à l'évaluation finale.
- **Préparation par pli :** normalisation et poids de classes (méthode C : un enregistrement, une contribution) calculés sur l'apprentissage du pli uniquement.
- **Réserve sur E :** le choix de E = 10 s'appuie sur les courbes de validation interne des anciens plis B2, non versionnées, qui contiennent des enregistrements aujourd'hui en test.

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
- latence CPU avec un lot de 1, sur la chaîne STFT + modèle : 15,9 ms par fenêtre avec 1 fil d'exécution (i7-10850H).

## Quantification INT8 post-entraînement (N9, C1)

La quantification part des modèles FP32 de la baseline, sans réentraînement, sur CPU avec le moteur fbgemm :
- **INT8 dynamique :** seules les couches `Linear` sont quantifiées, c'est-à-dire le classifieur ;
- **INT8 statique :** `QuantizableMobileNetV2` est instanciée directement, ReLU6 conservés, avec fusion Conv+BN et calibration sur 200 fenêtres de l'apprentissage du pli (graine 42).

L'évaluation reprend la normalisation et le seuil de la baseline. Comme contrôle, le FP32 rechargé sur CPU redonne les probabilités de la baseline : écart maximal inférieur à 1,2e-6, métriques identiques. La latence est mesurée sur CPU avec un lot de 1 et 1 fil d'exécution (médiane sur 100 passes).

| Moyenne ± écart-type (5 plis) | FP32 | INT8 dynamique | INT8 statique |
|---|---|---|---|
| MAcc | 0,892 ± 0,030 | 0,891 ± 0,030 | 0,890 ± 0,028 |
| ROC AUC | 0,967 ± 0,011 | 0,967 ± 0,011 | 0,967 ± 0,011 |
| Taille | 9,13 Mo | 9,14 Mo (×1,00) | 2,65 Mo (×3,45) |
| Latence du modèle | 13,5 ms | 13,6 ms (×0,99) | 9,7 ms (×1,39) |
| Perte de MAcc | — | 0,02 ± 0,04 pt | 0,12 ± 0,46 pt |

Les résultats détaillés sont dans `resultats/C1_ptq_int8/` (`resume.csv`, `comparaison.csv`, `pli_k/metriques.json`). Les avertissements de `torch.ao.quantization` y sont consignés avec leur explication.

**Note sur `metriques.json` :** le champ `reserve_choix_e` de chaque `resultats/B2_mobilenetv2/pli_*/metriques.json` mentionne le dossier `resultats/B2_mobilenetv2_obsolete`. C'est l'emplacement local des anciens résultats B2 au moment du calcul. Ce dossier n'est pas versionné, et ces fichiers de résultats sont laissés tels quels.

## Arborescence

| Chemin | Contenu |
|---|---|
| `opti_cardial.ipynb` | Audit des données, plis sans fuite, fenêtres, STFT, briques d'entraînement, baseline (N7), empreinte (N8) et quantification INT8 (N9) |
| `scripts/diagnostic_doublons.py` | Diagnostic des doublons et des recouvrements ; `--ecrire` génère `metadonnees/` |
| `tests/test_pipeline.py` | Tests `pytest` : intégrité des plis et des recouvrements, fenêtres, configurations, briques d'entraînement (`DatasetPCG`, statistiques, loaders, modèle, poids C). Depuis `stft_cnn2d/` : `python -m pytest tests/ -q` |
| `scripts/executer_notebook.py` | Exécute les cellules du notebook hors Jupyter : `test <dossier>` (mini-pli) ou `reel` |
| `metadonnees/` | Tables de recouvrements partiels (traçabilité des groupes) |
| `resultats/B2_mobilenetv2/` | Baseline par pli (`metriques.json`, `predictions.csv`, `historique.csv`, `courbes.png`), `resume.csv`, `predictions_hors_echantillon.csv`, `decoupages.csv`, `empreinte.json` |
| `resultats/C1_ptq_int8/` | Quantification INT8 par pli (`metriques.json`, `predictions_dynamique.csv`, `predictions_statique.csv`), `resume.csv`, `comparaison.csv` |

Les poids (`modele.pt`, `modele_dynamique.pt`, `modele_statique.pt`) et les journaux d'exécution ne sont pas versionnés. Il faut relancer la cellule « # Lancement baseline » pour régénérer les poids : environ 2 h sur une Quadro T1000. Un pli déjà terminé avec le même découpage n'est pas relancé.

## Limites

- L'indépendance par patient n'est garantie que pour `training-b`, la seule partition où l'identifiant du sujet est disponible.
- La détection des recouvrements partiels est une borne inférieure (5 sondes de 0,2 s par fichier).
- Il n'y a pas de jeu de test externe indépendant : `validation` n'est qu'une copie de training.
