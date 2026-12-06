# STFT + CNN 2D (MobileNetV2): PhysioNet/CinC Challenge 2016

Classification normal/anormal par enregistrement, à partir de fenêtres de 5 s (pas de 2,5 s), d'une STFT (Hann, 256 points, saut de 64) et d'un MobileNetV2 à une entrée. Le notebook principal est `opti_cardial.ipynb`.

## Données : (training-a à f)

Versionnées dans `donnees/challenge-2016/` : WAV et `REFERENCE.csv` de `training-a` à `training-f`, plus `annotations/Online_Appendix_training_set.csv`. Licence et citation : `donnees/LICENCE_DONNEES.md`.

## Protocole d'évaluation

- **Partitions :** `training-a` à `training-f`, soit 3 240 enregistrements (2 575 normaux, 665 anormaux). Le dossier `validation` est exclu : ses 301 fichiers sont des copies exactes d'enregistrements de training (même nom, mêmes échantillons, mêmes labels).
- **Plis :** 5 plis avec `StratifiedGroupKFold` et la graine 42.
- **Groupes :**
  - un groupe par patient pour `training-b`, et un par enregistrement ailleurs ;
  - les 45 fichiers de `training-e` qui partagent des segments audio exacts (37 paires, 8 composantes) forment un groupe par composante, `overlap:training-e:<id>`, tracé dans `metadonnees/recouvrements_*.csv` ;
  - les fichiers de même `hash_audio` (SHA-256 des échantillons) sont fusionnés dans un même groupe.
- **Contrôle par pli :** aucun groupe, aucun `hash_audio` et aucune paire à recouvrement partiel ne sont partagés entre apprentissage et test.
- **Régénérer les tables de recouvrement :** `python scripts/diagnostic_doublons.py --ecrire`.

## Résultats de compression

Validation croisée en 5 plis groupés (par patient pour `training-b`, par enregistrement ailleurs). Les 8 variantes ont leur latence mesurée dans une seule passe (`resultats/latences_communes_globale.json`), sur CPU avec un lot de 1 et 1 fil. Les gains sont calculés par rapport à la baseline FP32 de cette même passe.

| Variante | MAcc | Taille | MACs | Latence |
|---|---|---|---|---|
| Baseline MobileNetV2 FP32 | 0,892 ± 0,030 | 9,13 Mo (2,23 M param.) | 133 M | 14,40 ms |
| C1 INT8 statique (PTQ) | 0,890 ± 0,028 | 2,65 Mo (×3,45) | 133 M (int8) | 10,27 ms (×1,40) |
| C2 pruning 30 % | 0,887 ± 0,022 | 6,94 Mo (1,68 M param.) | 97,9 M | 12,46 ms (×1,16) |
| C2 pruning 50 % | 0,889 ± 0,023 | 5,47 Mo (1,32 M param.) | 74,4 M | 10,60 ms (×1,36) |
| C3 pruning 50 % + INT8 | 0,888 ± 0,023 | 1,61 Mo (×5,65) | 74,4 M (int8) | 8,29 ms (×1,74) |
| C4 témoin (CE seule) | 0,892 ± 0,027 | 2,94 Mo (0,69 M param.) | 41,8 M | 9,24 ms (×1,56) |
| C4 élève distillé | 0,895 ± 0,022 | 2,94 Mo (0,69 M param.) | 41,8 M | 9,30 ms (×1,55) |
| **C4 distillé + INT8** | 0,895 ± 0,024 | **0,97 Mo (×9,41)** | 41,8 M (int8) | **7,73 ms (×1,86)** |

- **C1, PTQ statique :** fusion Conv+BN avec les ReLU6 conservés, puis calibration sur 200 fenêtres d'apprentissage, sans réentraînement.
- **C2, pruning structuré :** retrait des canaux d'expansion de plus faible norme L1 dans les blocs inversés avec torch-pruning 1.6.1, puis 3 époques de fine-tuning.
- **C3, combinaison :** la PTQ statique de C1 est appliquée aux modèles élagués à 50 % de C2.
- **C4, distillation :** un élève MobileNetV2 de largeur 0,5 (`width_mult = 0.5`) apprend de l'enseignant, la baseline de chaque pli, avec T = 4 et α = 0,5 et la pondération de classe sur la CE et la KL. Un témoin, le même élève entraîné sans distillation, mesure l'apport réel de la distillation. L'INT8 statique de C1 est appliqué à l'élève distillé, un choix fixé à l'avance.

**C4 distillé + INT8 est le meilleur compromis :** 0,97 Mo, soit ×9,41 en taille, ×1,86 en latence, pour une MAcc de 0,895. La distillation n'apporte pas de gain significatif sur le témoin (+0,30 ± 1,11 point, moins bien sur 2 plis sur 5) : le gain vient surtout de l'architecture réduite. La latence baisse moins que les MACs : ×3,2 sur les MACs pour ×1,55 sur la latence en FP32.

## Baseline (N7) et empreinte (N8)

- **Entraînement :** MobileNetV2 entraîné de zéro, graine 42 sur chaque pli, **10 époques fixes**, taux d'apprentissage en décroissance cosinus de 1e-3 à 0 (par lot), Adam, lots de 16. On garde les poids de la dernière époque : il n'y a ni sélection ni arrêt anticipé, et le pli de test n'est lu qu'à l'évaluation finale.
- **Préparation par pli :** normalisation et poids de classes (méthode C : un enregistrement, une contribution) calculés sur l'apprentissage du pli uniquement.

| Métrique (par enregistrement, seuil 0,5) | Moyenne ± écart-type (5 plis) |
|---|---|
| MAcc | 0,892 ± 0,030 |
| Sensibilité | 0,850 ± 0,052 |
| Spécificité | 0,934 ± 0,019 |
| F1 | 0,807 ± 0,046 |
| ROC AUC | 0,967 ± 0,011 |

**Empreinte** (`resultats/B2_mobilenetv2/empreinte.json`) :
- 2 225 858 paramètres ;
- 9,13 Mo en FP32 ;
- 133,2 M MACs pour le CNN (`torch.utils.flop_counter` ; thop donne 144,5 M parce qu'il compte en plus les BatchNorm) ;
- STFT ≈ 0,9 MFLOPs par fenêtre (estimation analytique), soit 0,3 % des FLOPs totaux.

La latence est donnée dans le tableau final de la section « Pruning structuré », d'après la passe unique des 8 variantes.

## Quantification INT8 post-entraînement (N9, C1)

La quantification part des modèles FP32 de la baseline, sans réentraînement, sur CPU avec le moteur fbgemm :
- **INT8 dynamique :** seules les couches `Linear` sont quantifiées, c'est-à-dire le classifieur ;
- **INT8 statique :** `QuantizableMobileNetV2` est instanciée directement, ReLU6 conservés, avec fusion Conv+BN et calibration sur 200 fenêtres de l'apprentissage du pli (graine 42).

L'évaluation reprend la normalisation et le seuil de la baseline. Comme contrôle, le FP32 rechargé sur CPU redonne les probabilités de la baseline : écart maximal inférieur à 1,2e-6, métriques identiques.

| Moyenne ± écart-type (5 plis) | FP32 | INT8 dynamique | INT8 statique |
|---|---|---|---|
| MAcc | 0,892 ± 0,030 | 0,891 ± 0,030 | 0,890 ± 0,028 |
| ROC AUC | 0,967 ± 0,011 | 0,967 ± 0,011 | 0,967 ± 0,011 |
| Taille | 9,13 Mo | 9,14 Mo (×1,00) | 2,65 Mo (×3,45) |
| Perte de MAcc | — | 0,02 ± 0,04 pt | 0,12 ± 0,46 pt |

L'INT8 dynamique ne quantifie que le classifieur. Les convolutions restent en FP32 : il ne réduit pas la taille et sert de témoin. L'INT8 statique est repris dans le tableau final ci-dessous, avec sa latence.

Les résultats détaillés sont dans `resultats/C1_ptq_int8/` (`resume.csv`, `comparaison.csv`, `pli_k/metriques.json`).

## Pruning structuré (N10, C2) et pruning 50 % + INT8 (N11, C3)

**Pruning (C2).** Il part des modèles FP32 de la baseline (MD5 contrôlé, jamais modifiés) :
- **Cible :** seuls les canaux cachés d'expansion des 16 blocs inversés à facteur 6 sont élagués. Les sorties des blocs, donc les connexions résiduelles, sont intactes.
- **Critère :** dans chaque bloc, on retire 30 % ou 50 % des filtres d'expansion de plus faible norme L1. torch-pruning 1.6.1 (`DependencyGraph`) retire en même temps les canaux dépendants : BatchNorm, convolution depthwise et entrées de la projection.
- **Fine-tuning :** 3 époques fixées à l'avance, Adam, taux d'apprentissage en décroissance cosinus de 1e-4 à 0, lots de 16, graine 42, poids de la dernière époque. Les plis, la normalisation et les poids de classes sont ceux de la baseline, et le pli de test n'est lu qu'à l'évaluation finale. Cela prend environ 11 min par pli sur GPU pour les deux taux.

**Pruning 50 % + INT8 (C3).** Les modèles élagués à 50 % reçoivent la même PTQ statique que N9 : fusion Conv+BN, moteur fbgemm, calibration sur les 200 mêmes fenêtres d'apprentissage, sans réentraînement. Contrôle : le modèle élagué réévalué sur CPU redonne les probabilités de C2 (écart maximal 1,2e-6).

**Latence.** Ces 5 variantes et les 3 variantes de C4 sont mesurées dans une passe unique (`resultats/latences_communes_globale.json`) :
- **Conditions :** même processus, pli par pli, sur les modèles sauvegardés, après attente d'une charge sur 1 min inférieure à 1,5.
- **Mesure :** CPU, lot de 1, 1 fil, médiane sur 100 passes après 10 passes de chauffe.
- **Gains :** ils sont calculés par rapport au FP32 de la même passe.

| Moyenne ± écart-type (5 plis) | MAcc | Se | Sp | AUC | Paramètres | Taille | MACs | Latence du modèle (1 fil) | Gain de latence | Gain de taille | Perte de MAcc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FP32 | 0,892 ± 0,030 | 0,850 ± 0,052 | 0,934 ± 0,019 | 0,967 ± 0,011 | 2 225 858 | 9,13 Mo | 133,2 M | 14,40 ± 0,36 ms | — | — | — |
| INT8 statique | 0,890 ± 0,028 | 0,851 ± 0,049 | 0,930 ± 0,019 | 0,967 ± 0,011 | 2 225 858 | 2,65 Mo | 133,2 M (int8) | 10,27 ± 0,19 ms | ×1,40 | ×3,45 | 0,12 ± 0,46 pt |
| Pruning 30 % | 0,887 ± 0,022 | 0,850 ± 0,037 | 0,925 ± 0,023 | 0,964 ± 0,012 | 1 683 678 | 6,94 Mo | 97,9 M | 12,46 ± 0,15 ms | ×1,16 | ×1,32 | 0,43 ± 1,39 pt |
| Pruning 50 % | 0,889 ± 0,023 | 0,871 ± 0,046 | 0,907 ± 0,022 | 0,963 ± 0,012 | 1 322 402 | 5,47 Mo | 74,4 M | 10,60 ± 0,13 ms | ×1,36 | ×1,67 | 0,27 ± 1,08 pt |
| Pruning 50 % + INT8 | 0,888 ± 0,023 | 0,874 ± 0,043 | 0,902 ± 0,017 | 0,963 ± 0,013 | 1 322 402 | 1,61 Mo | 74,4 M (int8) | 8,29 ± 0,08 ms | ×1,74 | ×5,65 | 0,37 ± 0,93 pt |

Sources : `resultats/C2_pruning/comparaison.csv`, `resultats/C3_pruning_int8/comparaison.csv` et, pour la latence, `resultats/latences_communes_globale.json`. Sur la chaîne STFT + modèle, les gains de latence sont de ×1,35 (INT8 statique), ×1,14 (pruning 30 %), ×1,31 (pruning 50 %) et ×1,63 (pruning 50 % + INT8).

Toutes les pertes de MAcc restent inférieures à l'écart-type entre plis. Parmi ces 5 variantes, le pruning 50 % + INT8 donne la plus petite taille et la plus faible latence. Par rapport au pruning 50 % seul, la PTQ coûte 0,10 ± 0,20 point de MAcc et divise encore la taille par 3,39.

## Suite prévue

1. **Comparaison avec EfficientNet réentraîné dans mon pipeline (mêmes plis, mêmes mesures)**.
2. **Comparaison avec les architectures existantes** (challenge PhysioNet 2016).
3. **Déploiement embarqué** du modèle compressé.

## Arborescence

| Chemin | Contenu |
|---|---|
| `opti_cardial.ipynb` | Audit des données, plis sans fuite, fenêtres, STFT, briques d'entraînement, baseline (N7), empreinte (N8), quantification INT8 (N9), pruning (N10), pruning 50 % + INT8 (N11) et distillation (N12) |
| `scripts/diagnostic_doublons.py` | Diagnostic des doublons et des recouvrements ; `--ecrire` génère `metadonnees/` |
| `tests/test_pipeline.py` | Tests `pytest` : intégrité des plis et des recouvrements, fenêtres, configurations, briques d'entraînement (`DatasetPCG`, statistiques, loaders, modèle, poids C). Depuis `stft_cnn2d/` : `python -m pytest tests/ -q` |
| `scripts/executer_notebook.py` | Exécute les cellules du notebook hors Jupyter : `test <dossier>` (mini-pli, baseline puis pruning) ou `reel ["# Lancement …"]` |
| `metadonnees/` | Tables de recouvrements partiels (traçabilité des groupes) |
| `resultats/B2_mobilenetv2/` | Baseline par pli (`metriques.json`, `predictions.csv`, `historique.csv`, `courbes.png`), `resume.csv`, `predictions_hors_echantillon.csv`, `decoupages.csv`, `empreinte.json` |
| `resultats/C1_ptq_int8/` | Quantification INT8 par pli (`metriques.json`, `predictions_dynamique.csv`, `predictions_statique.csv`), `resume.csv`, `comparaison.csv` |
| `resultats/C2_pruning/` | Pruning par pli (`metriques.json` avec les indices des canaux retirés, `predictions_30.csv`, `predictions_50.csv`, `historique_30.csv`, `historique_50.csv`), `resume.csv`, `comparaison.csv`, `latences_communes.json` (passe unique, 4 variantes) |
| `resultats/C3_pruning_int8/` | Pruning 50 % + INT8 statique par pli (`metriques.json`, `predictions_statique.csv`), `resume.csv`, `comparaison.csv`, `latences_communes_c3.json` (passe unique, 5e variante) |
| `resultats/C4_distillation/` | Distillation par pli (`metriques.json`, `predictions_eleve_ce.csv`, `predictions_eleve_kd.csv`, `predictions_eleve_kd_int8.csv`, `historique_eleve_ce.csv`, `historique_eleve_kd.csv`), `resume.csv`, `comparaison.csv`, `latences_communes_c4.json` (passe des 5 variantes), `comparaison_globale.csv` (baseline, C1, C2, C3 et C4) |
| `resultats/latences_communes_globale.json` | Passe unique de latence des 8 variantes, source des latences du tableau « Résultats de compression » et de `comparaison_globale.csv` |

Les poids et les journaux d'exécution ne sont pas versionnés.

## Limites

- Le nombre d'époques (E = 10) a été fixé lors d'essais préliminaires, et non par une validation interne à chaque pli. Les scores peuvent donc être légèrement optimistes.
- L'indépendance par patient n'est garantie que pour `training-b`, la seule partition où l'identifiant du sujet est disponible.
- La détection des recouvrements partiels est une borne inférieure (5 sondes de 0,2 s par fichier).
- Il n'y a pas de jeu de test externe indépendant : `validation` n'est qu'une copie de training.
