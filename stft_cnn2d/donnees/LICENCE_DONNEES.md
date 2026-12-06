# Licence des données

Le dossier `challenge-2016/` contient un sous-ensemble, non modifié, du jeu de données
**PhysioNet/Computing in Cardiology Challenge 2016 : Classification of Heart Sound Recordings**, version 1.0.0,
diffusé par PhysioNet : https://physionet.org/content/challenge-2016/1.0.0/

## Licence

Ces données sont distribuées sous la licence **Open Data Commons Attribution License v1.0 (ODC-By 1.0)** :

- texte de la licence sur PhysioNet : https://physionet.org/content/challenge-2016/view-license/1.0.0/
- texte officiel : https://opendatacommons.org/licenses/by/1-0/

La licence ODC-By autorise la copie, la redistribution et l'adaptation des données, à condition d'en attribuer
la source comme indiqué ci-dessous. Elle ne couvre que les données : le code du dépôt n'est pas concerné.

## Contenu versionné

- `training-a/` à `training-f/` : fichiers `*.wav` et `REFERENCE.csv` (3 240 enregistrements) ;
- `annotations/Online_Appendix_training_set.csv` (identifiants des patients, utilisés pour former les groupes).

Ne sont pas versionnés : le dossier `validation/` (copies exactes d'enregistrements de training), les fichiers
`.hea`, `.dat`, `REFERENCE-SQI.csv`, `RECORDS*`, les sommes de contrôle et les archives. Les fichiers
versionnés sont identiques à ceux de PhysioNet (contrôle MD5 lors de la copie).

## Citations

Publication d'origine, à citer selon la page PhysioNet du jeu de données :

> Liu C, Springer D, Li Q, Moody B, Juan RA, et al. An open access database for the evaluation of heart sound
> algorithms. *Physiological Measurement*. 2016;37(12):2181-2213. https://doi.org/10.1088/0967-3334/37/12/2181

Article du Challenge, à citer lorsqu'on fait référence au Challenge :

> Clifford GD, Liu C, Moody B, Springer D, Silva I, Li Q, Mark RG. Classification of Normal/Abnormal Heart Sound
> Recordings: the PhysioNet/Computing in Cardiology Challenge 2016. *Computing in Cardiology*, 2016.

Citation standard de PhysioNet, telle qu'indiquée sur la page du jeu de données :

> Pollard T, Moody BE, Lehman L, Gow B, Fernandes C, Xie C, Johnson A, Mark RG, Heldt T. PhysioNet as a global
> platform for biomedical research. *Nature Health*. 2026. https://doi.org/10.1038/s44360-026-00096-z
