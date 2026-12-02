"""Tests du pipeline STFT + CNN 2D (opti_cardial.ipynb).

Les cellules du notebook (sauf les cellules « # Lancement ») sont exécutées une fois par session
dans un espace de noms partagé ; chaque test reprend à l'identique un contrôle ou une
démonstration retiré du notebook. Les données sont lues via RACINE_DONNEES (voir README.md).

Usage, depuis stft_cnn2d/ :  python -m pytest tests/ -q
"""
import json
import os
from pathlib import Path
from types import MappingProxyType

import matplotlib
import pytest

matplotlib.use("Agg")

# thop (bibliothèque tierce, importée par N8) utilise distutils.LooseVersion, déprécié
pytestmark = pytest.mark.filterwarnings(
    "ignore:distutils Version classes are deprecated:DeprecationWarning:thop"
)

DOSSIER_PROJET = Path(__file__).resolve().parents[1]
RACINE_PAR_DEFAUT = "../../physionet.org/files/challenge-2016/1.0.0"


@pytest.fixture(scope="session", autouse=True)
def notebook():
    """Exécute les cellules de code du notebook et expose leurs variables aux tests."""
    import matplotlib.pyplot as plt

    os.chdir(DOSSIER_PROJET)
    if not Path(os.environ.get("RACINE_DONNEES", RACINE_PAR_DEFAUT)).is_dir():
        pytest.skip("Données PhysioNet introuvables : définir RACINE_DONNEES.")
    plt.show = lambda *a, **k: plt.close("all")
    espace = {"__name__": "__main__", "display": lambda *a, **k: None}
    for cellule in json.loads((DOSSIER_PROJET / "opti_cardial.ipynb").read_text(encoding="utf-8"))["cells"]:
        source = "".join(cellule["source"])
        if cellule["cell_type"] == "code" and not source.startswith("# Lancement"):
            exec(compile(source, "<opti_cardial>", "exec"), espace)
    globals().update({k: v for k, v in espace.items() if not k.startswith("__")})
    return espace


def _definir_configuration_b2():
    """Configuration du protocole B2 imbriqué (abandonné), utilisée par les démonstrations."""
    global graine_interne, graine_phase1, graine_phase2, CONFIG_B2, CONFIG_TEST

    # Graines dérivées de GRAINE et du numéro de pli externe
    def graine_interne(pli):
        return GRAINE + pli


    def graine_phase1(pli):
        return GRAINE + 100 + pli


    def graine_phase2(pli):
        return GRAINE + 200 + pli


    # Configuration B2 (lecture seule), conservée pour les démonstrations ; la baseline utilise CONFIG_BASELINE (N7)
    CONFIG_B2 = MappingProxyType({
        "nom": "B2_mobilenetv2",
        "dossier": Path("resultats/B2_imbrique"),
        "e_max": 15,
        "patience": 4,
        "critere_selection": "balanced_accuracy",
        "seuil": 0.5,
        "taux_apprentissage": 1e-3,
        "taille_lot": 16,
        "taille_lot_stats": 64,
        "n_sous_plis_internes": 5,   # 1 sous-pli sur 5 = 20 % de validation interne
    })

    # Test rapide : copie indépendante, seuls nom, dossier, e_max et patience changent
    CONFIG_TEST = MappingProxyType({
        **CONFIG_B2,
        "nom": "test_rapide",
        "dossier": Path("resultats/test_rapide"),
        "e_max": 2,
        "patience": 1,
    })
    return CONFIG_B2


@pytest.fixture(scope="session")
def configuration_b2(notebook):
    return _definir_configuration_b2()


@pytest.fixture(scope="session")
def demo(notebook):
    """demo_enregistrements / demo_fenetres : 1 normal + 1 anormal par source."""
    # Démonstration DatasetPCG : variables préfixées demo_

    # Vérification minimale de DatasetPCG sur quelques enregistrements complets
    # (1 normal + 1 anormal par source, toutes leurs fenêtres ; aucun pli n'est préparé ici)
    demo_enregistrements = (
        developpement.groupby(["partition", "label"], group_keys=False)
        .sample(n=1, random_state=GRAINE)
    )
    demo_fenetres = fenetres.loc[
        fenetres["chemin_relatif"].isin(demo_enregistrements["chemin_relatif"])
    ]
    assert demo_fenetres["chemin_relatif"].nunique() == len(demo_enregistrements)
    return demo_enregistrements, demo_fenetres


# Plis et recouvrements
def test_hash_audio_unique():
    # Aucun doublon exact interne à training-a…f (scripts/diagnostic_doublons.py)
    assert developpement["hash_audio"].is_unique


def test_sujets_training_b_renseignes():
    assert developpement.loc[masque_b, "subject_id"].fillna("").ne("").all()


def test_tables_de_recouvrement():
    assert len(recouvrements_composantes) == 45
    assert recouvrements_composantes["composante"].nunique() == 8
    assert len(recouvrements_paires) == 37
    assert recouvrements_composantes["chemin_relatif"].is_unique

    hash_par_chemin = developpement.set_index("chemin_relatif")["hash_audio"]
    assert recouvrements_composantes["chemin_relatif"].isin(hash_par_chemin.index).all()
    # La table correspond bien aux WAV actuels
    assert recouvrements_composantes["hash_audio"].eq(
        recouvrements_composantes["chemin_relatif"].map(hash_par_chemin)
    ).all()


def test_recouvrements_relus_dans_les_wav():
    # Chaque paire déclarée partage réellement ses échantillons
    for paire in recouvrements_paires.itertuples(index=False):
        _, signal_a = wavfile.read(racine / paire.chemin_a)
        _, signal_b = wavfile.read(racine / paire.chemin_b)
        assert np.array_equal(
            signal_a[paire.debut_a:paire.debut_a + paire.longueur],
            signal_b[paire.debut_b:paire.debut_b + paire.longueur],
        ), f"Recouvrement non retrouvé : {paire.chemin_a} / {paire.chemin_b}"


def test_un_groupe_par_hash_audio():
    assert developpement.groupby("hash_audio")["groupe"].nunique().eq(1).all()


# Fenêtres
def test_frequence_et_canaux():
    for ligne in developpement.itertuples(index=False):
        assert ligne.frequence_hz == FREQUENCE
        assert ligne.canaux == 1


def test_fenetres():
    # Vérifier la taille et l'affectation des fenêtres
    assert (fenetres["fin"] - fenetres["debut"]).eq(TAILLE_FENETRE).all()
    assert fenetres.groupby("chemin_relatif")["pli"].nunique().eq(1).all()
    assert fenetres.groupby("groupe")["pli"].nunique().eq(1).all()
    assert fenetres["chemin_relatif"].nunique() == len(developpement)
    assert not fenetres.duplicated(["chemin_relatif", "debut"]).any()

    # hash_audio : correspondance un-à-un avec les enregistrements, un seul pli
    assert fenetres["hash_audio"].notna().all()
    assert fenetres.groupby("chemin_relatif")["hash_audio"].nunique().eq(1).all()
    assert fenetres.groupby("hash_audio")["chemin_relatif"].nunique().eq(1).all()
    assert fenetres.groupby("hash_audio")["pli"].nunique().eq(1).all()

    empreintes_fenetres = (
        fenetres.drop_duplicates("chemin_relatif")
        .set_index("chemin_relatif")["hash_audio"].sort_index()
    )
    empreintes_dev = (
        developpement.set_index("chemin_relatif")["hash_audio"].sort_index()
    )
    assert empreintes_fenetres.equals(empreintes_dev)


def test_comparaison_des_decoupages():
    assert nb_fen.notna().all() and nb_fen.sum() == len(fenetres)
    assert comparaison_plis.xs("nouveau", level="decoupage")["recouvrements_coupés"].eq(0).all()


def test_dimensions_des_spectrogrammes_illustres():
    for classe in ["normal", "anormal"]:
        exemples = (
            fenetres.loc[fenetres["classe"].eq(classe)]
            .drop_duplicates("chemin_relatif")
            .sample(n=3, random_state=42)
        )
        for _, ligne in exemples.iterrows():
            audio = charger_fenetre(ligne)
            f, t, spectro = calculer_spectrogramme(audio)

            assert spectro.shape == (129, 153)


# Configuration
def test_configuration_b2(configuration_b2):
    assert GRAINE == 42, "GRAINE doit être définie dans la cellule des plis."
    assert CONFIG_B2["seuil"] == 0.5   # seuil codé dans evaluer_enregistrements
    assert CONFIG_B2["e_max"] == 15 and CONFIG_B2["patience"] == 4
    assert CONFIG_TEST["dossier"] != CONFIG_B2["dossier"]
    assert len({graine_interne(p) for p in range(N_PLIS)}
               | {graine_phase1(p) for p in range(N_PLIS)}
               | {graine_phase2(p) for p in range(N_PLIS)}) == 3 * N_PLIS


def test_configuration_baseline(configuration_b2):
    assert CONFIG_BASELINE["dossier"] != Path(CONFIG_TEST["dossier"])
    assert CONFIG_BASELINE["graine"] == 42 and CONFIG_BASELINE["epoques"] == 10


def test_macs_de_reference_et_moteur_fbgemm():
    assert MACS_REFERENCE == 133_175_824
    assert "fbgemm" in torch.backends.quantized.supported_engines


# Démonstrations des briques d'entraînement
def test_dataset_pcg(demo):
    demo_enregistrements, demo_fenetres = demo
    # 1) Sans normalisation : forme, valeurs finies, label 0/1, chemin cohérent
    demo_dataset = DatasetPCG(demo_fenetres)
    demo_labels_attendus = demo_enregistrements.set_index("chemin_relatif")["label"].eq(1).astype(int)

    for demo_i in range(len(demo_dataset)):
        demo_x, demo_y, demo_chemin = demo_dataset[demo_i]
        demo_ligne = demo_dataset.table.iloc[demo_i]

        assert demo_x.shape == (1, 129, 153)
        assert demo_x.dtype == torch.float32
        assert torch.isfinite(demo_x).all()
        assert demo_y.dtype == torch.long and demo_y.item() in {0, 1}
        assert demo_chemin == demo_ligne["chemin_relatif"]
        assert (racine / demo_chemin).is_file()
        assert demo_y.item() == demo_labels_attendus[demo_chemin]

    # 2) Avec normalisation : x_norm = (x - moyenne) / ecart_type
    demo_moyenne, demo_ecart_type = -75.0, 17.0   # valeurs arbitraires, uniquement pour le test
    demo_dataset_norm = DatasetPCG(demo_fenetres, demo_moyenne, demo_ecart_type)
    demo_x, _, _ = demo_dataset[0]
    demo_x_norm, _, _ = demo_dataset_norm[0]
    assert demo_x_norm.dtype == torch.float32
    assert torch.allclose(demo_x_norm, (demo_x - demo_moyenne) / demo_ecart_type)

    # 3) Passage par un DataLoader : dimensions du lot et chemins conservés
    demo_loader = DataLoader(demo_dataset, batch_size=8, shuffle=False, num_workers=0)
    demo_x, demo_y, demo_chemins = next(iter(demo_loader))
    assert demo_x.shape == (8, 1, 129, 153)
    assert list(demo_chemins) == demo_fenetres["chemin_relatif"].iloc[:8].tolist()

    print(f"Enregistrements testés : {len(demo_enregistrements)} "
          f"({demo_enregistrements['partition'].nunique()} sources × 2 classes)")
    print(f"Fenêtres testées : {len(demo_dataset)}")
    print("Labels (normal → 0, anormal → 1) :",
          demo_labels_attendus.value_counts().sort_index().to_dict())
    print("Lot DataLoader :", tuple(demo_x.shape))
    print("Tous les contrôles DatasetPCG sont passés.")


def test_calculer_statistiques(demo, configuration_b2):
    demo_enregistrements, demo_fenetres = demo
    # Vérification sur les fenêtres de démonstration : comparaison avec NumPy direct
    demo_moyenne_fn, demo_ecart_type_fn = calculer_statistiques(
        demo_fenetres, CONFIG_B2["taille_lot_stats"]
    )
    demo_valeurs = np.stack([
        calculer_spectrogramme(charger_fenetre(demo_ligne))[2]
        for _, demo_ligne in demo_fenetres.iterrows()
    ]).astype(np.float64)

    assert np.isclose(demo_moyenne_fn, demo_valeurs.mean(), rtol=1e-9)
    assert np.isclose(demo_ecart_type_fn, demo_valeurs.std(), rtol=1e-9)
    print(f"Contrôle (démonstration, {len(demo_fenetres)} fenêtres) : "
          f"moyenne {demo_moyenne_fn:.4f} dB, écart-type {demo_ecart_type_fn:.4f} dB "
          f"(identiques au calcul NumPy direct)")


def test_creer_loaders(demo, configuration_b2):
    demo_enregistrements, demo_fenetres = demo
    # Tests sur les fenêtres de démonstration (variables demo_)
    demo_chemins_tries = sorted(demo_fenetres["chemin_relatif"].unique())
    demo_fen_app = demo_fenetres[demo_fenetres["chemin_relatif"].isin(demo_chemins_tries[:6])]
    demo_fen_eval = demo_fenetres[demo_fenetres["chemin_relatif"].isin(demo_chemins_tries[6:])]
    demo_moy, demo_et = calculer_statistiques(demo_fen_app, CONFIG_B2["taille_lot_stats"])

    demo_loader_app, demo_loader_eval = creer_loaders(
        demo_fen_app, demo_moy, demo_et, CONFIG_B2["taille_lot"],
        graine=GRAINE, fenetres_eval=demo_fen_eval,
    )

    # 1) Formes, valeurs finies, couverture complète, séparation des tables
    demo_vus_app, demo_vus_eval = [], []
    demo_somme, demo_somme_carres, demo_n = 0.0, 0.0, 0
    for demo_x, demo_y, demo_ch in demo_loader_app:
        assert demo_x.shape[1:] == (1, 129, 153) and demo_x.shape[0] <= CONFIG_B2["taille_lot"]
        assert torch.isfinite(demo_x).all()
        demo_vus_app += list(demo_ch)
        demo_x = demo_x.double()
        demo_somme += demo_x.sum().item(); demo_somme_carres += demo_x.square().sum().item(); demo_n += demo_x.numel()
    for demo_x, demo_y, demo_ch in demo_loader_eval:
        assert torch.isfinite(demo_x).all()
        demo_vus_eval += list(demo_ch)

    assert next(iter(demo_loader_app))[0].shape == (16, 1, 129, 153)
    assert sorted(demo_vus_app) == sorted(demo_fen_app["chemin_relatif"])
    assert sorted(demo_vus_eval) == sorted(demo_fen_eval["chemin_relatif"])
    assert set(demo_vus_app).isdisjoint(demo_vus_eval)

    # 2) Normalisation : moyenne 0 et écart-type 1 sur la table qui a servi aux stats,
    #    et égalité exacte avec (x - moyenne) / ecart_type sur le loader non mélangé
    demo_moy_norm = demo_somme / demo_n
    demo_et_norm = (demo_somme_carres / demo_n - demo_moy_norm ** 2) ** 0.5
    assert abs(demo_moy_norm) < 1e-5 and abs(demo_et_norm - 1) < 1e-5
    demo_x_eval, _, _ = next(iter(demo_loader_eval))
    demo_x_brut = torch.stack([DatasetPCG(demo_fen_eval)[demo_i][0] for demo_i in range(len(demo_x_eval))])
    assert torch.allclose(demo_x_eval, (demo_x_brut - demo_moy) / demo_et)

    # 3) Mélange : apprentissage mélangé et reproductible, évaluation dans l'ordre
    demo_ordre = lambda demo_l: [c for _, _, ch in demo_l for c in ch]
    demo_a = demo_ordre(creer_loaders(demo_fen_app, demo_moy, demo_et, CONFIG_B2["taille_lot"], graine=GRAINE)[0])
    demo_b = demo_ordre(creer_loaders(demo_fen_app, demo_moy, demo_et, CONFIG_B2["taille_lot"], graine=GRAINE)[0])
    demo_c = demo_ordre(creer_loaders(demo_fen_app, demo_moy, demo_et, CONFIG_B2["taille_lot"], graine=GRAINE + 1)[0])
    assert demo_a == demo_b and demo_a != demo_c
    assert demo_vus_eval == demo_fen_eval["chemin_relatif"].tolist()

    # 4) Validation facultative (cas de la phase 2)
    demo_loader_seul, demo_aucun = creer_loaders(demo_fen_app, demo_moy, demo_et, CONFIG_B2["taille_lot"], graine=GRAINE)
    assert demo_aucun is None and len(demo_loader_seul.dataset) == len(demo_fen_app)

    # 5) Tables qui se recouvrent : refusées
    try:
        creer_loaders(demo_fen_app, demo_moy, demo_et, CONFIG_B2["taille_lot"], graine=GRAINE, fenetres_eval=demo_fen_app)
        raise RuntimeError("Recouvrement non détecté")
    except AssertionError:
        pass

    print(f"Tests (démonstration) : {len(demo_fen_app)} fenêtres d'apprentissage / "
          f"{len(demo_fen_eval)} fenêtres d'évaluation")
    print(f"Normalisation (apprentissage) : moyenne {demo_moy_norm:.2e}, écart-type {demo_et_norm:.6f}")
    print("Tous les contrôles des DataLoaders sont passés.")


def test_creer_modele_et_optimiseur(configuration_b2):
    # Tests sur des modèles de démonstration (aucun entraînement)
    demo_modele_a, demo_optim_a = creer_modele_et_optimiseur(graine_phase1(0), CONFIG_B2)
    torch.rand(1000)   # consommer de l'aléa : la graine doit suffire à reproduire
    demo_modele_b, demo_optim_b = creer_modele_et_optimiseur(graine_phase1(0), CONFIG_B2)
    demo_modele_c, demo_optim_c = creer_modele_et_optimiseur(graine_phase2(0), CONFIG_B2)

    demo_etat_a = demo_modele_a.state_dict()
    demo_etat_b = demo_modele_b.state_dict()
    demo_etat_c = demo_modele_c.state_dict()

    # 1) Même graine : modèles identiques
    assert all(torch.equal(demo_etat_a[k], demo_etat_b[k]) for k in demo_etat_a)

    # 2) Graines différentes : initialisations différentes
    demo_differents = [
        k for k in demo_etat_a
        if demo_etat_a[k].is_floating_point() and not torch.equal(demo_etat_a[k], demo_etat_c[k])
    ]
    assert "features.0.0.weight" in demo_differents
    assert "classifier.1.weight" in demo_differents

    # 3) Indépendance : objets et tenseurs distincts, chaque optimiseur lié à son modèle
    assert demo_modele_a is not demo_modele_b and demo_optim_a is not demo_optim_b
    demo_ptr_a = {p.data_ptr() for p in demo_modele_a.parameters()}
    demo_ptr_b = {p.data_ptr() for p in demo_modele_b.parameters()}
    assert demo_ptr_a.isdisjoint(demo_ptr_b)
    assert {id(p) for g in demo_optim_a.param_groups for p in g["params"]}.isdisjoint(
        {id(p) for p in demo_modele_b.parameters()}
    )
    with torch.no_grad():
        demo_modele_a.classifier[1].weight.add_(1.0)
    assert not torch.equal(demo_modele_a.classifier[1].weight, demo_modele_b.classifier[1].weight)

    # 4) États initiaux vides et distincts
    assert len(demo_optim_a.state) == len(demo_optim_b.state) == len(demo_optim_c.state) == 0
    assert demo_optim_a.state is not demo_optim_b.state

    # 5) Taux d'apprentissage issu de la configuration
    assert demo_optim_a.param_groups[0]["lr"] == CONFIG_B2["taux_apprentissage"] == 1e-3

    print(f"Paramètres par modèle : {sum(p.numel() for p in demo_modele_a.parameters()):,}")
    print(f"Tenseurs aléatoires différents entre graines {graine_phase1(0)} et {graine_phase2(0)} : "
          f"{len(demo_differents)}")
    print("Taux d'apprentissage :", demo_optim_a.param_groups[0]["lr"])
    print("Tous les contrôles de creer_modele_et_optimiseur sont passés.")

    del demo_modele_a, demo_modele_b, demo_modele_c, demo_optim_a, demo_optim_b, demo_optim_c
    del demo_etat_a, demo_etat_b, demo_etat_c
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_calculer_poids_fenetres(demo):
    demo_enregistrements, demo_fenetres = demo
    # Tests sur les fenêtres de démonstration
    demo_poids_par_chemin, demo_infos_poids = calculer_poids_fenetres(demo_fenetres)
    demo_contrib = (
        demo_fenetres["chemin_relatif"].map(demo_poids_par_chemin)
        .groupby(demo_fenetres["label"]).sum()
    )
    assert set(demo_poids_par_chemin) == set(demo_fenetres["chemin_relatif"])
    assert np.isclose(demo_contrib[-1], demo_contrib[1])
    assert np.isclose(
        demo_fenetres["chemin_relatif"].map(demo_poids_par_chemin).mean(), 1.0
    )
    assert creer_critere().reduction == "none"

    print("Démonstration — enregistrements [normal, anormal] :", demo_infos_poids["effectifs_enregistrements"],
          "| fenêtres :", demo_infos_poids["effectifs_fenetres"])
    print(f"Démonstration — poids par fenêtre : min {demo_infos_poids['poids_fenetre_min']:.4f}, "
          f"max {demo_infos_poids['poids_fenetre_max']:.4f} ; contributions des classes : "
          f"{demo_contrib[-1]:.2f} / {demo_contrib[1]:.2f}")
