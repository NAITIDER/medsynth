from common import *

b = Builder()
page_de_garde(
    b, "C", "siham", "Filtre de qualité, analyse des images synthétiques et intégration",
    "Tu décides quelles images synthétiques ont le droit d'entrer dans l'expérience C. Tu entraînes deux "
    "classifieurs auxiliaires gelés et distincts (un pour filtrer, un pour mesurer la fidélité), tu fixes les seuils "
    "sur la validation, tu mesures fidélité, diversité et mémorisation, puis tu assembles le notebook final. Tout "
    "le filtre se développe et se teste sur de faux lots synthétiques, sans attendre le générateur.",
    [["`medsynth/filtre.py`, `qualite.py`, `viz.py` testés sur faux lots", "yassine, souhaib", "S1-J5"],
     ["`ckpt/clf_filtre_v01_best.pt`, `ckpt/clf_eval_v01_best.pt` gelés", "pipeline, souhaib", "S1-J5"],
     ["`configs/filtre_v01.yaml` (seuils fixés sur validation)", "tous", "S2-J3"],
     ["`results/qualite_*.csv` par w (choix de w avec souhaib)", "souhaib", "S3-J1"],
     ["lot filtré `synth_filtre_*.npz` + `filtre_*.csv`", "yassine", "S3-J1"],
     ["`MedSynth_final.ipynb` exécutable de haut en bas", "les trois", "S4-J2"]])

equipe(b, "siham (C)")

b.h1("2. Objectifs du filtre de qualité")
b.p("La fiche impose un filtre **défini explicitement** : rejet des échantillons dont la confiance d'un "
    "classifieur auxiliaire gelé dans la classe demandée est sous un seuil, ou dont la distance au plus proche "
    "voisin d'entraînement est sous un seuil de quasi-copie ; **seuils fixés sur la validation**. Il protège "
    "l'expérience C contre deux défauts :")
b.ul(["**Mauvais label** : une image demandée « STR » qui ressemble à du muscle lisse ajouterait du bruit d'étiquette dans les classes rares.",
      "**Quasi-copie** : une image presque identique à une image du train réduit n'apporte aucune information nouvelle et révèle une mémorisation (risque maximal pour les classes rares, entraînées sur peu d'exemples)."])
b.p("Objectifs mesurables de ta partie :")
b.ol(["Deux classifieurs auxiliaires gelés, distincts, entraînés sur le train réduit uniquement.",
      "Une règle de rejet écrite, des seuils par classe fixés sur validation et versionnés dans un YAML.",
      "Le taux de rejet par classe et par motif pour chaque lot.",
      "Un tableau de fidélité, diversité et mémorisation par w, qui sert au choix de w et au rapport.",
      "Les figures exigées : exemples acceptés et rejetés, plus proches voisins réels, exemples d'échec.",
      "Un notebook final qui relit les fichiers des trois membres et tourne de haut en bas."])

b.h1("3. Conception des classifieurs auxiliaires")
b.p("La fiche demande que la fidélité soit mesurée par un classifieur gelé **distinct** de celui du filtre : si "
    "l'on mesurait avec l'outil qui a trié, la fidélité serait mécaniquement élevée (on garde ce que ce classifieur "
    "aime). On utilise donc deux architectures et deux graines différentes.")
b.table([["", "`clf_filtre`", "`clf_eval`"],
         ["Rôle", "décider l'acceptation (confiance dans la classe demandée) ; choix de w", "mesurer la fidélité de classe et fournir l'espace de features pour diversité et distance de Fréchet"],
         ["Architecture", "CNN simple : 4 blocs (convolution 3 × 3, BatchNorm, ReLU) de 32, 64, 128, 128 canaux, max-pooling après les blocs 2 et 3, moyenne globale, dropout 0,3, linéaire 9", "`resnet18_28px` de yassine (`classifieur.py`), features de 512 dimensions avant la couche finale"],
         ["Graine", "100", "200"],
         ["Données", "train réduit, `WeightedRandomSampler` (classes équilibrées dans chaque batch)", "train réduit, même échantillonnage équilibré"],
         ["Arrêt", "meilleur F1 macro sur validation, patience 5", "idem"],
         ["Après entraînement", "gelé (`eval()`, `requires_grad=False`), checkpoint `clf_filtre_v01_best.pt`", "gelé, `clf_eval_v01_best.pt`"]],
        [2.4, 7.3, 7.3])
b.note("Pourquoi l'échantillonnage équilibré : les classes rares n'ont que 1 % ou 5 % de leurs images. Sans "
       "rééquilibrage, `clf_filtre` serait peu confiant sur ces classes et rejetterait presque toutes leurs images "
       "synthétiques, c'est-à-dire justement celles dont l'expérience C a besoin. Ce biais doit tout de même être "
       "mesuré (rappel par classe sur validation) et discuté à l'oral.")
b.p("En attendant `classifieur.py` (S1-J4), utilise `torchvision.models.resnet18(num_classes=9)` avec "
    "`conv1` 3 × 3 de pas 1 et `maxpool = nn.Identity()` : c'est la même architecture.")

b.h1("4. Confiance dans la classe demandée")
b.p("Pour une image synthétique x générée avec le label demandé c, la confiance est la probabilité softmax que "
    "`clf_filtre` attribue à c (et non la probabilité maximale) :")
b.code('''
@torch.no_grad()
def confiance_classe_demandee(clf, images_u8, labels_demandes, batch=1024):
    p = torch.cat([F.softmax(clf(vers_tenseur(images_u8[i:i + batch]).cuda()), dim=1).cpu()
                   for i in range(0, len(images_u8), batch)])
    conf = p[torch.arange(len(p)), torch.as_tensor(labels_demandes)]
    return conf.numpy(), p.argmax(1).numpy()               # (confiance, label_predit)
''')
b.p("Mesure aussi la calibration de `clf_filtre` sur validation (diagramme de fiabilité, erreur de calibration "
    "attendue ECE à 15 intervalles). Si elle est mauvaise, une mise à l'échelle par température ajustée sur la "
    "validation est autorisée ; elle doit être faite **avant** le choix des seuils et notée dans le YAML.")

b.h1("5. Distance au plus proche voisin d'entraînement")
b.ul(["**Espace :** pixels en [-1, 1], vecteur de 3 × 28 × 28 = 2 352 valeurs, distance euclidienne L2. Simple, interprétable (une quasi-copie est proche pixel à pixel) et indépendant des classifieurs.",
      "**Banque :** toutes les images du train réduit (toutes classes), c'est-à-dire exactement ce que le DDPM a vu. Jamais `idx_retires`, jamais la validation.",
      "**Invariance :** une rotation de 90° ou une symétrie d'une image d'entraînement est aussi une copie. La distance retenue est le minimum sur les 8 transformations du groupe diédral de l'image synthétique.",
      "**Calcul :** ‖a − b‖² = ‖a‖² + ‖b‖² − 2 a·b par produit matriciel sur GPU, requêtes par blocs de 1 000, banque en float16."])
b.code('''
class BanqueVoisins:
    def __init__(self, X_train_reduit_u8, y_train_reduit, device="cuda"):
        self.B = vers_tenseur(X_train_reduit_u8).flatten(1).half().to(device)   # (M, 2352)
        self.n2 = (self.B.float() ** 2).sum(1)
    def plus_proche(self, X_u8, bloc=1000):
        meilleurs_d, meilleurs_i = [], []
        for i in range(0, len(X_u8), bloc):
            q = vers_tenseur(X_u8[i:i + bloc]).to(self.B.device)
            d_min = None
            for k in range(4):
                for flip in (False, True):
                    v = torch.rot90(q, k, dims=(2, 3)); v = v.flip(3) if flip else v
                    v = v.flatten(1)
                    d2 = (v ** 2).sum(1, keepdim=True) + self.n2 - 2 * (v.half() @ self.B.T).float()
                    d, j = d2.clamp_min(0).min(1)
                    ...   # garder le minimum sur les 8 transformations
        return np.sqrt(dist), idx                    # (N,) float32, (N,) int64
''')
b.p("Complément d'analyse (pas de règle de rejet) : distance cosinus dans l'espace des features de `clf_eval`. Elle "
    "repère des images « sémantiquement » proches d'une image d'entraînement sans être identiques pixel à pixel.")

b.h1("6. Définition et validation des seuils")
b.p("Tous les seuils sont calculés sur la **validation officielle** (même centre que le train, jamais le test), par "
    "classe, et écrits dans `configs/filtre_v01.yaml` avec leur justification.")
b.h2("6.1 Seuil de confiance τ_c")
b.code('''
τ_c = max( 0.5 , quantile_5%( p_clf_filtre(c | x)  pour x ∈ val, y(x) = c ) )
''')
b.p("Lecture : sur de vraies images de la classe c, le filtre n'en rejetterait que 5 %. Une image synthétique "
    "moins convaincante que 95 % des vraies images de sa classe est rejetée. Le plancher 0,5 garantit que la classe "
    "demandée est au moins majoritaire. Rapporte aussi, pour chaque τ_c, la précision sur validation (parmi les "
    "images de val dont p(c|x) ≥ τ_c, proportion de vraies images c).")
b.h2("6.2 Seuil de quasi-copie δ_c")
b.code('''
δ_c = quantile_1%( dist_ppv(x)  pour x ∈ val, y(x) = c )
# même distance diédrale, même banque que pour les images synthétiques
''')
b.p("Lecture : la validation contient des images réelles **indépendantes** du train ; leur distance au train "
    "réduit décrit la distance « naturelle » entre deux patches différents. Une image synthétique plus proche d'une "
    "image d'entraînement que 99 % des vraies images indépendantes est traitée comme une quasi-copie. On affiche "
    "l'histogramme des distances val → train avec δ_c, puis celui des distances synthétique → train.")
b.h2("6.3 Sensibilité")
b.p("Pour 3 % et 10 % (confiance) et 0,5 % et 5 % (distance), recalculer les taux de rejet par classe sur le "
    "premier vrai lot : cela montre au professeur que la conclusion ne dépend pas d'un réglage fin. Les seuils "
    "officiels restent ceux de 6.1 et 6.2, fixés avant de voir les résultats de C.")
b.code('''
# configs/filtre_v01.yaml (structure ; les valeurs viennent des sorties du notebook 05)
version: filtre_v01
clf_filtre: ckpt/clf_filtre_v01_best.pt
temperature: 1.0
regle_confiance: "max(0.5, quantile 5% de p(c|x) sur val, classe c)"
regle_distance: "quantile 1% de dist_ppv diédrale val -> train réduit, classe c"
confiance: {0: ..., 1: ..., ..., 8: ...}
distance:  {0: ..., 1: ..., ..., 8: ...}
md5_indices: ...
''')

b.h1("7. Règles de rejet et taux de rejet par classe")
b.table([["Condition", "Motif", "Décision"],
         ["confiance ≥ τ_c et dist_ppv ≥ δ_c", "`ok`", "acceptée"],
         ["confiance < τ_c et dist_ppv ≥ δ_c", "`confiance`", "rejetée (classe douteuse)"],
         ["confiance ≥ τ_c et dist_ppv < δ_c", "`quasi_copie`", "rejetée (mémorisation)"],
         ["confiance < τ_c et dist_ppv < δ_c", "`les_deux`", "rejetée"]],
        [7, 3, 7])
b.code('''
def filtrer(images_u8, labels_demandes, clf_filtre, banque, seuils) -> pd.DataFrame:
    conf, pred = confiance_classe_demandee(clf_filtre, images_u8, labels_demandes)
    dist, idx_ppv = banque.plus_proche(images_u8)
    tau = np.array([seuils.confiance[c] for c in labels_demandes])
    dlt = np.array([seuils.distance[c] for c in labels_demandes])
    ok_c, ok_d = conf >= tau, dist >= dlt
    motif = np.select([ok_c & ok_d, ~ok_c & ok_d, ok_c & ~ok_d], ["ok", "confiance", "quasi_copie"],
                      default="les_deux")
    return pd.DataFrame({"idx": np.arange(len(images_u8)), "label_demande": labels_demandes,
                         "label_predit": pred, "confiance": conf, "dist_ppv": dist,
                         "idx_ppv_train": idx_ppv, "accepte": motif == "ok", "motif": motif})

def taux_rejet(df) -> pd.DataFrame:
    """Une ligne par classe : n, taux_rejet, part de chaque motif."""
    return (df.assign(rejet=~df.accepte)
              .groupby("label_demande")
              .agg(n=("idx", "size"), taux_rejet=("rejet", "mean"),
                   part_confiance=("motif", lambda m: (m == "confiance").mean()),
                   part_quasi_copie=("motif", lambda m: (m == "quasi_copie").mean())))
''')
b.p("Le lot filtré garde, pour chaque classe rare, les `n_requis_par_classe` **premières** images acceptées dans "
    "l'ordre du lot (valeur fournie par yassine). S'il en manque, tu le signales immédiatement à souhaib avec le "
    "taux de rejet mesuré : il génère un complément avec une nouvelle graine, et le JSON du lot filtré liste les "
    "lots sources.")
b.note("Un taux de rejet élevé n'est pas un échec à cacher : c'est un résultat. Le rapport doit le donner par "
       "classe et par motif, et le relier au nombre d'images réelles dont le DDPM disposait pour cette classe.")

b.h1("8. Fidélité, diversité et risque de mémorisation")
b.table([["Mesure", "Définition", "Référence de comparaison", "Où"],
         ["Fidélité de classe", "exactitude de `clf_eval` sur les images synthétiques, label attendu = label demandé, par classe", "exactitude de `clf_eval` sur les vraies images de validation de la même classe (plafond réaliste)", "`qualite.fidelite`"],
         ["Distance de Fréchet (features `clf_eval`)", "distance de Fréchet entre gaussiennes ajustées aux features synthétiques et réelles (val) ; globale (≥ 1 800 images) et par classe après ACP à 32 dimensions ajustée sur le train réduit", "même distance entre deux moitiés de la validation (bruit d'estimation) ; DDPM inconditionnel pour la valeur globale", "`qualite.distance_frechet`"],
         ["Diversité intra-classe", "moyenne des distances cosinus entre paires de features synthétiques d'une classe", "même mesure sur les vraies images de val de la classe ; on rapporte le ratio synthétique / réel", "`qualite.diversite`"],
         ["Mémorisation", "distribution de `dist_ppv` synthétique → train, proportion sous δ_c", "distribution val → train (même banque)", "`filtre.BanqueVoisins`"],
         ["Taux d'acceptation", "1 − taux de rejet, par classe et par w", "—", "`filtre.taux_rejet`"]],
        [3, 6, 5.2, 2.8])
b.note("La distance de Fréchet calculée avec un ResNet-18 entraîné sur PathMNIST n'est **pas** comparable au FID "
       "publié (Inception, ImageNet). Il faut le dire explicitement : on l'utilise seulement pour comparer nos "
       "propres modèles et valeurs de w entre eux.")
b.p("**Compromis fidélité/diversité (amélioration C de la fiche).** Pour chaque w du balayage de souhaib, une ligne "
    "dans `results/qualite_balayage_w.csv` : w, classe, fidélité (`clf_eval`), ratio de diversité, distance de "
    "Fréchet, taux d'acceptation (`clf_filtre`), proportion de quasi-copies. On trace fidélité et diversité en "
    "fonction de w : c'est la figure centrale de la partie guidance.")
b.p("**Règle de choix de w** (écrite à l'avance, commune avec souhaib) : on retient le w qui maximise le taux "
    "d'acceptation du filtre sur les classes rares, à condition que le ratio de diversité reste ≥ 0,8 et que la "
    "proportion de quasi-copies ne dépasse pas celle de w = 0. La fidélité rapportée vient de `clf_eval`, qui n'a "
    "pas servi au choix.")

b.h1("9. Visualisations")
b.table([["Figure", "Contenu", "Fichier"],
         ["Seuils", "histogrammes de p(c|x) et de `dist_ppv` sur validation, avec τ_c et δ_c, par classe", "`figures/p5_seuils_*.png`"],
         ["Acceptées / rejetées", "pour chaque classe rare : 10 acceptées, puis 10 rejetées par motif, avec confiance et distance en légende", "`figures/p5_acceptees_rejetees_*.png`"],
         ["Plus proches voisins", "paires synthétique | voisin du train pour les 12 plus petites distances de chaque classe rare", "`figures/p5_voisins_*.png`"],
         ["Mémorisation", "histogrammes superposés synthétique → train et val → train", "`figures/p5_memorisation.png`"],
         ["Taux de rejet", "barres par classe et par motif, pour le lot final et pour chaque w", "`figures/p5_taux_rejet.png`"],
         ["Compromis w", "fidélité et diversité en fonction de w (une courbe par classe rare)", "`figures/p4_compromis_w.png`"],
         ["Échecs", "images synthétiques mal classées par `clf_eval` et confusions des classifieurs C", "`figures/p7_echecs.png`"]],
        [3, 9.5, 4.5])
b.code('''
def grille_acceptees_rejetees(images_u8, df, classe, n=10, chemin=None): ...
def grille_voisins(images_u8, df, X_train_reduit_u8, classe, n=12, chemin=None): ...
def courbe_compromis_w(df_qualite: pd.DataFrame, classes_rares, chemin=None): ...
# imshow(..., interpolation="nearest") partout, comme la Partie 1 : on montre les vrais pixels
''')

b.h1("10. Interfaces pour recevoir les images de souhaib")
b.ul(["Tu lis uniquement des fichiers du contrat : `synth/synth_{modele}_vNN_w{w}_s{graine}.npz` (`images` uint8 (N,28,28,3), `labels` int64 (N,)) et son `.json`.",
      "À la réception, contrôle automatique : formes, dtypes, labels dans les classes annoncées, `md5_indices` du JSON égal à celui de `config_jeu_reduit.json`, MD5 du fichier égal à celui du registre.",
      "Tu n'appelles `generer()` directement que pour l'intégration à blanc (I1) et les petits contrôles ; les lots du rapport viennent toujours des fichiers de souhaib, pour que la provenance soit unique.",
      "Tu livres à yassine `synth/synth_filtre_{lot}.npz` (mêmes clés) et `synth/filtre_{lot}.csv`, plus un JSON : lot source, version des seuils, taux de rejet par classe, nombre d'images livrées par classe."])
b.code('''
def verifier_lot(chemin_npz: Path, cfg_jeu: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    d = np.load(chemin_npz); meta = json.load(open(chemin_npz.with_suffix(".json")))
    X, y = d["images"], d["labels"]
    assert X.dtype == np.uint8 and X.shape[1:] == (28, 28, 3) and y.dtype == np.int64
    assert set(np.unique(y)) <= set(meta["classes"])
    assert meta["md5_indices"] == cfg_jeu["md5_indices"], "Lot généré sur un autre train réduit"
    return X, y, meta
''')

b.h1("11. Tâches provisoires sans attendre le générateur")
b.p("Tout le filtre se construit sur de **faux lots**, au format exact du contrat. Ils servent à tester le code ; "
    "aucun chiffre issu d'un faux lot n'est rapporté comme résultat.")
b.table([["Faux lot", "Construction", "Résultat attendu du filtre"],
         ["Copies exactes", "200 images tirées du train réduit, labels vrais", "100 % rejetées `quasi_copie` (distance 0)"],
         ["Copies transformées", "les mêmes après rotation 90°, symétrie, bruit gaussien σ = 0,02", "100 % rejetées grâce à la distance diédrale ; le bruit faible doit rester sous δ_c"],
         ["Copies décalées", "décalage de 1 et 2 pixels", "à mesurer et à documenter : limite connue de la distance en pixels"],
         ["Vraies images indépendantes", "images de validation, labels vrais", "≈ 95 % acceptées par construction (contrôle de cohérence, pas une évaluation)"],
         ["Mauvais labels", "images de validation, labels permutés aléatoirement", "très majoritairement rejetées `confiance`"],
         ["Bruit pur", "`np.random.randint(0, 256, (200, 28, 28, 3))`", "rejetées `confiance`"],
         ["Réel contre réel", "deux moitiés de la validation", "distance de Fréchet et ratio de diversité de référence (≈ 1)"]],
        [3.4, 6.6, 7])
b.p("Autres tâches indépendantes : `viz.py`, `qualite.py`, squelette de `MedSynth_final.ipynb` (titres, cellules "
    "de chargement des fichiers, figures provisoires), notebook `00_integration.ipynb` pour I1.")

b.h1("12. Tâches, statut et dépendances")
b.h2("12.1 Tâches dans l'ordre")
b.table([["#", "Tâche", "Statut", "Début", "Fin visée"],
         ["C1", "Valider le contrat (format des lots, `filtrer()`, sorties)", "[INDÉPENDANTE]", "S1-J1", "S1-J1"],
         ["C2", "`filtre.py` (`BanqueVoisins`, `SeuilsFiltre`, `filtrer`, `taux_rejet`) + faux lots", "[INDÉPENDANTE]", "S1-J1", "S1-J4"],
         ["C3", "`qualite.py`, `viz.py`, tests réel contre réel", "[INDÉPENDANTE]", "S1-J2", "S1-J5"],
         ["C4", "Entraîner `clf_filtre` et `clf_eval` sur le train réduit", "[DÉPENDANTE]", "S1-J3", "S1-J5"],
         ["C5", "Intégration à blanc I1 (`00_integration.ipynb`)", "[INTÉGRATION]", "S1-J5", "S1-J5"],
         ["C6", "Calibration, seuils τ_c et δ_c, `filtre_v01.yaml`", "[PARALLÈLE]", "S2-J1", "S2-J3"],
         ["C7", "Mesures sur checkpoints intermédiaires et premier vrai lot (I2)", "[DÉPENDANTE]", "S2-J3", "S2-J5"],
         ["C8", "Balayage de w : `qualite_balayage_w.csv`, choix de w avec souhaib", "[DÉPENDANTE]", "S2-J5", "S3-J1"],
         ["C9", "Filtrage du lot final, livraison à yassine (I3)", "[DÉPENDANTE]", "S3-J1", "S3-J1"],
         ["C10", "Fidélité, diversité, mémorisation, figures, analyse des échecs", "[PARALLÈLE]", "S3-J1", "S3-J5"],
         ["C11", "Contrôle de l'ouverture unique du test (I4), notebook final", "[INTÉGRATION]", "S4-J1", "S4-J2"]],
        [0.8, 8.4, 2.8, 1.5, 1.5])
b.h2("12.2 Tes dépendances envers yassine (A) et souhaib (B)")
b.table([["Tâche", "Responsable externe", "Livrable attendu", "Statut", "Ce que tu fais pendant l'attente"],
         ["C4 classifieurs, banque de voisins", "yassine (A)", "`train_reduit_indices.npz` + `config_jeu_reduit.json` définitifs ; levée S1-J2", "[DÉPENDANTE]", "C2, C3 sur le jeu provisoire `[7, 8]` à 5 % marqué `PROVISOIRE`"],
         ["`clf_eval`", "yassine (A)", "`classifieur.py` (`resnet18_28px`) ; levée S1-J4", "[PARALLÈLE]", "`torchvision.models.resnet18` adapté (même architecture)"],
         ["C5 intégration à blanc", "souhaib (B)", "`generer()` importable, U-Net non entraîné ; levée S1-J5", "[INTÉGRATION]", "C2, C3"],
         ["C7", "souhaib (B)", "`ckpt/ddpm_cond_v01_ep*.pt` intermédiaires (dès S2-J3), premier lot w = 0 (S2-J5)", "[DÉPENDANTE]", "C6, figures de seuils, squelette du notebook final"],
         ["C8", "souhaib (B)", "lots `synth_ddpm_cond_v01_w{w}_s0.npz` pour w ∈ {0 ; 0,5 ; 1 ; 2 ; 3 ; 5}", "[DÉPENDANTE]", "réglage des figures sur le premier lot"],
         ["C9", "souhaib (B) et yassine (A)", "lot final `…_w{w}_s1.npz` (S3-J1) ; `n_requis_par_classe` (S2-J2)", "[DÉPENDANTE]", "préparer le notebook de filtrage paramétré par le nom du lot"],
         ["C11", "yassine (A)", "15 JSON `results/test/` et `resume_ABC.csv` (S4-J1)", "[INTÉGRATION]", "rédaction des parties 5 et 7, figures qualité"]],
        [2.5, 2.3, 5.2, 2.6, 4.4])
b.p("**Qui attend quoi de toi :** souhaib attend `clf_filtre` (contrôle du conditionnement, S1-J5) et "
    "`qualite_balayage_w.csv` (choix de w, S3-J1) ; yassine attend le lot filtré (S3-J1), qui est sur le chemin "
    "critique. Si le filtre prend du retard, yassine lance C-brut sur le lot non filtré, et ton lot filtré devient "
    "une comparaison supplémentaire.")

b.h1("13. Tests, livrables et critères de validation")
b.table([["Test", "Critère de réussite"],
         ["Faux lots (section 11)", "chaque ligne du tableau donne le résultat attendu ; `tests/test_filtre.py` vert"],
         ["Déterminisme", "`filtrer()` exécuté deux fois sur le même lot : DataFrame identique"],
         ["Seuils relus", "`SeuilsFiltre.depuis_yaml()` redonne exactement les seuils calculés, sans recalcul"],
         ["Classifieurs gelés", "même F1 val en rechargeant le checkpoint ; aucun gradient (`requires_grad=False`)"],
         ["Distinction des classifieurs", "architectures et graines différentes, écrites dans les deux checkpoints"],
         ["Pas de fuite", "banque = train réduit exact (`md5_indices`) ; validation absente de la banque ; test jamais chargé avant I4"],
         ["Cohérence des comptes", "acceptées + rejetées = taille du lot, pour chaque classe"],
         ["Notebook final", "exécution complète sur un compte Kaggle qui ne l'a jamais lancé, en moins d'une heure, sans réentraînement"]],
        [4.5, 12.5])
b.p("**Critères de fin :** seuils dans `filtre_v01.yaml` avec leur justification ; lot filtré livré avec taux de "
    "rejet par classe et par motif ; tableau fidélité/diversité/mémorisation par w ; toutes les figures de la "
    "section 9 ; notebook final exécutable de haut en bas.")

b.h1("14. Ton planning personnel")
b.table([["Semaine", "Objectifs", "Livrables", "Point de contrôle"],
         ["S1", "C1 à C5", "`filtre.py`, `qualite.py`, `viz.py`, deux classifieurs gelés", "J5 : intégration à blanc I1"],
         ["S2", "C6, C7", "`filtre_v01.yaml`, premières mesures", "J5 : premier vrai lot filtré (I2)"],
         ["S3", "C8, C9, C10", "`qualite_balayage_w.csv`, lot filtré final, figures", "J1 : lot livré à yassine (I3)"],
         ["S4", "C11", "`MedSynth_final.ipynb`, figures finales", "J1 test ; J2 notebook complet ; J4 répétition"]],
        [1.5, 3.5, 7, 5])

contrat(b, "15")
planning(b, "16")
coordination(b, "17")

b.h1("18. Checklist de validation")
b.check(["`clf_filtre` et `clf_eval` entraînés sur le train réduit, gelés, distincts (architecture et graine)",
         "Rappel par classe des deux classifieurs sur validation rapporté (biais sur les classes rares discuté)",
         "Seuils τ_c et δ_c calculés sur validation, versionnés dans `filtre_v01.yaml` avant les runs C",
         "Distance diédrale et banque = train réduit exact",
         "Tous les tests sur faux lots verts",
         "Taux de rejet par classe et par motif pour chaque lot",
         "Tableau fidélité / diversité / distance de Fréchet / quasi-copies par w, et choix de w selon la règle écrite",
         "Figures : seuils, acceptées/rejetées, plus proches voisins, mémorisation, taux de rejet, compromis w, échecs",
         "Avertissement : distance de Fréchet non comparable au FID publié ; images non diagnostiques",
         "Notebook final exécuté de haut en bas sur un compte neuf",
         "Tu sais expliquer `generer()` (souhaib) et le protocole A/B/C (yassine)"])

b.h1("19. Ta contribution à la soutenance")
b.p("**Bloc 3, première partie (≈ 4 minutes) :** définition du filtre (confiance dans la classe demandée et "
    "quasi-copie), justification des seuils sur validation, taux de rejet par classe, fidélité et diversité en "
    "fonction de w, plus proches voisins des classes rares. Tu passes ensuite la parole à yassine pour le tableau "
    "A/B/C. Tu présentes aussi la démarche d'intégration si le professeur demande comment l'équipe s'est organisée.")
b.p("**Interfaces à savoir expliquer :** ce que tu reçois de souhaib (format des lots), ce que tu livres à yassine "
    "(lot filtré), pourquoi `clf_eval` est distinct de `clf_filtre`.")
b.p("**Questions que tu dois maîtriser :**")
b.ul(["Pourquoi deux classifieurs distincts ? Que se passerait-il si le filtre et la mesure de fidélité utilisaient le même ?",
      "Comment le seuil de quasi-copie a-t-il été fixé sans le test ? Pourquoi en pixels plutôt qu'en features ?",
      "Votre filtre rejette davantage sur les classes rares : biais du classifieur auxiliaire ou mauvaise qualité réelle ?",
      "Que mesure votre distance de Fréchet, et pourquoi n'est-elle pas comparable au FID des articles ?",
      "Le DDPM a-t-il mémorisé des images ? Comment le montrez-vous ?",
      "Question hors de ton bloc : pourquoi prédire le bruit ε, et pourquoi le DDPM est-il entraîné sur le train réduit ?"])

construire("/mnt/project-files/medsynth/MedSynth_Plan_Membre_C.pdf", "MedSynth — Plan de travail du membre C (siham)", b)
print("ok C")
