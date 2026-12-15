# MedSynth — Plan de travail du membre A

**Membre yassine · Données, analyse exploratoire et classification**

Génération conditionnelle de patches histologiques par diffusion (DDPM, U-Net, PathMNIST). Version 1.0 du 11 décembre 2026 — contrat technique commun v1.0.

> Tu poses la base commune de tout le projet : le train réduit et ses indices, que le DDPM et les classifieurs auxiliaires utiliseront. Tu possèdes ensuite le classifieur ResNet-18 partagé et l'expérience qui répond à la question de recherche : A (réel réduit), B (réel réduit + augmentation classique), C (réel réduit + synthétique filtré), 3 graines, plusieurs ratios de synthétique, évaluation unique sur le test officiel.

| Livrable principal | Destinataire | Échéance |
| --- | --- | --- |
| `train_reduit_indices.npz` + `config_jeu_reduit.json` (avec `md5_indices`) | souhaib, siham | S1-J2 |
| `medsynth/data.py` (contrat v1.0) | souhaib, siham | S1-J3 |
| `medsynth/classifieur.py` (ResNet-18 28 px) + `augment.py` | siham | S1-J4 |
| 6 JSON validation A et B | siham | fin S2 |
| 9 JSON validation C, puis 15 JSON test + `resume_ABC.csv` | siham | S3-J5 / S4-J1 |

## 1. L'équipe et le projet en une page

Le projet est une chaîne de sept étapes partagée en trois responsabilités. Le seul vrai goulot est le DDPM conditionnel entraîné : tout le reste peut avancer sur des données provisoires jusqu'à sa livraison.

**Question de recherche.** Des images produites par un DDPM conditionnel, puis filtrées, améliorent-elles le F1 macro et le rappel des classes rendues rares de PathMNIST, sans recopier les images d'entraînement ?

| Membre | Rôle (lettre) | Possède | Notebooks |
| --- | --- | --- | --- |
| yassine | A — Données et classification | train réduit et ses indices, `data.py`, ResNet-18 commun, augmentation classique, `metriques.py`, 15 entraînements A/B/C, évaluation unique sur test | `01_donnees`, `06_experiences_ABC` |
| souhaib | B — Modèles de diffusion | calendrier de bruit, U-Net, DDPM inconditionnel, DDPM conditionnel, Classifier-Free Guidance, checkpoints, `generer()`, lots synthétiques | `02_ddpm_uncond`, `03_ddpm_cond_cfg` |
| siham | C — Qualité et intégration | `clf_filtre` et `clf_eval` gelés, filtre (confiance + quasi-copie), seuils sur validation, fidélité, diversité, mémorisation, analyse des échecs, notebook final | `04_clf_auxiliaires`, `05_filtre_qualite`, `07_evaluation_finale`, `MedSynth_final` |

Ce document est le plan du membre **yassine (A)**. Les deux autres membres ont un plan de même structure ; les sections « Contrat technique », « Planning commun » et « Coordination » sont identiques dans les trois.

### Règles non négociables

- Résolution 28 × 28 native de PathMNIST. Aucun agrandissement 28 → 64 (il n'ajoute aucune information).
- Le DDPM (inconditionnel et conditionnel), les classifieurs auxiliaires et les classifieurs A/B/C sont entraînés **uniquement sur le train réduit**. Les images retirées (`idx_retires`) ne servent à rien.
- La **validation officielle** sert à l'early stopping, aux seuils du filtre, au choix de l'échelle de guidance w et aux hyperparamètres.
- Le **test officiel** (centre clinique externe) est ouvert **une seule fois**, en semaine 4, après le gel de tous les checkpoints.
- Le classifieur qui mesure la fidélité (`clf_eval`) est **distinct** de celui du filtre (`clf_filtre`).
- Aucun chiffre n'est écrit à la main : tout résultat cité provient d'un fichier JSON ou CSV produit par un notebook versionné. Les images synthétiques ne sont pas déclarées utiles avant la mesure A/B/C.
- Les images générées sont des échantillons expérimentaux, pas des données diagnostiques validées.

### Ce qui existe déjà : la Partie 1

`MedSynth_Partie1.ipynb` (en cours chez yassine) télécharge `pathmnist.npz` officiel (Zenodo, MD5 `a8b06965200029087d5bd730944a56c1`), vérifie formes et labels, mesure le déséquilibre (ratio max/min, entropie normalisée), contrôle les doublons exacts entre partitions et construit un train réduit reproductible : graine `SEED = 42` combinée au numéro de classe, sous-ensembles emboîtés (1 % ⊂ 5 %). Elle sauvegarde `artefacts/train_reduit_indices.npz` (clés `idx_train_reduit`, `idx_retires`), `artefacts/config_jeu_reduit.json` (avec `md5_indices`), `artefacts/stats_pixels_train.json` et `artefacts/regles_partitions.json`. Le choix `CLASSES_RARES` (2 ou 3 labels) et `TAUX_RARETE` (0,01 ou 0,05) est volontairement bloqué en cellule 7 jusqu'à la lecture des effectifs réels.

## 2. Objectifs de ta partie

1. Finir la Partie 1 et prendre, avec l'équipe, une décision justifiée sur les classes rares (2 ou 3) et le taux (1 % ou 5 %).
2. Livrer les indices définitifs du train réduit et le module `data.py`, pour que personne ne recode le chargement.
3. Construire un classifieur de référence solide (ResNet-18 adapté au 28 px) et un protocole d'entraînement identique pour A, B et C.
4. Mesurer, sans biais, si les images synthétiques filtrées améliorent le F1 macro et le rappel des classes rares par rapport à A et à B.
5. Ouvrir le test une seule fois, à la fin, et livrer un tableau moyenne ± écart-type sur 3 graines.

> **Ta question à la fin du projet :** « l'écart C − A et l'écart C − B sur le rappel des classes rares dépassent-ils la variabilité entre graines ? ». Tu dois pouvoir y répondre oui, non ou « pas de conclusion », uniquement à partir des JSON.

## 3. Tâches dans l'ordre d'exécution

| # | Tâche | Statut | Début | Fin visée | Critère de fin |
| --- | --- | --- | --- | --- | --- |
| A1 | Exécuter les cellules 1 à 7 de la Partie 1 sur Kaggle, partager les sorties des cellules 5 et 7 | [INDÉPENDANTE] | S1-J1 | S1-J1 | MD5 vérifié, tableau des effectifs et simulation 1 % / 5 % partagés |
| A2 | Décision classes rares + taux en réunion, cellule 8, publication de `medsynth-artefacts` | [INDÉPENDANTE] | S1-J1 | S1-J2 | `md5_indices` identique sur les trois comptes |
| A3 | `constantes.py` et `data.py` selon le contrat | [INDÉPENDANTE] | S1-J1 | S1-J3 | `tests/test_data.py` vert |
| A4 | `classifieur.py` (ResNet-18 28 px) et `augment.py` | [INDÉPENDANTE] | S1-J2 | S1-J4 | surapprentissage d'un batch réussi |
| A5 | `metriques.py` (`evaluer`, `sauver_resultat`) | [PARALLÈLE] | S1-J3 | S1-J4 | égalité avec `sklearn.metrics` sur labels fictifs |
| A6 | Runs A, graines 0, 1, 2 | [PARALLÈLE] | S1-J4 | S2-J2 | 3 JSON `results/val/A_r0_s*.json` |
| A7 | Runs B, graines 0, 1, 2 | [PARALLÈLE] | S2-J1 | S2-J4 | 3 JSON `results/val/B_r0_s*.json` |
| A8 | Chargeur C (réel + synthétique) testé sur un faux lot | [PARALLÈLE] | S2-J1 | S2-J5 | run C d'une époque avec un faux lot au format du contrat |
| A9 | Calculer et transmettre `n_requis_par_classe` à souhaib et siham | [PARALLÈLE] | S2-J1 | S2-J2 | nombre écrit dans le registre du README |
| A10 | Runs C : 3 ratios × 3 graines sur le lot filtré de siham | [DÉPENDANTE] | S3-J1 | S3-J5 | 9 JSON `results/val/C_r*_s*.json` |
| A11 | Gel des checkpoints, évaluation unique sur test | [INTÉGRATION] | S4-J1 | S4-J1 | 15 JSON `results/test/`, `resume_ABC.csv` |
| A12 | Section A/B/C du notebook final, figures, analyse des confusions | [INTÉGRATION] | S4-J1 | S4-J3 | cellules relues par siham |

## 4. Explications techniques

### 4.1 Déséquilibre et choix des classes rares

PathMNIST est peu déséquilibré (constat de la fiche, à confirmer par le ratio max/min et l'entropie normalisée de la cellule 5). On ne peut donc pas étudier les classes rares directement : on crée une rareté contrôlée en ne gardant que 1 % ou 5 % de 2 ou 3 classes. Critères de choix, à appliquer à tes chiffres :

- partir des classes déjà les moins représentées dans le train officiel ;
- exclure les classes triviales (BACK, fond de lame quasi uniforme ; ADI souvent très typée) : l'expérience ne montrerait rien ;
- préférer des classes visuellement proches d'une autre (STR, MUS, DEB) ou d'intérêt médical (TUM, STR) ;
- taux 5 % : assez d'images pour que le DDPM apprenne la classe ; 1 % : régime extrême, risque de mémorisation maximal (à garder éventuellement comme seconde condition, grâce à l'emboîtement).

> Le choix se fait sur le **train officiel uniquement**. Ne regarde ni les performances sur test, ni celles d'un classifieur, pour choisir. Écris la justification dans la cellule Markdown qui suit la cellule 7.

### 4.2 Fuite de données : ce que tu protèges

- Le DDPM ne doit voir que le train réduit : s'il voyait 100 % d'une classe rare, ses images transmettraient au classifieur C une information que A et B n'ont pas.
- Les classifieurs auxiliaires de siham sont entraînés sur le même train réduit.
- La validation officielle sert à l'early stopping et au choix du meilleur checkpoint, jamais à l'entraînement.
- Le test n'est lu qu'à A11. `charger_split("test")` lève une erreur sinon (garde-fou du contrat).

### 4.3 Le classifieur ResNet-18 adapté au 28 px

Le ResNet-18 standard réduit une image 224 px par 32 ; sur du 28 px, le premier bloc (convolution 7 × 7 de pas 2 puis max-pooling) écraserait l'image à 7 × 7 dès l'entrée. On remplace donc la première couche par une convolution 3 × 3 de pas 1, sans max-pooling : les cartes passent par 28 → 14 → 7 → 4. Environ 11 millions de paramètres, c'est suffisant pour PathMNIST et classique dans la littérature MedMNIST.

```python
def resnet18_28px(n_classes: int = 9) -> nn.Module:
    m = torchvision.models.resnet18(weights=None, num_classes=n_classes)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m

def entrainer_classifieur(X_u8, y, X_val_u8, y_val, cfg: dict, graine: int,
                          transform=None, X_synth_u8=None, y_synth=None) -> tuple[nn.Module, dict]:
    """Même boucle pour A, B, C. Retourne le meilleur modèle (F1 macro val) et l'historique."""
```

Hyperparamètres de départ (fichier `configs/clf_ABC_v01.yaml`, identiques pour A, B, C) : AdamW, lr 1e-3, weight decay 1e-4, batch 256, 30 époques maximum, cosinus sur le taux d'apprentissage, early stopping sur le F1 macro de validation avec patience 5, entropie croisée simple (sans pondération, pour que seule la nature des données ajoutées change). Mesure la durée d'une époque sur le premier run et note-la dans le registre : elle fixe le budget GPU de A10.

### 4.4 L'augmentation classique (condition B)

En histologie, l'orientation d'un patch n'a pas de sens : symétries et rotations de 90° sont des transformations sûres. Une variation légère de couleur imite la variabilité de coloration H&E. On évite les transformations qui déforment la texture (zoom fort, cisaillement) et le recadrage aléatoire sur du 28 px.

```python
augmentation_B = T.Compose([
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    RotationMultiple90(),                                    # k ∈ {0,1,2,3}, torch.rot90
    T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
])   # appliquée sur le tenseur en [0,1] avant passage en [-1,1], à toutes les classes, à la volée
```

### 4.5 Le protocole A / B / C

| Condition | Données d'entraînement | Augmentation | Runs |
| --- | --- | --- | --- |
| A | train réduit | aucune | graines 0, 1, 2 |
| B | train réduit | `augmentation_B` à la volée | graines 0, 1, 2 |
| C (ratio r) | train réduit + r × n_réel(c) images synthétiques filtrées pour chaque classe rare c | aucune | r ∈ {1, 3, 10} × graines 0, 1, 2 |

Les images synthétiques sont prises dans l'ordre du fichier filtré (premières images par classe), ce qui rend les sous-ensembles emboîtés : les images de r = 1 sont incluses dans celles de r = 3. Pour chaque classe rare, il faut donc au moins 10 × n_réel(c) images acceptées : c'est `n_requis_par_classe` (A9).

```python
n_reel = config_jeu_reduit["effectifs_train_reduit"]          # liste de 9 entiers
n_requis = {c: 10 * n_reel[c] for c in config_jeu_reduit["classes_rares"]}
# souhaib génère n_requis[c] / (1 - taux_rejet_estime) images
# siham livre les n_requis[c] premières images acceptées
```

> Option si le temps le permet : une condition A' (entropie croisée pondérée par l'inverse des effectifs) donne une référence « rééquilibrage sans données nouvelles ». Elle n'est pas obligatoire et ne doit pas retarder C.

### 4.6 Lire les résultats sans se tromper

- Rapporter **moyenne ± écart-type sur 3 graines**, jamais le meilleur run.
- Une différence plus petite que l'écart-type entre graines n'est pas une amélioration démontrée.
- Comparer aussi C à B : si l'augmentation classique fait aussi bien, le DDPM n'apporte rien de plus pour cette tâche.
- Le test vient d'un autre centre clinique : une baisse validation → test est attendue (décalage de coloration). Elle doit être décrite, pas corrigée en regardant le test.

## 5. Cellules et modules à développer sur Kaggle

### Notebook `01_donnees.ipynb` (Partie 1, existant)

| Cellule | Contenu | État |
| --- | --- | --- |
| 1 | environnement, versions, GPU, graines, dossiers `WORK_DIR` | écrite |
| 2 | localisation ou téléchargement de `pathmnist.npz`, MD5, chargement, assertions | écrite |
| 3 | dimensions, effectifs par classe et par partition, statistiques de pixels du train | écrite |
| 4 | grille 9 × 10 d'images réelles par classe | écrite |
| 5 | déséquilibre : tableau trié, ratio max/min, entropie normalisée, graphiques | écrite |
| 6 | partitions officielles, doublons exacts par MD5, couleur moyenne par partition | écrite |
| 7 | classement des classes, simulation 1 % / 5 %, **décision** `CLASSES_RARES`, `TAUX_RARETE` | décision à prendre (A2) |
| 8 | train réduit reproductible et emboîté, sauvegarde indices + config | à exécuter après A2 |
| 9 (à ajouter) | synthèse rédigée à partir des sorties + publication du dataset Kaggle `medsynth-artefacts` | à écrire |

### Modules Python

- `medsynth/constantes.py` : `CLASSES`, `CLASSES_FR`, `CLASSES_COURT`, `N_CLASSES = 9`, `SEED = 42`, `LABEL_NUL = 9`, chemins.
- `medsynth/data.py` : `charger_split`, `vers_tenseur`, `vers_uint8`, `PathMNISTDataset`, `verifier_md5`.
- `medsynth/classifieur.py` : `resnet18_28px`, `entrainer_classifieur`, `charger_classifieur`.
- `medsynth/augment.py` : `RotationMultiple90`, `augmentation_B`.
- `medsynth/metriques.py` : `evaluer`, `sauver_resultat`, `agreger_resultats` (moyenne ± écart-type → `resume_ABC.csv`).

### Notebook `06_experiences_ABC.ipynb`

1. Clonage du code au commit noté, ajout des datasets `medsynth-artefacts`, `medsynth-synth`.
2. Chargement `train_reduit` et `val`, vérification `md5_indices`.
3. Paramètre de session `EXPERIENCES = [("A", 0, 0), …]` : une session Kaggle lance un sous-ensemble de runs (répartition sur les trois comptes en S3).
4. Boucle d'entraînement, sauvegarde `ckpt/clf_{exp}_v01_r{r}_s{g}_best.pt` et `results/val/…json`.
5. Agrégation validation, figures (F1 macro par condition, rappel des classes rares, matrices de confusion).
6. Cellule test **séparée**, désactivée par défaut (`if os.environ.get("MEDSYNTH_TEST_AUTORISE") == "1":`), exécutée une seule fois en S4-J1.

```python
def charger_split(nom, racine=ART_DIR):
    if nom == "test" and os.environ.get("MEDSYNTH_TEST_AUTORISE") != "1":
        raise PermissionError("Test officiel verrouillé jusqu'à l'évaluation finale (S4-J1).")
    cfg = json.load(open(racine / "config_jeu_reduit.json"))
    assert md5_fichier(chemin_npz()) == cfg["md5_pathmnist_npz"]
    ...
    if nom == "train_reduit":
        idx = np.load(racine / "train_reduit_indices.npz")["idx_train_reduit"]
        assert hashlib.md5(idx.astype(np.int64).tobytes()).hexdigest() == cfg["md5_indices"]
        return X_train[idx], y_train[idx]
```

## 6. Fichiers à produire et format

| Fichier | Format | Destination |
| --- | --- | --- |
| `artefacts/train_reduit_indices.npz` | `idx_train_reduit` int64 trié, `idx_retires` int64 | dataset `medsynth-artefacts` |
| `artefacts/config_jeu_reduit.json` | `seed`, `classes_rares`, `noms_classes_rares`, `taux_rarete`, `fraction_autres`, `effectifs_train_reduit` [9], `n_total`, `md5_indices`, `md5_pathmnist_npz` | Git + dataset |
| `artefacts/stats_pixels_train.json`, `regles_partitions.json` | JSON (Partie 1) | Git + dataset |
| `figures/p1_*.png` | PNG 150 dpi | Git |
| `configs/clf_ABC_v01.yaml` | hyperparamètres communs A/B/C | Git |
| `ckpt/clf_{A\|B\|C}_v01_r{r}_s{g}_best.pt` | dict du contrat (`etat_modele`, `config`, `md5_indices`, `metrique_val`, `commit_git`) | dataset `medsynth-ckpt` |
| `results/val/*.json`, `results/test/*.json` | schéma `sauver_resultat` du contrat | Git |
| `results/resume_ABC.csv` | une ligne par (condition, ratio, split) : moyenne et écart-type de F1 macro, exactitude, rappel de chaque classe rare | Git |
| `figures/p6_*.png` | barres F1 macro ± écart-type, rappel des classes rares, matrices de confusion | Git |

## 7. Tests à réaliser et résultats attendus

| Test | Comment | Résultat attendu |
| --- | --- | --- |
| Intégrité des données | cellule 2 sur les trois comptes | même MD5 `a8b0…56c1` ; formes (N,28,28,3) uint8 ; labels 0-8 |
| Reproductibilité du train réduit | cellule 8 exécutée deux fois et sur trois comptes | même `md5_indices` partout |
| Pas de fuite | `np.intersect1d(idx_train_reduit, idx_retires)` | tableau vide ; union = tous les indices du train |
| Emboîtement | construire à 1 % et à 5 % | les indices à 1 % sont inclus dans ceux à 5 % |
| Aller-retour de format | `vers_uint8(vers_tenseur(X)) == X` | égalité exacte |
| Verrou du test | `charger_split("test")` sans variable | `PermissionError` |
| Métriques | `evaluer` contre `sklearn.metrics.f1_score(average="macro")`, `recall_score(average=None)` | écart < 1e-9 |
| Capacité du modèle | surapprendre 256 images, 100 itérations | exactitude d'entraînement 100 % |
| Déterminisme | deux runs A de même graine, 2 époques | même F1 val (à 1e-6 près ; sinon noter la non-déterminisme cuDNN) |
| Chargeur C | faux lot (images réelles de val copiées, labels de classes rares) au format du contrat | effectifs par classe = n_réel + r × n_réel |

> Le faux lot du test « Chargeur C » sert uniquement à vérifier le code. Il ne doit jamais produire un résultat rapporté (les images de validation ne vont jamais dans l'entraînement réel).

## 8. Métriques à calculer

- **F1 macro** (métrique principale) : moyenne non pondérée des F1 par classe ; une classe rare pèse autant qu'une classe fréquente.
- **Rappel par classe**, en particulier des classes rares : proportion des vraies images de la classe correctement retrouvées.
- **F1 par classe** et **matrice de confusion** 9 × 9 : pour voir vers quelles classes les rares sont confondues.
- **Exactitude** : rapportée pour information seulement.
- **Agrégation** : moyenne et écart-type sur 3 graines par condition et par ratio ; différence C − A et C − B avec l'écart-type des différences par graine.
- **Écart validation → test** par condition, pour discuter du changement de centre.

```text
# results/test/C_r3_s1.json (exemple de structure ; aucune valeur n'est à inventer)
{"experience": "C", "ratio_synth": 3, "graine": 1, "split": "test",
 "f1_macro": ..., "exactitude": ..., "rappel_par_classe": [...9], "f1_par_classe": [...9],
 "matrice_confusion": [[...]], "checkpoint": "ckpt/clf_C_v01_r3_s1_best.pt",
 "lot_synth": "synth/synth_filtre_ddpm_cond_v01_w<w>_s0.npz", "md5_indices": "...",
 "commit_git": "...", "date": "2027-01-04"}
```

## 9. Ce que tu peux commencer immédiatement

- A1, A2 : finir la Partie 1 et préparer la décision (rien ne t'en empêche).
- A3 : `data.py` et `constantes.py` à partir des cellules 1, 2 et 8 existantes.
- A4, A5 : ResNet-18 28 px, augmentation, métriques et leurs tests.
- A6 : runs A dès que les indices définitifs existent (ils viennent de toi).
- A7, A8 : runs B et chargeur C testé sur un faux lot.
- Rédaction des cellules Markdown de la Partie 1 et du protocole A/B/C dans le notebook final.

## 10. Tes dépendances envers souhaib (B) et siham (C)

| Tâche | Responsable externe | Livrable attendu | Statut | Ce que tu fais pendant l'attente |
| --- | --- | --- | --- | --- |
| A10 runs C | siham (C), qui dépend elle-même de souhaib (B) | `synth/synth_filtre_ddpm_cond_v01_w<w>_s0.npz` + `.json` avec au moins `n_requis_par_classe` images acceptées par classe rare ; levée prévue S3-J1 | [DÉPENDANTE] | A7, A8, figures A/B, rédaction ; tester A10 sur le premier vrai lot de S2-J5 (checkpoint intermédiaire) |
| Choix du lot (w) | souhaib + siham | valeur de w retenue et nom du lot dans le registre | [DÉPENDANTE] | rien de bloquant : le chargeur lit le nom du lot dans le YAML |
| A9 `n_requis_par_classe` | toi → souhaib, siham | nombre par classe rare dans le README | [PARALLÈLE] | — |
| A11 test unique | les trois (gel des checkpoints) | tous les `*_best.pt` dans `medsynth-ckpt`, accord écrit des trois | [INTÉGRATION] | préparer le script d'évaluation sur validation pour qu'il ne change que le split |
| `clf_eval` de siham | siham utilise ton `classifieur.py` | rien à recevoir ; tu dois livrer A4 à S1-J4 | [PARALLÈLE] | — |
| Si le filtre est en retard | siham | — | [DÉPENDANTE] | lancer C-brut sur le lot non filtré de souhaib (nom `C-brut` dans les JSON) |

**Qui attend quoi de toi**, et quand la dépendance est levée :

| Qui attend | Livrable | Format | Levée |
| --- | --- | --- | --- |
| souhaib | indices définitifs du train réduit | `train_reduit_indices.npz` + `config_jeu_reduit.json` dans `medsynth-artefacts`, MD5 annoncé | S1-J2 (sinon jeu provisoire `[7, 8]` à 5 % marqué `PROVISOIRE`) |
| souhaib, siham | `data.py` | signatures exactes du contrat, `tests/test_data.py` vert | S1-J3 |
| siham | `classifieur.py` | `resnet18_28px`, `entrainer_classifieur` | S1-J4 (en attendant, siham utilise `torchvision.models.resnet18` adapté) |
| souhaib, siham | `n_requis_par_classe` | ligne du README | S2-J2 |
| siham | résultats A/B/C | JSON du contrat + `resume_ABC.csv` | validation S3-J5, test S4-J1 |

## 11. Ton planning personnel

| Semaine | Objectifs | Livrables | Point de contrôle |
| --- | --- | --- | --- |
| S1 | A1 à A5, premiers runs A | indices définitifs, `data.py`, `classifieur.py`, `augment.py`, `metriques.py` | J2 : `md5_indices` partagé ; J5 : intégration à blanc |
| S2 | A6, A7, A8, A9 | 6 JSON validation A/B, chargeur C testé | J5 : run C court sur le premier vrai lot |
| S3 | A10 sur trois comptes | 9 JSON validation C, tableau validation | J5 : gel des checkpoints |
| S4 | A11, A12 | 15 JSON test, `resume_ABC.csv`, section du notebook | J1 test ; J4 répétition |

## 12. Contrat technique commun v1.0

Ce contrat est identique dans les trois plans. Il est validé par les trois membres le premier jour (S1-J1), copié dans `CONTRAT.md` et tagué `contrat-v1.0` dans Git. Toute modification passe par une pull request approuvée par les deux autres membres et un nouveau numéro de version (v1.1, v1.2…).

### Images, labels, partitions

| Élément | Convention |
| --- | --- |
| Images stockées (disque, échanges) | `np.uint8`, forme `(N, 28, 28, 3)`, RGB, canaux en dernier, valeurs 0 à 255 (format du `.npz` officiel) |
| Images dans les modèles (DDPM et classifieurs) | `torch.float32`, forme `(B, 3, 28, 28)`, valeurs dans [-1, 1] : `x = u8 / 127.5 - 1` |
| Retour en image | `u8 = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)` puis permutation vers `(N, 28, 28, 3)` |
| Statistiques de pixels | `stats_pixels_train.json` (train officiel) : comparaisons de couleur uniquement, pas de seconde normalisation |
| Labels | `np.int64`, forme `(N,)`, valeurs 0 à 8, noms dans `constantes.CLASSES` et `CLASSES_COURT` (ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM). Le label 9 est la classe « nulle » de la guidance, interne au DDPM |
| Partitions | `train_reduit` (indices de `train_reduit_indices.npz`), `val` et `test` officiels intacts. `idx_retires` n'est jamais chargé |
| Intégrité | chaque notebook vérifie `md5_pathmnist_npz` et `md5_indices` de `config_jeu_reduit.json` au chargement (assertion bloquante) |
| Graines | données : `SEED = 42` ; A/B/C : 0, 1, 2 ; `clf_filtre` : 100 ; `clf_eval` : 200 ; génération : graine écrite dans les métadonnées du lot |
| Accès au test | `charger_split("test")` lève une erreur sauf si la variable d'environnement `MEDSYNTH_TEST_AUTORISE=1` (positionnée une seule fois, S4-J1) |

### Interfaces Python

**Données** — `medsynth/data.py` (responsable : yassine).

```python
def charger_split(nom: Literal["train_reduit", "val", "test"],
                  racine: Path = ART_DIR) -> tuple[np.ndarray, np.ndarray]:
    """(X uint8 (N,28,28,3), y int64 (N,)). Vérifie les MD5. Refuse 'test' sans autorisation."""

def vers_tenseur(X_u8: np.ndarray) -> torch.Tensor:   # (N,28,28,3) u8 -> (N,3,28,28) f32 [-1,1]
def vers_uint8(x: torch.Tensor) -> np.ndarray:        # inverse exact

class PathMNISTDataset(torch.utils.data.Dataset):
    def __init__(self, X_u8: np.ndarray, y: np.ndarray, transform=None): ...
    def __getitem__(self, i) -> tuple[torch.Tensor, int]: ...   # (x f32 [-1,1] (3,28,28), y)
```

**Génération conditionnelle** — `medsynth/diffusion.py` (responsable : souhaib).

```python
@torch.no_grad()
def generer(modele: UNet, planning: PlanningBruit, classes: Sequence[int], n_par_classe: int,
            w: float = 0.0, n_pas: int = 1000, seed: int = 0, batch: int = 500,
            device: str = "cuda") -> tuple[np.ndarray, np.ndarray]:
    """(images uint8 (N,28,28,3), labels int64 (N,)), N = len(classes) * n_par_classe.
    Guidance : eps = (1 + w) * eps(x_t, t, c) - w * eps(x_t, t, nul) ; w = 0 : conditionnel pur."""

def charger_generateur(chemin_ckpt: str, device="cuda") -> tuple[UNet, PlanningBruit]:
    """Recharge les poids EMA et le planning à partir d'un checkpoint du contrat."""
```

**Filtre de qualité** — `medsynth/filtre.py` (responsable : siham).

```python
@dataclass
class SeuilsFiltre:
    confiance: dict[int, float]   # par classe, fixé sur validation
    distance: dict[int, float]    # par classe, quantile des distances val -> train réduit
    version: str = "filtre_v01"

class BanqueVoisins:
    def __init__(self, X_train_reduit_u8: np.ndarray, y_train_reduit: np.ndarray,
                 device: str = "cuda"): ...
    def plus_proche(self, X_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(distance L2 float32 (N,), indice dans le train réduit int64 (N,))"""

def filtrer(images_u8: np.ndarray, labels_demandes: np.ndarray, clf_filtre: nn.Module,
            banque: BanqueVoisins, seuils: SeuilsFiltre) -> pd.DataFrame:
    """Une ligne par image : idx, label_demande, label_predit, confiance, dist_ppv,
    idx_ppv_train, accepte (bool), motif ('ok' | 'confiance' | 'quasi_copie' | 'les_deux')."""
```

**Métriques** — `medsynth/metriques.py` (responsable : yassine).

```python
def evaluer(modele: nn.Module, X_u8: np.ndarray, y: np.ndarray, batch=1024) -> dict:
    """{'f1_macro', 'exactitude', 'rappel_par_classe' [9], 'f1_par_classe' [9],
        'matrice_confusion' 9x9}"""

def sauver_resultat(res: dict, experience: str, ratio: int, graine: int, split: str,
                    **meta) -> Path:
    """Écrit results/{split}/{experience}_r{ratio}_s{graine}.json"""
```

### Fichiers échangés

| Fichier | Producteur | Contenu | Consommateurs |
| --- | --- | --- | --- |
| `artefacts/train_reduit_indices.npz` + `config_jeu_reduit.json` | yassine | `idx_train_reduit`, `idx_retires` (int64) ; classes rares, taux, effectifs, `md5_indices` | souhaib, siham |
| `ckpt/{modele}_vNN_ep{EEE}.pt`, `_best.pt` | chaque propriétaire | dict : `modele`, `version`, `epoque`, `pas`, `etat_modele`, `etat_ema`, `etat_optim`, `config`, `md5_indices`, `metrique_val`, `commit_git` | tous |
| `synth/synth_{modele}_vNN_w{w}_s{graine}.npz` + `.json` | souhaib | `images` uint8 (N,28,28,3), `labels` int64 (N,) ; JSON : `checkpoint`, `w`, `n_pas`, `seed`, `n_par_classe`, `classes`, `md5_indices`, `date`, `duree_s` | siham |
| `synth/filtre_{lot}.csv` | siham | une ligne par image (colonnes de `filtrer()`) | siham, notebook final |
| `synth/synth_filtre_{lot}.npz` + `.json` | siham | images acceptées seulement, mêmes clés ; JSON : seuils, taux de rejet par classe | yassine |
| `configs/filtre_vNN.yaml` | siham | seuils par classe et leur justification (quantile, précision visée) | tous |
| `results/{val\|test}/{exp}_r{ratio}_s{graine}.json` | yassine | `experience`, `ratio_synth`, `graine`, `split`, métriques, `checkpoint`, `lot_synth`, `md5_indices` | siham |
| `results/qualite_{lot}.csv` | siham | fidélité, diversité, distance de Fréchet, distances au plus proche voisin, par classe | souhaib, notebook final |

`ratio_synth` = nombre d'images synthétiques ajoutées par classe rare, divisé par le nombre d'images réelles gardées pour cette classe. Valeurs prévues : 1, 3 et 10 (0 pour A et B).

### Dépôt, artefacts et nommage

```text
medsynth/               (dépôt GitHub privé)
├── README.md           registre des livrables : qui, quoi, version, MD5, date
├── CONTRAT.md          ce contrat, versionné
├── configs/            ddpm_uncond_v01.yaml, ddpm_cond_v01.yaml, clf_ABC_v01.yaml, filtre_v01.yaml
├── medsynth/           constantes.py, data.py, classifieur.py, augment.py, metriques.py (yassine)
│                       diffusion.py, unet.py                                          (souhaib)
│                       filtre.py, qualite.py, viz.py                                  (siham)
│                       io.py : sauver/charger checkpoint et lot                       (commun)
├── notebooks/          01_donnees … 07_evaluation_finale, MedSynth_final
├── tests/              test_data.py, test_diffusion.py, test_filtre.py, test_metriques.py
├── results/            JSON et CSV (petits, versionnés)
└── figures/            PNG finales
```

- **Dans Git :** code, YAML, `CONTRAT.md`, notebooks sans sorties lourdes, `results/`, figures finales, `config_jeu_reduit.json`.
- **Hors Git (`.gitignore` : `*.pt`, `*.npz`, `data/`, `ckpt/`, `synth/`) :** `pathmnist.npz`, checkpoints, lots synthétiques, `train_reduit_indices.npz`. Ils vivent dans trois datasets Kaggle privés partagés entre les trois comptes : `medsynth-artefacts` (yassine), `medsynth-ckpt` et `medsynth-synth` (souhaib et siham). Chaque notebook les ajoute via *Add Input*.
- **Version de modèle `vNN` :** incrémentée à chaque changement de configuration ; configuration dans `configs/{modele}_vNN.yaml`.
- **Checkpoints :** `{modele}_vNN_ep{EEE}.pt` toutes les 10 époques, `{modele}_vNN_best.pt` pour le meilleur sur validation. Modèles : `ddpm_uncond`, `ddpm_cond`, `clf_filtre`, `clf_eval`, `clf_A`, `clf_B`, `clf_C` (A/B/C : `clf_C_v01_r3_s1_best.pt`).
- **Versions de dataset Kaggle :** message = fichier ajouté + hash du commit Git.
- **Branches :** `main` protégée, une branche par membre (`yassine/…`, `souhaib/…`, `siham/…`), fusion par pull request relue par un autre membre, `pytest -q tests/` vert avant fusion.

Dans un notebook Kaggle (Internet activé, jeton GitHub rangé dans *Add-ons > Secrets*) :

```python
from kaggle_secrets import UserSecretsClient
jeton = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone -q https://{jeton}@github.com/<compte>/medsynth.git /kaggle/working/medsynth_code
!cd /kaggle/working/medsynth_code && git checkout <commit>   # commit noté dans le README
import sys; sys.path.insert(0, "/kaggle/working/medsynth_code")
from medsynth.data import charger_split
```

## 13. Planning commun sur quatre semaines

Règle : tests rapides d'abord, entraînements longs ensuite. Aucun run de plus d'une heure avant que les tests rapides du module concerné soient verts. Dates proposées : S1 du 14 au 20 décembre, S2 du 21 au 27, S3 du 28 décembre au 3 janvier, S4 du 4 au 10 janvier. Les vacances tombent en S2 et S3 : décaler les semaines d'un bloc ne change pas l'ordre des dépendances.

| Semaine | Objectif | yassine (A) | souhaib (B) | siham (C) | Synchronisation |
| --- | --- | --- | --- | --- | --- |
| S1 | Contrat gelé, code testé, train réduit définitif | Partie 1 finie, décision classes rares (J2), `data.py`, ResNet-18, augmentation, premiers runs A | `diffusion.py`, `unet.py`, tests rapides, run court inconditionnel (J3) | `filtre.py` testé sur faux synthétiques, `clf_filtre` et `clf_eval` (J3-J5) | J1 contrat v1.0 · J2 même `md5_indices` chez les trois · J5 intégration à blanc (I1) |
| S2 | Générateur conditionnel entraîné, seuils calibrés | A et B (3 graines), `metriques.py`, pipeline C testé sur faux lot | DDPM inconditionnel complet ; DDPM conditionnel long (2-3 sessions) ; premiers lots w = 0 | seuils sur validation, `filtre_v01.yaml`, mesures sur checkpoints intermédiaires | J1 grilles inconditionnelles · J5 checkpoint conditionnel livré, premier vrai lot (I2) |
| S3 | Lot synthétique final, expériences C | 9 runs C, tableau A/B/C sur validation | balayage w ∈ {0 ; 0,5 ; 1 ; 2 ; 3 ; 5}, lot final, schéma d'architecture | fidélité/diversité par w, choix de w, filtrage du lot final (J1), analyse des échecs, squelette du notebook final | J1 w choisi, lot filtré livré (I3) · J5 tableau validation complet, gel des checkpoints |
| S4 | Test unique, notebook, soutenance | évaluation unique sur test (J1), moyenne ± écart-type | grilles finales, relecture des parties 2 à 4 | intégration, notebook exécuté de haut en bas, figures finales | J1 test (I4) · J2 notebook complet · J4 répétition · J5 livraison |

**Chemin critique.** Décision des classes rares (yassine, S1-J2) → DDPM conditionnel entraîné (souhaib, fin S2) → balayage de w et choix (souhaib + siham, S3-J1) → filtrage du lot final (siham, S3-J1) → runs C (yassine, S3) → test unique (S4-J1) → notebook final. Un jour de retard sur un de ces maillons décale la livraison d'un jour. Les runs A et B, les classifieurs auxiliaires et le code du filtre n'y sont pas.

## 14. Coordination et gestion des blocages

- Chaque soir avant 21 h, message de trois lignes dans le groupe : **Terminé** (avec le nom du fichier livré), **En cours**, **Bloqué par** (qui, quel livrable).
- Deux réunions de 30 minutes par semaine (lundi et jeudi) : registre des livrables, dépendances de la semaine, décisions sur les blocages.
- Toute dépendance a une ligne dans le registre du README : livrable, responsable, date promise, format, statut.
- Modification d'interface = pull request sur `CONTRAT.md`, approuvée par les deux autres, annoncée dans le groupe. Jamais de changement silencieux.
- Chaque module est testé seul (`tests/`) avant d'être intégré ; intégration progressive en quatre jalons I1 à I4.
- **Règle des 24 heures :** un livrable du chemin critique en retard de plus de 24 h déclenche une décision à la réunion suivante (version provisoire, version simplifiée ou réaffectation).
- Un entraînement long n'arrête personne : il tourne en arrière-plan (*Save Version > Save & Run All*), son responsable avance sur ses tests, figures ou sa partie du notebook.

| Situation | Réponse immédiate | Pendant ce temps |
| --- | --- | --- |
| Indices du train réduit en retard | jeu provisoire `[7, 8]` à 5 % marqué `PROVISOIRE` (pas une recommandation de classes) | souhaib et siham font leurs tests ; seuls les runs longs attendent |
| DDPM conditionnel en retard | travail sur le dernier checkpoint intermédiaire | souhaib réduit le U-Net ou répartit l'entraînement sur un autre compte |
| CFG ne fonctionne pas | amélioration de secours prévue par la fiche : pondération des classes rares dans le DDPM | siham compare w = 0 et pondération |
| Filtre en retard | yassine lance C-brut (lot non filtré) | C-filtré devient une comparaison supplémentaire |
| Runs C trop longs | 2 graines pour le ratio le moins prometteur, écrit dans le rapport | les trois comptes lancent chacun 3 runs |
| Membre absent plusieurs jours | réaffectation de sa tâche critique au membre le moins chargé sur le chemin critique | le membre absent reprend une tâche hors chemin critique |

## 15. Checklist de validation

- [ ] Sorties des cellules 5 et 7 partagées et décision des classes rares justifiée par écrit
- [ ] `md5_indices` identique sur les trois comptes, annoncé dans le README
- [ ] `tests/test_data.py` et `tests/test_metriques.py` verts
- [ ] Aucun indice de `idx_retires` dans un entraînement (assertion dans `charger_split`)
- [ ] Hyperparamètres A/B/C identiques, dans un seul YAML
- [ ] 3 graines par condition et par ratio, aucun run écarté sans justification écrite
- [ ] Chaque JSON contient `checkpoint`, `lot_synth`, `md5_indices`, `commit_git`
- [ ] Test ouvert une seule fois, date et commit notés
- [ ] `resume_ABC.csv` avec moyenne ± écart-type, effectif synthétique par classe indiqué
- [ ] Analyse écrite : C vs A, C vs B, écart validation → test, confusions des classes rares
- [ ] Tu sais expliquer `generer()` (souhaib) et `filtrer()` (siham) en deux phrases chacun

## 16. Ta contribution à la soutenance

**Bloc 1 (≈ 6 minutes) :** question de recherche, PathMNIST (NCT-CRC-HE, 9 tissus, H&E, 28 px) et test externe d'un autre centre, déséquilibre mesuré, création des classes rares et taux choisi, train réduit emboîté, règles anti-fuite. **Dans le bloc 3 (≈ 3 minutes) :** tableau A/B/C sur test, rappel des classes rares, conclusion chiffrée sur l'utilité réelle des images.

**Interfaces à savoir expliquer :** ce que reçoivent souhaib (indices, `data.py`) et siham (indices, classifieur), le format des JSON de résultats, le verrou du test.

**Questions que tu dois maîtriser :**

- Comment avez-vous montré que PathMNIST est peu déséquilibré ? Pourquoi ces classes et ce taux ? Pourquoi pas BACK ?
- Pourquoi le F1 macro plutôt que l'exactitude ?
- Comment garantissez-vous que le DDPM et les trois classifieurs partent des mêmes images réelles ?
- Pourquoi l'augmentation classique (B) est-elle une comparaison indispensable ?
- L'écart C − A dépasse-t-il l'écart-type entre graines ? Pourquoi les performances baissent-elles sur le test ?
- Question hors de ton bloc : pourquoi le classifieur de fidélité est-il distinct de celui du filtre ?
