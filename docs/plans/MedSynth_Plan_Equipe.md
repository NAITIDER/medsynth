# MedSynth — Plan de travail de l'équipe

11 décembre 2026

## 1. Vue globale du projet

Le projet tient en une chaîne de sept étapes, partagée en trois responsabilités : yassine possède les données et les classifieurs de l'expérience A/B/C, souhaib possède le générateur (DDPM, conditionnement, guidance), siham possède la qualité (classifieurs auxiliaires gelés, filtre, fidélité, diversité) et l'intégration du notebook final. Le seul vrai goulot est le DDPM conditionnel entraîné : tout le reste peut avancer sur données fictives jusqu'à ce qu'il soit livré.

**Question de recherche (reprise de la Partie 1).** Des images produites par un DDPM conditionnel, puis filtrées, améliorent-elles le F1 macro et le rappel des classes rendues rares de PathMNIST, sans recopier le train ?

**Ce qui existe déjà.** La Partie 1 du notebook (`MedSynth_Partie1.ipynb`, en cours chez yassine) charge `pathmnist.npz` officiel avec contrôle MD5, analyse le déséquilibre, contrôle les doublons entre partitions et construit un train réduit reproductible et emboîté. Elle produit `artefacts/train_reduit_indices.npz` et `artefacts/config_jeu_reduit.json` (avec `md5_indices`). Le choix des classes rares (2 ou 3 classes, taux 1 % ou 5 %) est volontairement bloqué en cellule 7 jusqu'à la lecture des effectifs réels.

**Règles non négociables, valables pour les trois membres.**

- Résolution 28 × 28 native. Aucun agrandissement 28 → 64.
- Le DDPM (inconditionnel et conditionnel), le classifieur auxiliaire du filtre et les classifieurs A/B/C sont entraînés **uniquement sur le train réduit**. Les images retirées (`idx_retires`) ne servent à rien d'autre.
- La validation officielle sert à l'early stopping, aux seuils du filtre, à l'échelle de guidance et aux hyperparamètres.
- Le test officiel (centre clinique externe) est ouvert une seule fois, en semaine 4, par siham, pour le tableau final.
- Le classifieur qui mesure la fidélité est distinct de celui du filtre (exigence de la fiche).

**Les sept étapes et leur propriétaire.**

1. Données, déséquilibre, train réduit : yassine.
2. DDPM inconditionnel de référence : souhaib.
3. DDPM conditionnel par embedding de classe : souhaib.
4. Classifier-Free Guidance, balayage de l'échelle w : souhaib (génération) et siham (mesure fidélité/diversité).
5. Classifieurs auxiliaires gelés et filtre de qualité : siham.
6. Expériences A (réel réduit), B (+ augmentation classique), C (+ synthétique filtré), 3 graines, plusieurs ratios : yassine.
7. Évaluation finale sur test, analyse des échecs, notebook final : siham intègre, les trois rédigent leur partie.

**Équilibre de charge.** souhaib porte la partie la plus risquée techniquement (DDPM). Pour compenser, la mesure de l'effet de la guidance et toute l'évaluation des images sont chez siham, et le pipeline d'entraînement des classifieurs (le plus gourmand en GPU, 3 graines × plusieurs ratios) est chez yassine. Chacun a environ un tiers des heures GPU et un tiers du code testé.

## 2. Répartition détaillée des trois membres

Chaque membre possède un module, un notebook et des livrables nommés ; aucun n'est chargé seulement du rapport ou des diapositives.

### Membre yassine (A) — Données, classifieurs, expériences A/B/C

- **Responsabilité.** Le train réduit et ses indices, le module commun `data.py`, le classifieur ResNet-18 partagé, l'augmentation classique, les 15 entraînements A/B/C et l'évaluation finale sur test.
- **Tâches.** (1) Finir la Partie 1 et figer `CLASSES_RARES`, `TAUX_RARETE` \[INDÉPENDANTE\]. (2) Écrire `data.py` selon le contrat \[INDÉPENDANTE\]. (3) Écrire `classifieur.py` (ResNet-18 adapté au 28 px) et `augment.py` \[INDÉPENDANTE\]. (4) Entraîner A et B, 3 graines \[PARALLÈLE\]. (5) Écrire `metriques.py` et le chargeur « réel + synthétique » \[PARALLÈLE\]. (6) Entraîner C, 3 graines × 3 ratios \[DÉPENDANTE de siham\]. (7) Évaluer les 15 modèles gelés sur test, une seule fois \[INTÉGRATION\].
- **Fichiers.** `01_donnees.ipynb`, `06_experiences_ABC.ipynb`, `medsynth/data.py`, `classifieur.py`, `augment.py`, `metriques.py`, `artefacts/train_reduit_indices.npz`, `artefacts/config_jeu_reduit.json`, `results/val/*.json`, `results/test/*.json`, `results/resume_ABC.csv`.
- **Connaissances.** Déséquilibre et F1 macro, échantillonnage stratifié et emboîté, fuite de données, ResNet et BatchNorm, augmentations valides en histologie (rotations 90°, symétries, faible variation de couleur), comparaison sur plusieurs graines (moyenne ± écart-type).
- **Tests.** Même `md5_indices` sur les trois comptes Kaggle ; aucun indice de `idx_retires` dans le train réduit ; `metriques.py` contre `sklearn.metrics` sur des labels fictifs ; surapprentissage d'un batch de 256 images (exactitude 100 %) ; deux runs de même graine donnent le même F1 val.
- **Transmet.** Indices du train réduit (à souhaib et siham), `data.py` et `classifieur.py` (à siham), tableau A/B/C val puis test (à siham pour le notebook final).
- **Terminé quand.** Les 15 JSON test existent, `resume_ABC.csv` donne moyenne ± écart-type par condition, et chaque run est relié à son checkpoint et au fichier synthétique utilisé.
- **Dépendances.** Attend de siham le lot synthétique filtré pour C. Attend de souhaib rien de direct.
- **Sans attendre.** Tout sauf C : Partie 1, `data.py`, classifieur, A, B, et le pipeline C testé sur un faux lot synthétique.

### Membre souhaib (B) — Modèles de diffusion

- **Responsabilité.** Calendrier de bruit, U-Net, DDPM inconditionnel, DDPM conditionnel avec Classifier-Free Guidance, checkpoints et génération des lots synthétiques.
- **Tâches.** (1) `diffusion.py` : calendrier β, `q_sample`, perte, `p_sample` \[INDÉPENDANTE\]. (2) `unet.py` avec embedding de temps et de classe \[INDÉPENDANTE\]. (3) Tests rapides sur un sous-ensemble provisoire \[INDÉPENDANTE\]. (4) DDPM inconditionnel de référence sur le train réduit \[DÉPENDANTE de yassine\]. (5) DDPM conditionnel avec abandon de label p = 0,1 \[DÉPENDANTE de yassine\]. (6) `generer()` avec échelle w, lots pour w ∈ {0 ; 0,5 ; 1 ; 2 ; 3 ; 5} \[PARALLÈLE\]. (7) Lot final à l'échelle w choisie avec siham \[INTÉGRATION\].
- **Fichiers.** `02_ddpm_uncond.ipynb`, `03_ddpm_cond_cfg.ipynb`, `medsynth/diffusion.py`, `unet.py`, `configs/ddpm_*.yaml`, `ckpt/ddpm_*.pt`, `synth/synth_*.npz` et leur `.json`, schéma d'architecture annoté.
- **Connaissances.** Processus avant et sa forme fermée, prédiction du bruit ε, perte simplifiée de Ho et al., échantillonnage ancestral, calendriers linéaire et cosinus, EMA des poids, Classifier-Free Guidance et compromis fidélité/diversité.
- **Tests.** Formes et dtypes ; ᾱ\_t décroissant de ≈ 1 à ≈ 0 ; surapprentissage d'un batch de 64 images ; échantillonnage avec T réduit sans NaN ; même graine donne les mêmes images ; deux labels différents avec le même bruit donnent deux images différentes ; un checkpoint rechargé reproduit les mêmes sorties.
- **Transmet.** `generer()` et ses checkpoints (à siham), lots synthétiques avec métadonnées (à siham), grilles par classe et par w (au notebook final).
- **Terminé quand.** DDPM inconditionnel et conditionnel entraînés sur le train réduit, balayage de w livré, lot final généré avec le nombre d'images demandé par classe et sa configuration reproductible.
- **Dépendances.** Attend de yassine les indices définitifs du train réduit pour les entraînements longs. Attend de siham les mesures qui fixent w.
- **Sans attendre.** Tout le code et tous les tests rapides, sur un train réduit provisoire.

### Membre siham (C) — Qualité, évaluation des images, intégration

- **Responsabilité.** Deux classifieurs auxiliaires gelés et distincts (`clf_filtre`, `clf_eval`), filtre de confiance et de quasi-copie, seuils fixés sur validation, fidélité, diversité, mémorisation, analyse des échecs et notebook final.
- **Tâches.** (1) `filtre.py` et son interface \[INDÉPENDANTE\]. (2) Tests du filtre sur faux synthétiques : images de validation et copies bruitées du train \[INDÉPENDANTE\]. (3) Entraîner `clf_filtre` (CNN simple) et `clf_eval` (ResNet-18, autre graine) sur le train réduit \[DÉPENDANTE de yassine\]. (4) Calibrer les seuils sur validation \[PARALLÈLE\]. (5) Mesurer fidélité et diversité pour chaque w \[DÉPENDANTE de souhaib\]. (6) Filtrer le lot final, taux de rejet par classe \[DÉPENDANTE de souhaib\]. (7) Assembler le notebook final \[INTÉGRATION\].
- **Fichiers.** `04_clf_auxiliaires.ipynb`, `05_filtre_qualite.ipynb`, `07_evaluation_finale.ipynb`, `MedSynth_final.ipynb`, `medsynth/filtre.py`, `viz.py`, `configs/filtre_v*.yaml`, `ckpt/clf_filtre_*.pt`, `ckpt/clf_eval_*.pt`, `synth/filtre_*.csv`, `synth/synth_filtre_*.npz`.
- **Connaissances.** Calibration et confiance softmax, plus proche voisin en pixels et en features, quantiles et choix d'un seuil sans le test, fidélité de classe, diversité intra-classe, distance de Fréchet sur des features, mémorisation des modèles génératifs.
- **Tests.** Copies exactes et légèrement bruitées du train rejetées à 100 % ; images de validation bien classées acceptées ; labels volontairement faux rejetés par la confiance ; taux de rejet calculé deux fois identique ; seuils relus depuis le YAML sans recalcul.
- **Transmet.** `clf_filtre` gelé et seuils (au pipeline), lot filtré (à yassine), tableau fidélité/diversité par w (à souhaib), notebook final (à tous).
- **Terminé quand.** Seuils écrits dans `configs/filtre_v*.yaml` avec leur justification sur validation, lot filtré livré avec taux de rejet par classe, grilles acceptés/rejetés et plus proches voisins, notebook final exécutable de haut en bas.
- **Dépendances.** Attend de yassine les indices du train réduit (classifieurs auxiliaires, banque de voisins). Attend de souhaib les lots synthétiques.
- **Sans attendre.** Le filtre complet, ses tests et ses visualisations sur faux synthétiques, la structure du notebook final.

## 3. Tableau complet des dépendances

Trois livrables seulement bloquent réellement quelqu'un : les indices du train réduit (S1-J2), le checkpoint du DDPM conditionnel (fin S2) et le lot synthétique filtré (milieu S3). Tout le reste se développe en parallèle sur données provisoires. S1 commence le lundi 14 décembre ; « J2 » = deuxième jour de la semaine.

| Tâche | Responsable | Peut commencer quand ? | Dépend de | Livrable attendu | Qui attend ce livrable ? | Travail parallèle possible |
| --- | --- | --- | --- | --- | --- | --- |
| T0. Contrat technique v1.0 (section 5) | les trois | S1-J1 | rien | `CONTRAT.md` relu et validé par les trois | tous | aucun code d'interface avant validation, le reste oui |
| T1. Chargement PathMNIST + MD5 | yassine | immédiatement | rien | cellule 2 exécutée, MD5 vérifié | tous | — |
| T2. Décision classes rares + train réduit | yassine | S1-J1 | T1, sortie des cellules 5 et 7 | `train_reduit_indices.npz`, `config_jeu_reduit.json` avec `md5_indices` (S1-J2) | souhaib (runs longs), siham (classifieurs auxiliaires, banque de voisins) | souhaib et siham utilisent un jeu provisoire `[7, 8]` à 5 % marqué `provisoire` |
| T3. `data.py` commun | yassine | S1-J1 | T0 | `charger_split()`, `vers_tenseur()`, `vers_uint8()` | souhaib, siham | les autres codent contre les signatures du contrat |
| T4. Classifieur ResNet-18 + augmentation | yassine | S1-J1 | T3 | `classifieur.py`, `augment.py` | siham (`clf_eval`), yassine (A/B/C) | siham démarre avec `torchvision.models.resnet18` adapté |
| T5. Expériences A et B, 3 graines | yassine | S1-J4 | T2, T4 | 6 JSON `results/val/` | siham (tableau final) | — |
| T6. Calendrier de bruit, U-Net, `diffusion.py` | souhaib | immédiatement | rien | modules testés (tests rapides) | souhaib | — |
| T7. DDPM inconditionnel de référence | souhaib | S1-J3 | T2, T6 | `ckpt/ddpm_uncond_v01_ep*.pt` + grille | siham (comparaison de fidélité) | tests rapides sur jeu provisoire |
| T8. DDPM conditionnel (embedding + abandon de label) | souhaib | S1-J4 (run long S2) | T2, T6 | `ckpt/ddpm_cond_v01_best.pt` + `generer()` | siham, puis yassine | souhaib prépare le balayage de w pendant l'entraînement |
| T9. Filtre de qualité (code) | siham | immédiatement | T0 | `filtre.py` testé sur faux synthétiques | yassine (indirect) | — |
| T10. `clf_filtre` et `clf_eval` gelés | siham | S1-J3 | T2 (T4 souhaité) | `ckpt/clf_filtre_v01.pt`, `ckpt/clf_eval_v01.pt` | siham (filtre, fidélité) | tests du filtre sur faux synthétiques |
| T11. Calibration des seuils sur validation | siham | S2-J1 | T10 | `configs/filtre_v01.yaml` | siham (T13) | — |
| T12. Guidance : balayage de w | souhaib génère, siham mesure | S2-J5 | T8, T10 | lots `synth_*_w*.npz` + tableau fidélité/diversité par w | souhaib (choix de w), yassine | yassine finit B, siham finit les visualisations |
| T13. Génération et filtrage du lot final | souhaib puis siham | S3-J1 | T11, T12 | `synth/synth_filtre_ddpm_cond_v01_wX.npz` + `filtre_*.csv` | yassine (C) | yassine valide le pipeline C sur faux lot |
| T14. Expériences C, 3 graines × 3 ratios | yassine | S3-J2 | T13 | 9 JSON `results/val/` | siham | si retard filtre : variante C-brut (lot non filtré) |
| T15. Évaluation unique sur test | yassine (exécution), siham (contrôle) | S4-J1 | T5, T14, gel des checkpoints | 15 JSON `results/test/`, `resume_ABC.csv` | siham (notebook) | — |
| T16. Fidélité, diversité, mémorisation, échecs | siham | S3-J1 | T13 | figures + tableaux `results/qualite_*.csv` | notebook final | — |
| T17. Intégration notebook final | siham | S3-J4 (squelette dès S1) | T15, T16 | `MedSynth_final.ipynb` exécutable | tous (soutenance) | squelette et figures provisoires dès S1 |

## 4. Planning sur quatre semaines

Le planning suit la règle « tests rapides d'abord, entraînements longs ensuite » : aucun run de plus d'une heure avant que les tests rapides du module concerné soient verts. Dates proposées : S1 du 14 au 20 décembre, S2 du 21 au 27, S3 du 28 décembre au 3 janvier, S4 du 4 au 10 janvier. Les vacances tombent en S2 et S3 : décaler les semaines d'un bloc ne change pas l'ordre des dépendances.

| Semaine | Objectif | yassine | souhaib | siham | Point de contrôle commun |
| --- | --- | --- | --- | --- | --- |
| S1 | Contrat gelé, code testé, train réduit définitif | Partie 1 finie, décision classes rares (J2), `data.py`, ResNet-18, augmentation, premiers runs A | `diffusion.py`, `unet.py`, tests rapides, run court inconditionnel (J3) | `filtre.py`, tests sur faux synthétiques, entraînement `clf_filtre` et `clf_eval` (J3-J5) | J1 : contrat v1.0 validé. J2 : `md5_indices` identique chez les trois. J5 : démonstration des tests rapides |
| S2 | Générateur conditionnel entraîné, seuils calibrés | A et B, 3 graines ; pipeline C sur faux lot ; `metriques.py` | DDPM inconditionnel complet ; DDPM conditionnel run long (2 à 3 sessions Kaggle) ; premiers lots w = 0 | seuils sur validation, `configs/filtre_v01.yaml`, premières mesures sur checkpoints intermédiaires | J1 : grilles du DDPM inconditionnel. J5 : checkpoint conditionnel « meilleur » livré |
| S3 | Lot synthétique final, expériences C | runs C (9), tableau A/B/C sur validation | balayage w ∈ {0 ; 0,5 ; 1 ; 2 ; 3 ; 5}, lot final, schéma d'architecture | fidélité/diversité par w, choix de w avec souhaib, filtrage du lot final (J1), analyse des échecs, squelette du notebook final | J1 : w choisi et lot filtré livré. J5 : tableau A/B/C validation complet, gel de tous les checkpoints |
| S4 | Test unique, notebook, soutenance | évaluation unique sur test (J1), résumé moyenne ± écart-type | grilles finales, relecture des parties 2 à 4 | intégration, notebook exécuté de haut en bas, figures finales | J2 : notebook complet. J4 : répétition chronométrée. J5 : livraison |

**Chemin critique.** Décision des classes rares (yassine, S1-J2) → DDPM conditionnel entraîné (souhaib, fin S2) → balayage de w et choix (souhaib + siham, S3-J1) → filtrage du lot final (siham, S3-J1) → runs C (yassine, S3) → test unique (S4-J1) → notebook final. Un jour de retard sur l'un de ces maillons décale la livraison d'un jour. Les runs A et B, les classifieurs auxiliaires et le code du filtre n'y sont pas.

**Risques et solutions de secours.**

| Risque | Probabilité | Effet | Solution de secours |
| --- | --- | --- | --- |
| Décision des classes rares retardée | moyenne | bloque tous les runs longs | règle : sans décision à S1-J2, on retient les deux classes non triviales les moins représentées à 5 % |
| DDPM conditionnel trop lent sur T4 | moyenne | décale S3 | U-Net réduit (64 → 32 canaux de base), EMA, reprise depuis checkpoint, entraînement réparti sur deux comptes Kaggle |
| Images floues ou classe ignorée | moyenne | lot inutilisable | vérifier les tests de conditionnement, allonger l'entraînement, guidance w > 1 |
| CFG instable | faible | pas d'amélioration (C) | amélioration de secours prévue par la fiche : pondération des classes rares (suréchantillonnage) dans l'entraînement du DDPM |
| Filtre trop sévère (> 80 % de rejet sur une classe rare) | moyenne | trop peu d'images | seuils par classe, générer davantage, analyser et rapporter ce taux comme un résultat |
| Quota GPU Kaggle épuisé | moyenne | retard global | répartir les runs sur les trois comptes ; quota hebdomadaire à vérifier dans les paramètres Kaggle de chaque compte |
| Fuite de données découverte tard | faible | résultats invalides | `md5_indices` vérifié au chargement par chaque notebook, assertion bloquante |

## 5. Architecture et interfaces communes

Le contrat v1.0 ci-dessous est validé par les trois membres le premier jour, puis copié dans `CONTRAT.md` ; il reprend exactement les conventions de la Partie 1.

| Élément | Convention |
| --- | --- |
| Images stockées (disque, échanges) | `np.uint8`, forme `(N, 28, 28, 3)`, RGB, canaux en dernier, valeurs 0 à 255 (format du `.npz` officiel) |
| Images dans les modèles (DDPM et classifieurs) | `torch.float32`, forme `(B, 3, 28, 28)`, valeurs dans \[-1, 1\] : `x = u8 / 127.5 - 1` |
| Retour en image | `u8 = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)`, puis permutation en `(N, 28, 28, 3)` |
| Statistiques de pixels | `artefacts/stats_pixels_train.json` (train officiel) : comparaisons de couleur uniquement, pas de normalisation supplémentaire |
| Labels | `np.int64`, forme `(N,)`, 0 à 8, noms dans `constantes.CLASSES` et `CLASSES_COURT` de la Partie 1. Le label 9 est réservé à la classe « nulle » de la guidance, interne au DDPM |
| Partitions | `train_reduit` (indices de `train_reduit_indices.npz`), `val` et `test` officiels intacts. `idx_retires` n'est jamais chargé |
| Contrôle d'intégrité | chaque notebook vérifie `md5_pathmnist_npz` et `md5_indices` de `config_jeu_reduit.json` au chargement |
| Graines | `SEED = 42` pour les données ; graines des classifieurs A/B/C : 0, 1, 2 ; `clf_filtre` : 100 ; `clf_eval` : 200 ; génération : graine écrite dans les métadonnées |

**Données (`medsynth/data.py`, yassine).**

```python
def charger_split(nom: Literal["train_reduit", "val", "test"],
                  racine: Path = ART_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Retourne (X uint8 (N,28,28,3), y int64 (N,)). Vérifie les MD5. 'test' lève une
    erreur sauf si MEDSYNTH_TEST_AUTORISE=1 (positionné uniquement en S4)."""

def vers_tenseur(X_u8: np.ndarray) -> torch.Tensor: ...      # (N,28,28,3) u8 -> (N,3,28,28) f32 [-1,1]
def vers_uint8(x: torch.Tensor) -> np.ndarray: ...           # inverse
class PathMNISTDataset(torch.utils.data.Dataset):
    def __init__(self, X_u8, y, transform=None): ...           # renvoie (x f32 [-1,1], y int64)
```

**Génération conditionnelle (`medsynth/diffusion.py`, souhaib).**

```python
@torch.no_grad()
def generer(modele: UNet, planning: PlanningBruit, classes: Sequence[int], n_par_classe: int,
            w: float = 0.0, n_pas: int = 1000, seed: int = 0, batch: int = 500,
            device: str = "cuda") -> tuple[np.ndarray, np.ndarray]:
    """Retourne (images uint8 (N,28,28,3), labels int64 (N,)), N = len(classes) * n_par_classe.
    Guidance : eps = (1 + w) * eps(x, t, c) - w * eps(x, t, nul). w = 0 : conditionnel pur."""
```

**Images synthétiques.** Fichier `synth/synth_{modele}_{version}_w{w}_s{seed}.npz` avec les clés `images` (uint8, `(N,28,28,3)`) et `labels` (int64, `(N,)`). À côté, un `.json` de même nom : `checkpoint`, `w`, `n_pas`, `seed`, `n_par_classe`, `classes`, `md5_indices`, `date`, `duree_s`.

**Checkpoints.** `ckpt/{modele}_{version}_ep{epoque:03d}.pt` et `ckpt/{modele}_{version}_best.pt`, dictionnaire `torch.save` :

```python
{"modele": "ddpm_cond", "version": "v01", "epoque": 80, "pas": 56000,
 "etat_modele": ..., "etat_ema": ..., "etat_optim": ..., "config": {...},   # copie du YAML
 "md5_indices": "...", "metrique_val": {"perte": 0.031}, "commit_git": "a1b2c3d"}
```

**Filtre de qualité (`medsynth/filtre.py`, siham).**

```python
@dataclass
class SeuilsFiltre:
    confiance: dict[int, float]     # par classe, fixé sur validation
    distance: dict[int, float]      # par classe, quantile des distances val -> train réduit

def filtrer(images_u8: np.ndarray, labels_demandes: np.ndarray, clf_filtre: nn.Module,
            banque: BanqueVoisins, seuils: SeuilsFiltre) -> pd.DataFrame:
    """Une ligne par image : idx, label_demande, label_predit, confiance, dist_ppv,
    idx_ppv_train, accepte (bool), motif ('ok' | 'confiance' | 'quasi_copie' | 'les_deux')."""
```

Sorties : `synth/filtre_{nom_lot}.csv` (toutes les lignes) et `synth/synth_filtre_{nom_lot}.npz` (images acceptées seulement, mêmes clés que le lot brut).

**Résultats et métriques (`medsynth/metriques.py`, yassine).** Un JSON par run : `results/{split}/{experience}_r{ratio}_s{graine}.json`.

```python
{"experience": "C", "ratio_synth": 3, "graine": 1, "split": "val",
 "f1_macro": ..., "exactitude": ..., "rappel_par_classe": [9 valeurs], "f1_par_classe": [9 valeurs],
 "matrice_confusion": [[...]], "checkpoint": "ckpt/clf_C_v01_r3_s1_best.pt",
 "lot_synth": "synth/synth_filtre_ddpm_cond_v01_w2_s0.npz", "md5_indices": "..."}
```

`ratio_synth` = nombre d'images synthétiques ajoutées par classe rare, divisé par le nombre d'images réelles gardées pour cette classe (valeurs prévues 1, 3, 10 ; 0 pour A et B).

## 6. Structure du dépôt

Le code vit dans un dépôt GitHub privé ; les artefacts lourds vivent dans trois datasets Kaggle privés partagés entre les trois comptes. Chaque notebook Kaggle clone le dépôt au commit voulu et ajoute les datasets en entrée.

```text
medsynth/
├── README.md                  registre des livrables (qui, quoi, version, date)
├── CONTRAT.md                 section 5, versionné (v1.0, v1.1…)
├── requirements.txt           versions relevées en cellule 1
├── configs/                   ddpm_uncond_v01.yaml, ddpm_cond_v01.yaml, clf_ABC_v01.yaml, filtre_v01.yaml
├── medsynth/                  package Python importé par tous les notebooks
│   ├── constantes.py          CLASSES, CLASSES_COURT, N_CLASSES, SEED (copiés de la Partie 1)
│   ├── data.py                yassine
│   ├── classifieur.py         yassine (ResNet-18 28 px) ; CNN simple de siham
│   ├── augment.py             yassine
│   ├── metriques.py           yassine
│   ├── diffusion.py           souhaib (planning de bruit, perte, échantillonnage, generer)
│   ├── unet.py                souhaib
│   ├── filtre.py              siham (BanqueVoisins, SeuilsFiltre, filtrer)
│   ├── qualite.py             siham (fidélité, diversité, distance de Fréchet sur features)
│   ├── viz.py                 siham (grilles par classe, voisins, acceptés/rejetés)
│   └── io.py                  commun (sauver/charger checkpoint et lot synthétique)
├── notebooks/                 01_donnees, 02_ddpm_uncond, 03_ddpm_cond_cfg, 04_clf_auxiliaires,
│                              05_filtre_qualite, 06_experiences_ABC, 07_evaluation_finale, MedSynth_final
├── tests/                     test_data.py, test_diffusion.py, test_filtre.py, test_metriques.py
├── results/                   JSON et CSV de métriques (petits, versionnés)
└── figures/                   PNG finales du rapport (versionnées)
```

| Versionné dans Git | Hors Git (dataset Kaggle) | Dataset Kaggle |
| --- | --- | --- |
| code, configs YAML, `CONTRAT.md`, notebooks sans sorties lourdes, `results/*.json`, `results/*.csv`, figures finales, `config_jeu_reduit.json` | `pathmnist.npz` (≈ 200 Mo), `ckpt/*.pt`, `synth/*.npz`, `train_reduit_indices.npz` | `medsynth-artefacts` (yassine), `medsynth-ckpt` (souhaib et siham), `medsynth-synth` (souhaib et siham) |

Le `.gitignore` contient `*.pt`, `*.npz`, `data/`, `ckpt/`, `synth/`. Le MD5 de chaque fichier lourd est écrit dans le registre du README pour vérifier qu'on utilise la bonne version.

**Règles de nommage.**

- Version de modèle `vNN` : on l'incrémente à chaque changement de configuration (architecture, calendrier, données). La configuration est `configs/{modele}_vNN.yaml`.
- Checkpoint : `{modele}_vNN_ep{EEE}.pt` toutes les 10 époques, `{modele}_vNN_best.pt` pour le meilleur sur validation. Modèles : `ddpm_uncond`, `ddpm_cond`, `clf_filtre`, `clf_eval`, `clf_A`, `clf_B`, `clf_C`.
- Classifieurs A/B/C : `clf_{A|B|C}_vNN_r{ratio}_s{graine}_best.pt`.
- Lot synthétique : `synth_{modele}_vNN_w{w}_s{graine}.npz`, lot filtré préfixé `synth_filtre_`.
- Version d'un dataset Kaggle : message de version = nom du fichier ajouté + hash du commit Git.
- Branches Git : `main` protégée, une branche par membre (`yassine/…`, `souhaib/…`, `siham/…`), fusion par pull request relue par un autre membre. Tag `contrat-v1.0` au gel du contrat.

## 7. Stratégie d'intégration

L'intégration se fait en quatre jalons progressifs, chacun vérifié par un test qui tourne en moins de 5 minutes ; on n'attend jamais la fin d'un entraînement long pour intégrer.

1. **I1, S1-J5 : intégration « à blanc ».** Un notebook `00_integration.ipynb` enchaîne `charger_split("train_reduit")` → `generer()` d'un U-Net non entraîné (T = 50, 2 images par classe) → `filtrer()` avec `clf_filtre` non entraîné → ajout au chargeur C → 1 époque de ResNet-18 → JSON de métriques. Les images sont du bruit, mais chaque format est vérifié. Critère : le notebook tourne sans modifier le code d'aucun module.
2. **I2, S2-J5 : premier vrai lot.** Checkpoint conditionnel intermédiaire, 200 images par classe à w = 0, filtrage réel avec seuils calibrés, un run C court. Critère : taux de rejet par classe affiché, run C terminé.
3. **I3, S3-J1 : lot final.** w choisi, lot complet filtré, 9 runs C lancés sur les trois comptes.
4. **I4, S4-J1 : gel et test.** Tous les `*_best.pt` sont figés dans `medsynth-ckpt` ; `MEDSYNTH_TEST_AUTORISE=1` est positionné une seule fois, l'évaluation produit `results/test/`, puis `MedSynth_final.ipynb` relit uniquement des fichiers.

**Règles.**

- Le notebook final ne réentraîne rien : il charge checkpoints, lots et JSON, et recalcule figures et tableaux. Il doit tourner de haut en bas en moins d'une heure.
- Toute fonction du contrat a un test dans `tests/` ; `pytest -q tests/` passe avant chaque fusion dans `main`.
- Un module livré en avance avec une version provisoire porte `PROVISOIRE = True` ; `charger_split` affiche un avertissement si les indices sont provisoires.

## 8. Gestion des retards et des blocages

Un blocage annoncé le jour même coûte une demi-journée ; un blocage découvert au point de contrôle coûte une semaine. D'où un protocole court et quotidien.

**Rituel.**

- Chaque soir avant 21 h, message de trois lignes dans le groupe : *Terminé* (avec le nom du fichier livré), *En cours*, *Bloqué par* (qui, quel livrable).
- Deux réunions de 30 minutes par semaine, lundi et jeudi : registre des livrables du README, dépendances de la semaine, décision sur les blocages.
- Toute dépendance a une ligne dans le registre : livrable, responsable, date promise, format, statut.
- Une modification du contrat passe par une pull request sur `CONTRAT.md` approuvée par les deux autres, avec numéro de version (v1.1) et message dans le groupe. Pas de changement d'interface silencieux.
- Chaque résultat cité vient d'un JSON produit par un notebook versionné ; aucun chiffre recopié à la main.

**Règle des 24 heures.** Si un livrable du chemin critique a plus de 24 heures de retard, la réunion suivante choisit l'une des réponses ci-dessous ; on n'attend pas sans rien faire.

| Situation | Réponse immédiate | Qui fait quoi pendant ce temps |
| --- | --- | --- |
| Indices du train réduit en retard | jeu provisoire `[7, 8]` à 5 %, marqué `PROVISOIRE` | souhaib et siham font leurs tests ; seuls les runs longs attendent |
| DDPM conditionnel en retard | siham et yassine travaillent sur le dernier checkpoint intermédiaire | souhaib peut réduire le U-Net ou répartir l'entraînement sur le compte de yassine |
| CFG ne fonctionne pas | amélioration de secours : pondération des classes rares dans le DDPM | siham compare w = 0 et pondération ; la fiche accepte les deux |
| Filtre en retard | yassine lance C-brut (lot non filtré) | le filtre arrive ensuite et C-filtré devient une comparaison supplémentaire |
| Runs C trop longs | 2 graines au lieu de 3 pour le ratio le moins prometteur, à écrire dans le rapport | les trois comptes lancent chacun 3 runs |
| Membre indisponible plusieurs jours | réaffectation de la tâche à celui qui a le moins de charge sur le chemin critique cette semaine | le membre absent reprend une tâche hors chemin critique à son retour |

**Un entraînement long n'arrête personne.** Pendant qu'un run tourne (session Kaggle en arrière-plan avec « Save & Run All »), son responsable écrit les tests, les visualisations ou sa partie du notebook final, et ses coéquipiers continuent sur leurs données provisoires.

## 9. Répartition de la soutenance

La soutenance dure environ 20 minutes, en trois blocs de 6 à 7 minutes, chacun présenté par son responsable technique ; la conclusion est partagée et chaque membre doit pouvoir répondre sur les deux autres blocs.

| Bloc | Orateur | Contenu | Interface à expliquer |
| --- | --- | --- | --- |
| 1. Problème, données, protocole (≈ 6 min) | yassine | question de recherche, PathMNIST et test externe, déséquilibre mesuré, création des classes rares, train réduit embôité, règles anti-fuite | ce que reçoivent souhaib (indices) et siham (indices, classifieur) |
| 2. Générateur (≈ 7 min) | souhaib | processus avant et arrière, perte, calendrier et nombre de pas justifiés, U-Net annoté, embedding de classe, CFG, grilles par classe et par w | `generer()` et format des lots |
| 3. Qualité et utilité (≈ 7 min) | siham puis yassine | filtre (confiance + quasi-copie), seuils sur validation, taux de rejet, fidélité, diversité, plus proches voisins ; puis yassine : tableau A/B/C sur test, rappel des classes rares | `filtrer()`, format des JSON de métriques |
| Conclusion (≈ 1 min) | les trois | utilité réelle des images, limites (28 px, test externe, données non diagnostiques), suite possible | — |

**Questions probables du professeur.**

*DDPM.*

- Pourquoi prédire le bruit ε plutôt que l'image x₀ ? Que devient la perte variationnelle avec cette paramétrisation ?
- Pourquoi T = 1000 ? Que se passe-t-il avec 100 pas ? Calendrier linéaire ou cosinus à 28 px ?
- À quoi sert l'EMA des poids ? Comment avez-vous su que l'entraînement était suffisant ?
- Pourquoi un U-Net et pas un réseau convolutif simple ? Où injectez-vous le temps ?

*Conditionnement et guidance.*

- Où et comment l'embedding de classe est-il injecté ? Pourquoi l'additionner à l'embedding de temps ?
- Expliquez la formule de la CFG. Pourquoi faut-il abandonner le label pendant l'entraînement ? Quelle valeur de p ?
- Que montre votre balayage de w sur le compromis fidélité/diversité ? Sur quelle partition avez-vous choisi w ?

*Déséquilibre.*

- PathMNIST est peu déséquilibré : comment l'avez-vous montré, et pourquoi créer une rareté artificielle ?
- Pourquoi ces classes rares et ce taux ? Pourquoi pas le fond de lame ?
- Pourquoi le F1 macro et pas l'exactitude ?

*Fuite de données.*

- Sur quelles images le DDPM a-t-il été entraîné ? Que se passerait-il s'il avait vu le train complet ?
- Comment garantissez-vous que les trois membres utilisaient le même train réduit ?
- Le test a-t-il servi à quoi que ce soit avant la fin ? Comment le prouvez-vous ?

*Filtrage.*

- Pourquoi le classifieur de fidélité doit-il être distinct de celui du filtre ?
- Comment le seuil de quasi-copie a-t-il été fixé sans le test ? En pixels ou en features, et pourquoi ?
- Votre filtre rejette davantage sur les classes rares : est-ce un biais du classifieur auxiliaire, lui-même entraîné sur peu d'exemples ?

*Métriques et conclusions.*

- L'écart entre A et C dépasse-t-il l'écart-type entre graines ?
- C fait-il mieux que B, ou l'augmentation classique suffit-elle ?
- Pourquoi les performances baissent-elles entre validation et test ?
- Vos images synthétiques sont-elles utilisables en clinique ? (Réponse attendue : non, elles ne sont pas des données diagnostiques validées.)

## 10. Checklist finale de livraison

La livraison est prête quand chaque case ci-dessous est cochée et que le notebook final tourne de haut en bas sur un compte Kaggle qui ne l'a jamais exécuté.

- [ ] `md5_pathmnist_npz` et `md5_indices` identiques dans tous les JSON et checkpoints
- [ ] Choix des classes rares et du taux justifié par les sorties des cellules 5 et 7
- [ ] Schéma d'architecture annoté du U-Net conditionnel
- [ ] Configurations YAML de tous les modèles livrés, avec le commit Git correspondant
- [ ] Grilles d'images réelles et synthétiques par classe (DDPM inconditionnel, conditionnel, plusieurs w)
- [ ] Grilles des plus proches voisins réels, en particulier pour les classes rares
- [ ] Exemples rejetés par le filtre, par motif, et taux de rejet par classe
- [ ] Seuils du filtre et w choisis sur validation, avec la courbe ou le tableau qui le justifie
- [ ] Tableau de fidélité (`clf_eval`, distinct de `clf_filtre`) et de diversité intra-classe
- [ ] Tableau A/B/C sur test : F1 macro et rappel par classe, moyenne ± écart-type sur 3 graines, effectif synthétique par classe indiqué
- [ ] Preuve que le test n'a été ouvert qu'une fois (date et commit de `results/test/`)
- [ ] Exemples d'échec commentés (images synthétiques ratées, confusions du classifieur)
- [ ] Conclusion sur l'utilité réelle des images, appuyée uniquement sur les chiffres obtenus
- [ ] Avertissement : images expérimentales, non diagnostiques ; résolution annoncée 28 px
- [ ] Tests `pytest -q tests/` verts sur le commit livré
- [ ] Répétition chronométrée faite ; chaque membre a répondu à deux questions hors de son bloc
