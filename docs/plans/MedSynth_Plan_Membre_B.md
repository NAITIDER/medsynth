# MedSynth — Plan de travail du membre B

**Membre souhaib · Modèles de diffusion et génération d'images**

Génération conditionnelle de patches histologiques par diffusion (DDPM, U-Net, PathMNIST). Version 1.0 du 11 décembre 2026 — contrat technique commun v1.0.

> Tu construis le générateur du projet : calendrier de bruit, U-Net, DDPM inconditionnel de référence, DDPM conditionnel par embedding de classe et Classifier-Free Guidance. Tu es sur le chemin critique : ton checkpoint conditionnel et tes lots synthétiques alimentent le filtre de siham, puis l'expérience C de yassine. Tout ton code se teste sans attendre personne ; seuls les entraînements longs attendent les indices définitifs du train réduit (S1-J2).

| Livrable principal | Destinataire | Échéance |
| --- | --- | --- |
| `medsynth/diffusion.py`, `medsynth/unet.py` testés | siham, yassine | S1-J5 |
| `ckpt/ddpm_uncond_v01_best.pt` + grille | siham, notebook final | S2-J1 |
| `ckpt/ddpm_cond_v01_best.pt` + `generer()` | siham | S2-J5 |
| lots `synth_ddpm_cond_v01_w{w}_s0.npz` (balayage de w) | siham | S2-J5 à S3-J1 |
| lot final + schéma d'architecture annoté | siham, puis yassine | S3-J1 / S3-J3 |

## 1. L'équipe et le projet en une page

Le projet est une chaîne de sept étapes partagée en trois responsabilités. Le seul vrai goulot est le DDPM conditionnel entraîné : tout le reste peut avancer sur des données provisoires jusqu'à sa livraison.

**Question de recherche.** Des images produites par un DDPM conditionnel, puis filtrées, améliorent-elles le F1 macro et le rappel des classes rendues rares de PathMNIST, sans recopier les images d'entraînement ?

| Membre | Rôle (lettre) | Possède | Notebooks |
| --- | --- | --- | --- |
| yassine | A — Données et classification | train réduit et ses indices, `data.py`, ResNet-18 commun, augmentation classique, `metriques.py`, 15 entraînements A/B/C, évaluation unique sur test | `01_donnees`, `06_experiences_ABC` |
| souhaib | B — Modèles de diffusion | calendrier de bruit, U-Net, DDPM inconditionnel, DDPM conditionnel, Classifier-Free Guidance, checkpoints, `generer()`, lots synthétiques | `02_ddpm_uncond`, `03_ddpm_cond_cfg` |
| siham | C — Qualité et intégration | `clf_filtre` et `clf_eval` gelés, filtre (confiance + quasi-copie), seuils sur validation, fidélité, diversité, mémorisation, analyse des échecs, notebook final | `04_clf_auxiliaires`, `05_filtre_qualite`, `07_evaluation_finale`, `MedSynth_final` |

Ce document est le plan du membre **souhaib (B)**. Les deux autres membres ont un plan de même structure ; les sections « Contrat technique », « Planning commun » et « Coordination » sont identiques dans les trois.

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

1. Implémenter un DDPM correct et testé (processus avant, perte de prédiction du bruit, échantillonnage ancestral).
2. Entraîner un DDPM **inconditionnel** de référence sur le train réduit (exigence A de la fiche).
3. Entraîner un DDPM **conditionnel** dont l'embedding de classe est injecté dans les blocs du U-Net (exigence B).
4. Réaliser l'amélioration obligatoire (exigence C) : **Classifier-Free Guidance**, avec un balayage de l'échelle w pour étudier le compromis fidélité/diversité. Secours : pondération des classes rares.
5. Générer et livrer les lots synthétiques au format du contrat, avec des métadonnées qui permettent de tout reproduire.
6. Justifier devant le professeur le calendrier de bruit, le nombre de pas et l'architecture.

## 3. Bases théoriques du DDPM

### 3.1 Processus avant (bruitage)

On fixe T pas et une suite de variances β₁ < … < β_T. Chaque pas ajoute un peu de bruit gaussien :

```python
q(x_t | x_{t-1}) = N( sqrt(1 - β_t) · x_{t-1} ,  β_t · I )
α_t = 1 - β_t        ᾱ_t = α_1 · α_2 · … · α_t
```

Propriété clé : on peut bruiter directement x₀ jusqu'au pas t, sans passer par les pas intermédiaires. C'est ce qui rend l'entraînement rapide : on tire un t au hasard par image.

```python
q(x_t | x_0) = N( sqrt(ᾱ_t) · x_0 ,  (1 - ᾱ_t) · I )
x_t = sqrt(ᾱ_t) · x_0 + sqrt(1 - ᾱ_t) · ε ,   ε ~ N(0, I)
```

Quand ᾱ_T ≈ 0, x_T est presque un bruit pur indépendant de x₀ : c'est le point de départ de la génération.

### 3.2 Fonction de perte : prédire le bruit

Le réseau ε_θ(x_t, t, c) reçoit l'image bruitée, le pas t et (cas conditionnel) la classe c, et prédit le bruit ε qui a été ajouté. Ho et al. (2020) montrent que la borne variationnelle se réduit, à des poids près, à une erreur quadratique sur ε ; ils utilisent la version non pondérée, plus stable :

```python
L_simple = E_{x_0, c, t ~ U{1..T}, ε} [ || ε - ε_θ( sqrt(ᾱ_t) x_0 + sqrt(1 - ᾱ_t) ε , t , c ) ||² ]
```

Pourquoi ε plutôt que x₀ : la cible a toujours la même échelle (variance 1) quel que soit t, ce qui facilite l'apprentissage, et c'est la paramétrisation de référence de la fiche (« perte de prédiction du bruit »).

### 3.3 Échantillonnage ancestral

```python
x_T ~ N(0, I)
pour t = T, …, 1 :
    z ~ N(0, I) si t > 1, sinon z = 0
    x_{t-1} = 1/sqrt(α_t) · ( x_t - β_t / sqrt(1 - ᾱ_t) · ε_θ(x_t, t, c) ) + σ_t · z
    avec σ_t² = β_t   (ou β̃_t = β_t · (1 - ᾱ_{t-1}) / (1 - ᾱ_t) ; les deux sont valables)
retourner clamp(x_0, -1, 1)
```

### 3.4 Calendrier de bruit et nombre de pas : choix à justifier

| Choix | Valeur proposée | Justification | Alternative testée si le temps le permet |
| --- | --- | --- | --- |
| Nombre de pas T | 1000 | valeur de Ho et al. ; avec le calendrier linéaire, ᾱ_T est de l'ordre de 4·10⁻⁵, x_T est donc pratiquement du bruit pur | génération en 100 à 250 pas (sous-échantillonnage DDIM) pour accélérer les gros lots |
| Calendrier | linéaire, β de 1e-4 à 0,02 | référence documentée, utilisée sur CIFAR-10 en 32 px, résolution proche de la nôtre | cosinus (Nichol et Dhariwal, 2021), qui détruit l'information plus progressivement ; à comparer sur les grilles et sur la fidélité mesurée par siham |
| σ_t | σ_t² = β_t | choix simple de Ho et al. | β̃_t |

> Affiche la courbe de ᾱ_t et une grille d'une même image bruitée à t = 0, 100, 250, 500, 750, 1000 : c'est la figure qui justifie le calendrier à l'oral.

## 4. Architecture U-Net et conditionnement

### 4.1 U-Net pour du 28 × 28

Le U-Net prédit un tenseur de même taille que son entrée. Son encodeur réduit la résolution pour capter le contexte global (texture du tissu), son décodeur la remonte, et les connexions de saut transmettent les détails fins. 28 se divise deux fois par 2 : trois niveaux 28 → 14 → 7, sans rembourrage.

| Niveau | Résolution | Canaux | Blocs | Attention |
| --- | --- | --- | --- | --- |
| entrée | 28 × 28 | 3 → 64 | convolution 3 × 3 | non |
| encodeur 1 | 28 × 28 | 64 | 2 ResBlocks, puis sous-échantillonnage (convolution pas 2) | non |
| encodeur 2 | 14 × 14 | 128 | 2 ResBlocks, puis sous-échantillonnage | non |
| encodeur 3 | 7 × 7 | 128 | 2 ResBlocks | oui (self-attention, 4 têtes) |
| milieu | 7 × 7 | 128 | ResBlock, attention, ResBlock | oui |
| décodeur 3 à 1 | 7 → 14 → 28 | 128, 128, 64 | concaténation du saut, 2 ResBlocks, sur-échantillonnage (plus proche voisin + convolution) | oui à 7 × 7 |
| sortie | 28 × 28 | 64 → 3 | GroupNorm, SiLU, convolution 3 × 3 initialisée à zéro | non |

ResBlock : GroupNorm(8) → SiLU → convolution 3 × 3 → ajout de l'embedding projeté → GroupNorm → SiLU → dropout 0,1 → convolution 3 × 3, plus le raccourci. Compte les paramètres avec `sum(p.numel() for p in unet.parameters())` et note-le dans la configuration ; réduis `canaux_base` à 32 si l'entraînement est trop lent.

### 4.2 Embedding du temps et de la classe

```python
class UNet(nn.Module):
    def __init__(self, canaux_base=64, mult=(1, 2, 2), n_res=2, attn_res=(7,),
                 n_classes: int | None = 9, dim_emb=256, dropout=0.1): ...
        # n_classes=None -> DDPM inconditionnel ; sinon nn.Embedding(n_classes + 1, dim_emb)
        # l'indice n_classes (= 9) est la classe « nulle » de la guidance
    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None):
        emb = self.mlp_temps(embedding_sinusoidal(t, 64))          # (B, dim_emb)
        if self.emb_classe is not None:
            emb = emb + self.emb_classe(y)                          # addition, puis injection
        ...                                                         # dans CHAQUE ResBlock
```

Dans chaque ResBlock, `emb` passe par SiLU et une couche linéaire vers le nombre de canaux du bloc, puis s'ajoute comme un biais par canal à la carte de features. C'est « l'embedding de classes injecté dans les blocs » demandé par la fiche : la classe agit à toutes les résolutions, pas seulement à l'entrée. Variante possible (à mentionner, pas obligatoire) : modulation échelle + décalage, comme FiLM / AdaGN.

### 4.3 Classifier-Free Guidance (amélioration retenue)

On entraîne **un seul** réseau à la fois conditionnel et inconditionnel : avec une probabilité p = 0,1, le label de l'exemple est remplacé par la classe nulle (9). À la génération, on combine les deux prédictions :

```python
ε̂ = (1 + w) · ε_θ(x_t, t, c) - w · ε_θ(x_t, t, ∅)
w = 0 : conditionnel pur
w > 0 : on pousse vers ce qui distingue la classe c (plus fidèle, moins divers)
```

Implémentation : on double le batch (`x` répété, labels `[c, ∅]`), un seul passage avant, puis on sépare. Coût : deux fois plus de calcul par pas de génération, aucun coût en entraînement.

> **Secours prévu par la fiche :** si la guidance ne donne rien d'exploitable, l'amélioration devient la pondération des classes rares : sur-échantillonnage des classes rares dans le DataLoader du DDPM (`WeightedRandomSampler`), et comparaison avec le modèle non pondéré. Décision à prendre au plus tard S3-J1.

## 5. Implémentation

### 5.1 Module `diffusion.py`

```python
@dataclass
class PlanningBruit:
    T: int; betas: torch.Tensor; alphas: torch.Tensor; alphas_barre: torch.Tensor
    @classmethod
    def lineaire(cls, T=1000, beta_debut=1e-4, beta_fin=0.02) -> "PlanningBruit": ...
    @classmethod
    def cosinus(cls, T=1000, s=0.008) -> "PlanningBruit": ...

def q_sample(x0, t, planning, bruit=None) -> torch.Tensor: ...     # forme fermée
def perte_ddpm(modele, x0, y, planning, p_nul=0.1) -> torch.Tensor:
    t = torch.randint(0, planning.T, (x0.shape[0],), device=x0.device)
    eps = torch.randn_like(x0)
    if y is not None and p_nul > 0:
        y = torch.where(torch.rand_like(y, dtype=torch.float) < p_nul, LABEL_NUL, y)
    return F.mse_loss(modele(q_sample(x0, t, planning, eps), t, y), eps)

@torch.no_grad()
def p_sample(modele, x_t, t, y, planning, w=0.0) -> torch.Tensor: ...   # un pas inverse
# generer(...) et charger_generateur(...) : signatures du contrat (section 10)
```

### 5.2 DDPM inconditionnel (`02_ddpm_uncond.ipynb`)

1. Clonage du code, chargement `charger_split("train_reduit")`, vérification `md5_indices`.
2. `UNet(n_classes=None)`, `PlanningBruit.lineaire()`, configuration `configs/ddpm_uncond_v01.yaml`.
3. Boucle d'entraînement (5.4), checkpoints toutes les 5 000 itérations et en fin de session.
4. Grille de 100 échantillons (graine 0), courbe de perte entraînement et validation.
5. Livrable : `ckpt/ddpm_uncond_v01_best.pt`, `figures/p2_grille_uncond.png`.

Rôle dans le projet : référence de qualité visuelle et base de comparaison. Il ne produit pas de labels, donc il ne sert pas à l'expérience C ; siham compare sa distance de Fréchet à celle du modèle conditionnel.

### 5.3 DDPM conditionnel (`03_ddpm_cond_cfg.ipynb`)

1. Même notebook de base, `UNet(n_classes=9)`, `p_nul = 0.1`.
2. Entraînement long (2 à 3 sessions Kaggle avec reprise depuis checkpoint).
3. Grille 9 × 10 par classe à w = 0, à placer à côté de la grille réelle de la Partie 1 (même disposition).
4. Balayage w ∈ {0 ; 0,5 ; 1 ; 2 ; 3 ; 5} : 200 images par classe et par w, même graine.
5. Lot final à la valeur de w choisie avec siham.

### 5.4 Boucle d'entraînement et paramètres

| Paramètre | Valeur de départ | Remarque |
| --- | --- | --- |
| Optimiseur | AdamW, lr 2e-4, weight decay 0 | warm-up linéaire sur 1 000 itérations |
| Batch | 128 | 256 si la mémoire du T4 le permet |
| Précision | mixte (`torch.autocast` float16 + `GradScaler`) | ≈ 2 × plus rapide sur T4 |
| Gradient | clipping de norme 1,0 | stabilité |
| EMA des poids | décroissance 0,9995, mise à jour à chaque itération | on échantillonne toujours avec les poids EMA |
| Durée | à fixer après mesure du débit (itérations/s) au test rapide | viser au moins 50 000 itérations pour le conditionnel ; noter la durée réelle |
| Validation | perte sur 2 000 images de val, t et bruit fixés par graine, toutes les 2 000 itérations | comparable d'un point à l'autre ; sert au choix de `_best.pt` |
| Échantillons de contrôle | grille 9 × 8, graine fixe, toutes les 10 000 itérations | suivi visuel |
| Données | `train_reduit` uniquement, `PathMNISTDataset` sans augmentation (option : symétries) | jamais le train complet |

```python
for x0, y in chargeur:                                   # x0 f32 (B,3,28,28) [-1,1], y int64
    with torch.autocast("cuda", dtype=torch.float16):
        perte = perte_ddpm(unet, x0.cuda(), y.cuda(), planning, p_nul=cfg["p_nul"])
    optim.zero_grad(set_to_none=True)
    scaler.scale(perte).backward(); scaler.unscale_(optim)
    nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
    scaler.step(optim); scaler.update(); ema.update(unet); pas += 1
    if pas % 5000 == 0: sauver_checkpoint(...)            # format du contrat
```

### 5.5 Contraintes GPU Kaggle

- Accélérateur GPU T4 ou P100, une seule carte (pas de multi-GPU, inutile ici).
- Une session est limitée en durée et le quota GPU hebdomadaire est partagé entre toutes tes sessions : vérifie les valeurs actuelles dans les paramètres de ton compte Kaggle et note-les dans le registre.
- Lancer les runs longs en *Save Version > Save & Run All* (exécution en arrière-plan, sorties conservées).
- Reprise : le notebook cherche le dernier `ckpt/ddpm_cond_v01_ep*.pt` dans `medsynth-ckpt` et repart de `pas`, `etat_optim`, `etat_ema`.
- Si ton quota est épuisé, yassine ou siham lancent une session de reprise sur leur compte (même commit, même config).

## 6. Tests rapides avant l'entraînement complet

Tous ces tests tournent en moins de 10 minutes au total. Aucun entraînement long ne démarre avant qu'ils soient verts.

| # | Test | Comment | Résultat attendu |
| --- | --- | --- | --- |
| T1 | Formes | `unet(x, t, y)` avec x (8,3,28,28) | sortie (8,3,28,28), float32, sans NaN |
| T2 | Calendrier | tracer ᾱ_t | décroissant, ᾱ_1 ≈ 1, ᾱ_T proche de 0 |
| T3 | Forme fermée | 10 000 tirages de `q_sample` sur un x₀ constant | moyenne ≈ sqrt(ᾱ_t)·x₀, variance ≈ 1 − ᾱ_t |
| T4 | Surapprentissage | un batch fixe de 64 images, 1 000 itérations | la perte baisse nettement et régulièrement (sinon bug dans `q_sample` ou la cible) |
| T5 | Échantillonnage | U-Net non entraîné, T = 50 | images finies dans [-1, 1], forme correcte |
| T6 | Mini-entraînement | jeu provisoire, 3 000 itérations, `canaux_base=32` | grilles qui ressemblent vaguement à des tissus (couleurs H&E) |
| T7 | Conditionnement | même bruit initial, deux labels différents | deux images différentes ; avec labels identiques, images identiques |
| T8 | Guidance | w = 0 contre w = 3 sur le mini-modèle | le code tourne ; w = 3 change visiblement les images |
| T9 | Reproductibilité | `generer(seed=0)` deux fois | tableaux uint8 strictement égaux |
| T10 | Checkpoint | sauver, recharger, regénérer | sorties identiques ; clés du contrat présentes |
| T11 | Format de lot | `np.load(lot)` | `images` uint8 (N,28,28,3), `labels` int64 (N,), JSON complet |
| T12 | Débit | 100 itérations chronométrées | itérations/s notées : elles fixent la durée du run long |

```python
# tests/test_diffusion.py (extrait)
def test_conditionnement_change_la_sortie():
    unet = UNet(canaux_base=32, n_classes=9).eval(); pl = PlanningBruit.lineaire(T=50)
    a, _ = generer(unet, pl, classes=[2], n_par_classe=4, n_pas=50, seed=0, device="cpu")
    b, _ = generer(unet, pl, classes=[7], n_par_classe=4, n_pas=50, seed=0, device="cpu")
    assert a.dtype == np.uint8 and a.shape == (4, 28, 28, 3)
    assert not np.array_equal(a, b)
```

## 7. Génération et sauvegarde des images synthétiques

1. Charger `ckpt/ddpm_cond_v01_best.pt` avec `charger_generateur` (poids EMA).
2. Balayage : `generer(classes=range(9), n_par_classe=200, w=w, seed=0)` pour chaque w ; un fichier par w.
3. Lot final : uniquement les classes rares, `n_par_classe = ceil(n_requis_par_classe / (1 − taux_rejet_mesuré))` avec une marge de 20 %. `n_requis_par_classe` vient de yassine (README), le taux de rejet de siham.
4. Génération par batch de 500, graine du lot dans le JSON, durée mesurée (`duree_s`).
5. Vérifier T11, calculer le MD5 du `.npz`, l'ajouter au dataset `medsynth-synth` et au registre du README.

```python
images, labels = generer(unet, planning, classes=CLASSES_RARES, n_par_classe=n, w=w_choisi,
                         n_pas=1000, seed=0, batch=500)
nom = f"synth_ddpm_cond_v01_w{w_choisi}_s0"
np.savez_compressed(SYNTH_DIR / f"{nom}.npz", images=images, labels=labels)
json.dump({"checkpoint": "ckpt/ddpm_cond_v01_best.pt", "w": w_choisi, "n_pas": 1000, "seed": 0,
           "n_par_classe": n, "classes": CLASSES_RARES, "md5_indices": cfg["md5_indices"],
           "date": str(date.today()), "duree_s": duree},
          open(SYNTH_DIR / f"{nom}.json", "w"), indent=2)
```

Chronomètre d'abord 100 images à 1 000 pas : si le lot final est trop long, utilise un sous-échantillonnage des pas (DDIM, 250 pas), en l'écrivant dans `n_pas` et dans le rapport. Ne change pas de méthode entre le balayage de w et le lot final.

## 8. Checkpoints, métadonnées et interfaces attendus par les autres

| Livrable | Format exact | Pour qui | Quand |
| --- | --- | --- | --- |
| `diffusion.py`, `unet.py` | signatures du contrat ; `generer` et `charger_generateur` importables sans GPU | siham (intégration à blanc I1) | S1-J5 |
| `ckpt/ddpm_uncond_v01_best.pt` | dict du contrat, `modele="ddpm_uncond"` | siham (distance de Fréchet de référence) | S2-J1 |
| `ckpt/ddpm_cond_v01_ep*.pt` intermédiaires | dict du contrat | siham (premières mesures) | dès S2-J3 |
| `ckpt/ddpm_cond_v01_best.pt` | dict du contrat, `etat_ema` obligatoire | siham | S2-J5 |
| Lots du balayage de w | `synth_ddpm_cond_v01_w{w}_s0.npz` + `.json` | siham | S2-J5 à S3-J1 |
| Lot final | `synth_ddpm_cond_v01_w{w_choisi}_s1.npz` + `.json` (graine 1, distincte du balayage) | siham, puis yassine | S3-J1 |
| Grilles et schéma | `figures/p2_*.png`, `p3_*.png`, `p4_*.png`, schéma U-Net annoté | notebook final | S3-J3 |

## 9. Tâches, statut et dépendances

### 9.1 Tâches dans l'ordre

| # | Tâche | Statut | Début | Fin visée |
| --- | --- | --- | --- | --- |
| B1 | Valider le contrat v1.0 (signatures `generer`, format des lots et checkpoints) | [INDÉPENDANTE] | S1-J1 | S1-J1 |
| B2 | `PlanningBruit`, `q_sample`, `perte_ddpm`, tests T2-T3 | [INDÉPENDANTE] | S1-J1 | S1-J2 |
| B3 | `unet.py` (temps + classe), tests T1, T4 | [INDÉPENDANTE] | S1-J1 | S1-J3 |
| B4 | `p_sample`, `generer` avec guidance, tests T5, T7-T11 | [INDÉPENDANTE] | S1-J2 | S1-J4 |
| B5 | Mini-entraînement T6 et mesure du débit T12 (jeu provisoire) | [INDÉPENDANTE] | S1-J3 | S1-J4 |
| B6 | DDPM inconditionnel sur le train réduit définitif | [DÉPENDANTE] | S1-J3 | S2-J1 |
| B7 | DDPM conditionnel, run long avec reprise | [DÉPENDANTE] | S1-J4 | S2-J5 |
| B8 | Balayage de w et livraison des lots | [PARALLÈLE] | S2-J5 | S3-J1 |
| B9 | Choix de w avec siham, lot final | [INTÉGRATION] | S3-J1 | S3-J1 |
| B10 | Schéma d'architecture, grilles finales, rédaction des parties 2 à 4 | [PARALLÈLE] | S2-J1 | S4-J2 |

### 9.2 Tes dépendances envers yassine (A) et siham (C)

| Tâche | Responsable externe | Livrable attendu | Statut | Ce que tu fais pendant l'attente |
| --- | --- | --- | --- | --- |
| B6, B7 runs longs | yassine (A) | `train_reduit_indices.npz` + `config_jeu_reduit.json` définitifs dans `medsynth-artefacts` ; levée S1-J2 | [DÉPENDANTE] | B2 à B5 sur un jeu provisoire (`[7, 8]` à 5 %, marqué `PROVISOIRE`, construit avec la cellule 8) ; aucun résultat de ce jeu n'est rapporté |
| Chargement des données | yassine (A) | `data.py` (S1-J3) | [PARALLÈLE] | charger le `.npz` directement avec les conventions du contrat, puis remplacer par `charger_split` |
| Taille du lot final | yassine (A) et siham (C) | `n_requis_par_classe` (S2-J2) et taux de rejet mesuré au balayage (S3-J1) | [DÉPENDANTE] | préparer le notebook de génération paramétré |
| B9 choix de w | siham (C) | `results/qualite_*.csv` par w : taux d'acceptation du filtre, diversité, distances au plus proche voisin ; levée S3-J1 | [INTÉGRATION] | grilles par w, rédaction de la partie guidance |
| Contrôle du conditionnement | siham (C) | `clf_filtre` gelé (S1-J5) pour mesurer si les images d'une classe sont reconnues | [PARALLÈLE] | contrôle visuel (T7) en attendant |

**Règle de choix de w, fixée à l'avance pour éviter de choisir « à l'œil » :** parmi les w testés, on retient celui qui maximise le taux d'acceptation du filtre (mesuré avec `clf_filtre`) sur les classes rares, à condition que la diversité intra-classe reste au moins à 80 % de celle des images réelles et que le taux de quasi-copies ne dépasse pas celui de w = 0. La fidélité finale est ensuite mesurée par `clf_eval`, distinct, pour ne pas évaluer avec l'outil qui a servi à choisir.

## 10. Ton planning personnel

| Semaine | Objectifs | Livrables | Point de contrôle |
| --- | --- | --- | --- |
| S1 | B1 à B5, lancement B6 (J3) et B7 (J4) | modules testés, débit mesuré | J5 : intégration à blanc avec `generer()` |
| S2 | B6 terminé, B7 en sessions successives | `ddpm_uncond_v01_best.pt` (J1), `ddpm_cond_v01_best.pt` (J5) | J5 : premier vrai lot w = 0 |
| S3 | B8, B9, B10 | lots par w, lot final, schéma U-Net | J1 : w choisi et lot livré |
| S4 | B10, relecture, répétition | grilles finales, parties 2 à 4 du notebook | J4 : répétition |

## 11. Contrat technique commun v1.0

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

## 12. Planning commun sur quatre semaines

Règle : tests rapides d'abord, entraînements longs ensuite. Aucun run de plus d'une heure avant que les tests rapides du module concerné soient verts. Dates proposées : S1 du 14 au 20 décembre, S2 du 21 au 27, S3 du 28 décembre au 3 janvier, S4 du 4 au 10 janvier. Les vacances tombent en S2 et S3 : décaler les semaines d'un bloc ne change pas l'ordre des dépendances.

| Semaine | Objectif | yassine (A) | souhaib (B) | siham (C) | Synchronisation |
| --- | --- | --- | --- | --- | --- |
| S1 | Contrat gelé, code testé, train réduit définitif | Partie 1 finie, décision classes rares (J2), `data.py`, ResNet-18, augmentation, premiers runs A | `diffusion.py`, `unet.py`, tests rapides, run court inconditionnel (J3) | `filtre.py` testé sur faux synthétiques, `clf_filtre` et `clf_eval` (J3-J5) | J1 contrat v1.0 · J2 même `md5_indices` chez les trois · J5 intégration à blanc (I1) |
| S2 | Générateur conditionnel entraîné, seuils calibrés | A et B (3 graines), `metriques.py`, pipeline C testé sur faux lot | DDPM inconditionnel complet ; DDPM conditionnel long (2-3 sessions) ; premiers lots w = 0 | seuils sur validation, `filtre_v01.yaml`, mesures sur checkpoints intermédiaires | J1 grilles inconditionnelles · J5 checkpoint conditionnel livré, premier vrai lot (I2) |
| S3 | Lot synthétique final, expériences C | 9 runs C, tableau A/B/C sur validation | balayage w ∈ {0 ; 0,5 ; 1 ; 2 ; 3 ; 5}, lot final, schéma d'architecture | fidélité/diversité par w, choix de w, filtrage du lot final (J1), analyse des échecs, squelette du notebook final | J1 w choisi, lot filtré livré (I3) · J5 tableau validation complet, gel des checkpoints |
| S4 | Test unique, notebook, soutenance | évaluation unique sur test (J1), moyenne ± écart-type | grilles finales, relecture des parties 2 à 4 | intégration, notebook exécuté de haut en bas, figures finales | J1 test (I4) · J2 notebook complet · J4 répétition · J5 livraison |

**Chemin critique.** Décision des classes rares (yassine, S1-J2) → DDPM conditionnel entraîné (souhaib, fin S2) → balayage de w et choix (souhaib + siham, S3-J1) → filtrage du lot final (siham, S3-J1) → runs C (yassine, S3) → test unique (S4-J1) → notebook final. Un jour de retard sur un de ces maillons décale la livraison d'un jour. Les runs A et B, les classifieurs auxiliaires et le code du filtre n'y sont pas.

## 13. Coordination et gestion des blocages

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

## 14. Checklist de validation

- [ ] Tests T1 à T12 verts et `tests/test_diffusion.py` dans le dépôt
- [ ] Courbe ᾱ_t et grille de bruitage progressif produites (justification du calendrier)
- [ ] DDPM inconditionnel et conditionnel entraînés sur le **train réduit** (`md5_indices` dans chaque checkpoint)
- [ ] Échantillonnage avec les poids EMA, graine écrite dans chaque JSON de lot
- [ ] Grille 9 × 10 par classe à côté de la grille réelle de la Partie 1
- [ ] Balayage de w livré, w choisi selon la règle écrite (pas sur le test)
- [ ] Lot final au format du contrat, MD5 dans le registre, durée de génération notée
- [ ] Configurations YAML et commit Git dans chaque checkpoint
- [ ] Schéma d'architecture annoté (niveaux, canaux, injection de l'embedding, guidance)
- [ ] Tu sais expliquer `filtrer()` (siham) et le protocole A/B/C (yassine)

## 15. Ta contribution à la soutenance

**Bloc 2 (≈ 7 minutes) :** processus avant et forme fermée, perte de prédiction du bruit, échantillonnage, calendrier et nombre de pas justifiés, U-Net annoté, injection de l'embedding de classe, Classifier-Free Guidance, grilles réelles contre synthétiques par classe, effet de w sur les images.

**Interfaces à savoir expliquer :** `generer()` et le format des lots (ce que reçoit siham), pourquoi le DDPM est entraîné sur le train réduit (lien avec la fuite de données de yassine).

**Questions que tu dois maîtriser :**

- Pourquoi prédire ε plutôt que x₀ ? Que devient la borne variationnelle avec cette paramétrisation ?
- Pourquoi T = 1000 ? Que se passerait-il avec 100 pas à l'entraînement ? Linéaire ou cosinus à 28 px ?
- À quoi sert l'EMA ? Comment avez-vous jugé que l'entraînement était suffisant ?
- Où l'embedding de classe est-il injecté ? Pourquoi l'additionner à l'embedding de temps ?
- Expliquez la formule de la CFG. Pourquoi faut-il abandonner le label à l'entraînement ? Pourquoi p = 0,1 ?
- Que montre le balayage de w sur le compromis fidélité/diversité ? Sur quelles données avez-vous choisi w ?
- Le modèle a-t-il mémorisé des images des classes rares ? (lien avec l'analyse des plus proches voisins de siham)
