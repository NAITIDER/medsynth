# MedSynth — Génération conditionnelle de patches histologiques par diffusion

**Module IA générative visuelle — 5e année cycle ingénieur — Projet en groupe de 3**

Question de recherche : des images synthétiques produites par un DDPM conditionnel peuvent-elles améliorer la classification des classes **rendues rares** de PathMNIST, sans que le générateur ne recopie les images d'entraînement ?

> ⚠️ Les images générées dans ce projet sont des échantillons expérimentaux. Ce ne sont **pas** des données diagnostiques validées.

## Plan du notebook

| Partie | Contenu | Responsable principal |
|---|---|---|
| **1** | **Environnement, données, déséquilibre, jeu réduit** | **Membre 1** |
| 2 | DDPM inconditionnel (référence) | Membre 2 |
| 3 | DDPM conditionnel (embedding de classe) | Membre 2 |
| 4 | Classifier-Free Guidance | Membre 2 |
| 5 | Filtre de qualité (confiance + distance) | Membre 3 |
| 6 | Expériences de classification A / B / C | Membre 3 (+ Membre 1 pour le classifieur de référence) |
| 7 | Évaluation, analyse critique, conclusion | Les trois |

Les trois membres doivent pouvoir expliquer l'ensemble ; la colonne « responsable » indique seulement qui écrit et maintient la partie.

## Règles du notebook
1. Les cellules s'exécutent **dans l'ordre**, de haut en bas.
2. Le **test officiel** n'est utilisé qu'à la Partie 7, pour l'évaluation finale. Jamais pour entraîner, choisir un seuil ou régler un hyperparamètre.
3. Aucun chiffre n'est écrit à la main dans les analyses : tous les résultats proviennent des sorties des cellules.

# Partie 1 — Environnement et données

### Trois notions à connaître avant de commencer

- **Déséquilibre de classes** : certaines classes ont beaucoup plus d'exemples que d'autres. Un classifieur entraîné sur ces données a tendance à favoriser les classes fréquentes, car se tromper sur une classe rare coûte peu dans la perte moyenne.
- **Fuite de données (data leakage)** : une information qui ne devrait pas être disponible pendant l'entraînement s'y retrouve quand même (par exemple une image du test utilisée pour régler un seuil, ou une image retirée du jeu réduit que le générateur voit quand même). Les résultats paraissent alors meilleurs qu'ils ne le sont réellement.
- **F1 macro** : pour chaque classe on calcule le F1 (moyenne harmonique de la précision et du rappel), puis on fait la moyenne **sans pondérer** par l'effectif. Une classe rare compte donc autant qu'une classe fréquente. C'est pour cela qu'on l'utilise ici plutôt que l'exactitude (accuracy).

## Cellule 1 — Vérification du GPU, des bibliothèques et de la reproductibilité

```python
# =====================================================================
# Cellule 1 — Environnement : bibliothèques, GPU, graines, dossiers
# =====================================================================
import os
import sys
import time
import json
import hashlib
import random
import platform
import urllib.request
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import sklearn
import torch

# --- Versions (à recopier dans le rapport pour la reproductibilité) ---
print(f"Python       : {platform.python_version()}")
print(f"NumPy        : {np.__version__}")
print(f"pandas       : {pd.__version__}")
print(f"Matplotlib   : {matplotlib.__version__}")
print(f"scikit-learn : {sklearn.__version__}")
print(f"PyTorch      : {torch.__version__}")

# --- GPU ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nDevice utilisé : {DEVICE}")
if DEVICE.type == "cuda":
    props = torch.cuda.get_device_properties(0)
    print(f"GPU            : {props.name}")
    print(f"Mémoire GPU    : {props.total_memory / 1024**3:.1f} Go")
    print(f"Version CUDA   : {torch.version.cuda}")
else:
    print("⚠️  Aucun GPU détecté. Sur Kaggle : Settings > Accelerator > GPU (T4 x2 ou P100).")
    print("    La Partie 1 fonctionne sur CPU, mais le DDPM (Partie 2) aura besoin du GPU.")

# --- Graines aléatoires ---
SEED = 42

def fixer_graines(seed: int) -> None:
    """Fixe toutes les sources d'aléatoire utilisées dans le projet."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Rend les convolutions déterministes (un peu plus lent, mais reproductible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

fixer_graines(SEED)
print(f"\nGraine globale : {SEED}")

# --- Dossiers de travail ---
IS_KAGGLE = Path("/kaggle/working").exists()
WORK_DIR = Path("/kaggle/working/medsynth") if IS_KAGGLE else Path("./medsynth")
DATA_DIR = WORK_DIR / "data"          # fichier pathmnist.npz téléchargé
FIG_DIR = WORK_DIR / "figures"        # figures du rapport
ART_DIR = WORK_DIR / "artefacts"      # indices, configurations, statistiques
CKPT_DIR = WORK_DIR / "checkpoints"   # checkpoints des modèles (Parties 2 à 6)
for d in (DATA_DIR, FIG_DIR, ART_DIR, CKPT_DIR):
    d.mkdir(parents=True, exist_ok=True)
print(f"Environnement Kaggle : {IS_KAGGLE}")
print(f"Dossier de travail   : {WORK_DIR.resolve()}")

# --- Chronomètre pour mesurer la durée des étapes importantes ---
@contextmanager
def chrono(nom_etape: str):
    debut = time.perf_counter()
    yield
    print(f"⏱️  {nom_etape} : {time.perf_counter() - debut:.2f} s")
```

**Explication — Cellule 1**

1. **Rôle.** Importer les bibliothèques, afficher leurs versions, détecter le GPU, fixer les graines aléatoires, créer les dossiers de sortie et définir un petit chronomètre `chrono(...)` réutilisé dans tout le notebook.
2. **Pourquoi.** Un résultat n'a de valeur que s'il est reproductible : avec les mêmes versions et la même graine, on doit retrouver les mêmes chiffres. Le GPU est indispensable pour entraîner un DDPM en temps raisonnable.
3. **Paramètres importants.** `SEED = 42` (graine globale) ; `torch.backends.cudnn.deterministic = True` (convolutions reproductibles) ; `WORK_DIR` (tout ce qui est produit va dans `/kaggle/working/medsynth`, conservé dans la sortie de la session Kaggle).
4. **Résultat attendu.** Les versions, `Device utilisé : cuda` et le nom du GPU (T4 ou P100 sur Kaggle).
5. **Erreurs fréquentes.** Oublier d'activer le GPU dans *Settings > Accelerator* (on voit alors `cpu`) ; croire que fixer `np.random.seed` suffit (PyTorch et `random` ont leurs propres générateurs) ; ne pas noter les versions, ce qui empêche de reproduire plus tard.
6. **À l'oral.** « Avant toute expérience, nous fixons l'environnement : versions des bibliothèques, GPU et graines aléatoires. Ainsi chaque résultat présenté peut être reproduit à l'identique. »

## Cellule 2 — Chargement de PathMNIST et identification des neuf classes

```python
# =====================================================================
# Cellule 2 — Chargement de PathMNIST (28 x 28, partitions officielles)
# =====================================================================
# Source officielle MedMNIST v3 (même URL et même MD5 que le package `medmnist`).
# On télécharge directement le fichier .npz : inutile d'installer un package.
PATHMNIST_URL = "https://zenodo.org/records/10519652/files/pathmnist.npz?download=1"
PATHMNIST_MD5 = "a8b06965200029087d5bd730944a56c1"
N_CLASSES = 9

# Noms officiels des classes (medmnist.INFO["pathmnist"]["label"])
CLASSES = {
    0: "adipose",
    1: "background",
    2: "debris",
    3: "lymphocytes",
    4: "mucus",
    5: "smooth muscle",
    6: "normal colon mucosa",
    7: "cancer-associated stroma",
    8: "colorectal adenocarcinoma epithelium",
}
CLASSES_FR = {
    0: "tissu adipeux",
    1: "arrière-plan (fond de lame)",
    2: "débris",
    3: "lymphocytes",
    4: "mucus",
    5: "muscle lisse",
    6: "muqueuse colique normale",
    7: "stroma associé au cancer",
    8: "épithélium d'adénocarcinome colorectal",
}
CLASSES_COURT = {0: "ADI", 1: "BACK", 2: "DEB", 3: "LYM", 4: "MUC",
                 5: "MUS", 6: "NORM", 7: "STR", 8: "TUM"}  # abréviations NCT-CRC-HE
SPLITS = ("train", "val", "test")


def md5_fichier(chemin: Path) -> str:
    h = hashlib.md5()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def trouver_ou_telecharger_pathmnist(data_dir: Path) -> Path:
    """Ordre de recherche : (1) dataset Kaggle ajouté en entrée, (2) copie locale, (3) téléchargement."""
    # (1) Fichier fourni via « Add Input » sur Kaggle
    racine_input = Path("/kaggle/input")
    if racine_input.exists():
        candidats = sorted(racine_input.rglob("pathmnist.npz"))
        if candidats:
            print(f"Fichier trouvé dans les entrées Kaggle : {candidats[0]}")
            return candidats[0]
    # (2) Déjà téléchargé lors d'une exécution précédente
    chemin = data_dir / "pathmnist.npz"
    if chemin.exists():
        print(f"Fichier déjà présent : {chemin}")
        return chemin
    # (3) Téléchargement (Internet doit être activé : Settings > Internet on)
    print("Téléchargement de pathmnist.npz depuis Zenodo (environ 200 Mo)...")
    tmp = chemin.with_suffix(".part")
    urllib.request.urlretrieve(PATHMNIST_URL, tmp)
    tmp.rename(chemin)
    return chemin


def charger_pathmnist(chemin: Path) -> dict:
    """Retourne {split: (X uint8 [N,28,28,3], y int64 [N])}."""
    donnees = {}
    with np.load(chemin) as f:
        cles_attendues = {f"{s}_{k}" for s in SPLITS for k in ("images", "labels")}
        manquantes = cles_attendues - set(f.files)
        assert not manquantes, f"Clés manquantes dans le .npz : {manquantes}"
        for s in SPLITS:
            X = f[f"{s}_images"]
            y = f[f"{s}_labels"].reshape(-1).astype(np.int64)  # (N,1) -> (N,)
            donnees[s] = (X, y)
    return donnees


with chrono("Localisation / téléchargement"):
    CHEMIN_NPZ = trouver_ou_telecharger_pathmnist(DATA_DIR)

md5 = md5_fichier(CHEMIN_NPZ)
if md5 == PATHMNIST_MD5:
    print(f"MD5 vérifié ✅ ({md5})")
else:
    print(f"⚠️  MD5 différent de la référence : {md5} (attendu {PATHMNIST_MD5}).")
    print("    Le fichier provient peut-être d'une autre version de MedMNIST : à signaler dans le rapport.")

with chrono("Chargement en mémoire"):
    DATA = charger_pathmnist(CHEMIN_NPZ)

X_train, y_train = DATA["train"]
X_val, y_val = DATA["val"]
X_test, y_test = DATA["test"]   # 🔒 réservé à l'évaluation finale (Partie 7)

# --- Vérifications de cohérence ---
for s, (X, y) in DATA.items():
    assert X.ndim == 4 and X.shape[1:] == (28, 28, 3), f"{s} : forme inattendue {X.shape}"
    assert X.dtype == np.uint8, f"{s} : dtype inattendu {X.dtype}"
    assert len(X) == len(y), f"{s} : {len(X)} images mais {len(y)} labels"
    assert y.min() >= 0 and y.max() < N_CLASSES, f"{s} : labels hors de [0, {N_CLASSES - 1}]"

print("\nClasses de PathMNIST :")
for k in range(N_CLASSES):
    print(f"  {k} | {CLASSES_COURT[k]:<4} | {CLASSES[k]:<38} | {CLASSES_FR[k]}")
print("\nToutes les vérifications de forme, de type et de labels sont passées ✅")
```

**Explication — Cellule 2**

1. **Rôle.** Récupérer le fichier officiel `pathmnist.npz`, vérifier son intégrité (empreinte MD5), le charger en tableaux NumPy et associer chaque label (0 à 8) à son nom de tissu.
2. **Pourquoi.** Le fichier `.npz` officiel contient déjà les trois partitions officielles. Le lire avec NumPy évite d'installer le package `medmnist` (règle « pas d'installation inutile »). Le MD5 garantit que les trois membres du groupe travaillent sur exactement le même fichier.
3. **Paramètres importants.** `PATHMNIST_URL` et `PATHMNIST_MD5` (identiques à ceux du package officiel `medmnist` 3.0.2) ; la résolution 28 × 28 native ; `reshape(-1)` qui transforme les labels de forme `(N, 1)` en `(N,)`.
4. **Résultat attendu.** « MD5 vérifié ✅ », la liste des 9 classes et le message final de vérification. Les images sont en `uint8` (valeurs de 0 à 255), format `(N, 28, 28, 3)` : hauteur, largeur, 3 canaux RGB.
5. **Erreurs fréquentes.** Internet désactivé sur Kaggle (erreur `URLError`) : activer *Settings > Internet*, ou ajouter un dataset Kaggle contenant `pathmnist.npz` via *Add Input* ; garder les labels en `(N, 1)`, ce qui casse silencieusement les comparaisons `y == c` plus loin ; confondre l'ordre des canaux (ici canaux en dernier, alors que PyTorch attend `(N, 3, 28, 28)` : la conversion sera faite dans la Partie 2).
6. **À l'oral.** « PathMNIST est une version 28 × 28 du jeu NCT-CRC-HE-100K, des patches de côlon colorés à l'hématoxyline-éosine, répartis en 9 types de tissus. Nous utilisons le fichier officiel, vérifié par son empreinte, avec ses partitions officielles. »

**Point important sur le test officiel :** d'après la documentation MedMNIST, le test (CRC-VAL-HE-7K) provient d'un **centre clinique différent** de celui du train et de la validation. C'est donc un vrai test externe : une baisse de performance entre validation et test peut venir de ce changement de centre (coloration différente), pas seulement du modèle.

## Cellule 3 — Dimensions, labels, nombre d'images par classe et statistiques de pixels

```python
# =====================================================================
# Cellule 3 — Dimensions, labels, effectifs par classe, statistiques
# =====================================================================
print("Dimensions des partitions :")
for s, (X, y) in DATA.items():
    print(f"  {s:<5} : X {X.shape} {X.dtype} | valeurs [{X.min()}, {X.max()}] | "
          f"y {y.shape} | labels présents {np.unique(y).tolist()}")


def effectifs_par_classe(y: np.ndarray) -> np.ndarray:
    return np.bincount(y, minlength=N_CLASSES)


EFFECTIFS = pd.DataFrame(
    {s: effectifs_par_classe(DATA[s][1]) for s in SPLITS},
    index=pd.Index(range(N_CLASSES), name="label"),
)
EFFECTIFS.insert(0, "classe", [f"{CLASSES_COURT[k]} — {CLASSES_FR[k]}" for k in range(N_CLASSES)])
EFFECTIFS["total"] = EFFECTIFS[list(SPLITS)].sum(axis=1)
ligne_total = pd.DataFrame(
    [["TOTAL"] + EFFECTIFS[list(SPLITS) + ["total"]].sum().tolist()],
    columns=EFFECTIFS.columns, index=pd.Index(["Σ"], name="label"),
)
print("\nNombre d'images par classe et par partition :")
display(pd.concat([EFFECTIFS, ligne_total]))


def stats_canaux(X: np.ndarray, taille_bloc: int = 10_000):
    """Moyenne et écart-type par canal RGB, sur des pixels ramenés dans [0, 1].
    Calcul par blocs pour éviter de créer une copie float64 de tout le jeu (> 1 Go)."""
    somme = np.zeros(3, dtype=np.float64)
    somme_carres = np.zeros(3, dtype=np.float64)
    n = 0
    for i in range(0, len(X), taille_bloc):
        bloc = X[i:i + taille_bloc].astype(np.float64) / 255.0
        somme += bloc.sum(axis=(0, 1, 2))
        somme_carres += (bloc ** 2).sum(axis=(0, 1, 2))
        n += bloc.shape[0] * bloc.shape[1] * bloc.shape[2]
    moyenne = somme / n
    ecart_type = np.sqrt(somme_carres / n - moyenne ** 2)
    return moyenne, ecart_type


with chrono("Statistiques de pixels du train"):
    MOY_TRAIN, STD_TRAIN = stats_canaux(X_train)
print(f"\nTrain — moyenne par canal (R, G, B) dans [0,1] : {np.round(MOY_TRAIN, 4)}")
print(f"Train — écart-type par canal (R, G, B)         : {np.round(STD_TRAIN, 4)}")

# Sauvegarde pour les parties suivantes (normalisation calculée sur le train uniquement)
with open(ART_DIR / "stats_pixels_train.json", "w") as f:
    json.dump({"moyenne_rgb": MOY_TRAIN.tolist(), "ecart_type_rgb": STD_TRAIN.tolist()}, f, indent=2)
```

**Explication — Cellule 3**

1. **Rôle.** Afficher la taille de chaque partition, la plage des valeurs de pixels, les labels présents, le tableau des effectifs par classe, puis la moyenne et l'écart-type de chaque canal de couleur sur le train.
2. **Pourquoi.** On vérifie que les données sont bien celles attendues **avant** de construire quoi que ce soit dessus. Les statistiques de couleur servent de référence : on comparera plus tard la distribution des couleurs des images synthétiques à celle des vraies images.
3. **Paramètres importants.** `np.bincount(..., minlength=9)` garantit une colonne pour chaque classe, même vide ; `taille_bloc` limite la mémoire utilisée. Les statistiques sont calculées sur le **train uniquement**.
4. **Résultat attendu.** Valeurs de pixels entre 0 et 255, labels de 0 à 8 dans chaque partition, et un tableau d'effectifs. La documentation MedMNIST annonce 89 996 / 10 004 / 7 180 images (train / val / test) : à vérifier dans votre sortie.
5. **Erreurs fréquentes.** Calculer la normalisation sur train + test, ce qui est une fuite de données ; oublier de diviser par 255 ; calculer l'écart-type sur toute la matrice en `float64` d'un coup et saturer la RAM.
6. **À l'oral.** « Nous avons contrôlé la taille des partitions, les labels et la plage des pixels. Les statistiques de normalisation sont calculées sur le train seul, pour qu'aucune information du test n'influence le prétraitement. »

> Pour le DDPM (Partie 2), les pixels seront ramenés dans **[-1, 1]** (`x / 127.5 - 1`), convention standard des modèles de diffusion. La moyenne et l'écart-type ci-dessus serviront surtout aux comparaisons de couleur et éventuellement au classifieur.

## Cellule 4 — Visualisation de plusieurs images de chaque classe

```python
# =====================================================================
# Cellule 4 — Grille d'exemples réels par classe (train)
# =====================================================================
def grille_par_classe(X, y, n_par_classe=10, seed=SEED, titre="", chemin_sauvegarde=None):
    """Affiche n_par_classe images tirées au hasard (graine fixe) pour chaque classe."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(N_CLASSES, n_par_classe,
                             figsize=(n_par_classe * 1.1, N_CLASSES * 1.2))
    for c in range(N_CLASSES):
        idx_c = np.flatnonzero(y == c)
        choix = rng.choice(idx_c, size=min(n_par_classe, len(idx_c)), replace=False)
        for j in range(n_par_classe):
            ax = axes[c, j]
            ax.axis("off")
            if j < len(choix):
                ax.imshow(X[choix[j]], interpolation="nearest")  # pas de lissage : on voit les vrais pixels
        axes[c, 0].text(-3, 14, f"{c} {CLASSES_COURT[c]}", ha="right", va="center", fontsize=9)
    fig.suptitle(titre, y=1.0)
    plt.tight_layout()
    if chemin_sauvegarde is not None:
        fig.savefig(chemin_sauvegarde, dpi=150, bbox_inches="tight")
    plt.show()


grille_par_classe(X_train, y_train, n_par_classe=10,
                  titre="PathMNIST — train — 10 images réelles par classe (28 x 28)",
                  chemin_sauvegarde=FIG_DIR / "p1_grille_train_par_classe.png")
```

**Explication — Cellule 4**

1. **Rôle.** Afficher une grille : une ligne par classe, dix images réelles tirées au hasard dans le train.
2. **Pourquoi.** Voir les données permet de comprendre ce que le générateur devra reproduire : couleurs (rose de l'éosine, violet de l'hématoxyline), textures, densité de noyaux. Cette grille servira aussi de référence visuelle face aux grilles synthétiques des Parties 2 et 3.
3. **Paramètres importants.** `n_par_classe` ; `seed` (même tirage à chaque exécution) ; `interpolation="nearest"` (affiche les pixels réels, sans lissage qui embellirait artificiellement l'image).
4. **Résultat attendu.** Une grille 9 × 10. On s'attend à ce que certaines classes soient visuellement très typées (fond de lame presque uniforme, tissu adipeux clair, lymphocytes denses et violets) et d'autres plus proches entre elles (stroma, muscle lisse, débris). **À commenter à partir de votre propre sortie.**
5. **Erreurs fréquentes.** Afficher une image normalisée dans [-1, 1] sans la remettre dans [0, 1] (couleurs fausses) ; inverser l'ordre des canaux ; tirer les images sans graine (grille différente à chaque exécution, donc commentaires du rapport qui ne correspondent plus).
6. **À l'oral.** « À 28 × 28 pixels, les détails fins comme la forme précise des noyaux sont perdus ; la classe se reconnaît surtout à la couleur et à la texture globale. C'est la limite de résolution de notre étude. »

## Cellule 5 — Analyse du déséquilibre des classes (tableau et graphique)

```python
# =====================================================================
# Cellule 5 — Analyse du déséquilibre (train officiel)
# =====================================================================
n_train = effectifs_par_classe(y_train)

DESEQUILIBRE = pd.DataFrame({
    "classe": [f"{CLASSES_COURT[k]} — {CLASSES_FR[k]}" for k in range(N_CLASSES)],
    "effectif_train": n_train,
    "proportion_%": 100 * n_train / n_train.sum(),
    "ratio_vs_majoritaire": n_train / n_train.max(),
}, index=pd.Index(range(N_CLASSES), name="label")).sort_values("effectif_train")
display(DESEQUILIBRE.round(3))

ratio_desequilibre = n_train.max() / n_train.min()
p = n_train / n_train.sum()
entropie_normalisee = -(p * np.log(p)).sum() / np.log(N_CLASSES)  # 1 = parfaitement équilibré
print(f"Ratio de déséquilibre (max / min)     : {ratio_desequilibre:.2f}")
print(f"Entropie normalisée des proportions   : {entropie_normalisee:.4f}  (1 = équilibre parfait)")
print(f"Classe la moins représentée (train)   : {CLASSES_COURT[int(n_train.argmin())]} ({n_train.min()} images)")
print(f"Classe la plus représentée (train)    : {CLASSES_COURT[int(n_train.argmax())]} ({n_train.max()} images)")

# --- Graphiques ---
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

ordre = DESEQUILIBRE.index.to_numpy()
axes[0].bar([CLASSES_COURT[k] for k in ordre], n_train[ordre], color="#4C72B0")
axes[0].axhline(n_train.mean(), color="black", ls="--", lw=1, label="moyenne (équilibre parfait)")
axes[0].set_title("Effectifs du train officiel (triés)")
axes[0].set_ylabel("nombre d'images")
axes[0].legend()

largeur = 0.27
x = np.arange(N_CLASSES)
couleurs = {"train": "#4C72B0", "val": "#DD8452", "test": "#55A868"}
for i, s in enumerate(SPLITS):
    n_s = effectifs_par_classe(DATA[s][1])
    axes[1].bar(x + (i - 1) * largeur, 100 * n_s / n_s.sum(), largeur, label=s, color=couleurs[s])
axes[1].set_xticks(x, [CLASSES_COURT[k] for k in range(N_CLASSES)])
axes[1].set_title("Proportion de chaque classe par partition")
axes[1].set_ylabel("% de la partition")
axes[1].legend()

plt.tight_layout()
fig.savefig(FIG_DIR / "p1_desequilibre.png", dpi=150, bbox_inches="tight")
plt.show()
```

**Explication — Cellule 5**

1. **Rôle.** Mesurer le déséquilibre du train officiel avec un tableau trié (effectif, proportion, rapport à la classe majoritaire), deux indicateurs synthétiques, et deux graphiques (effectifs du train ; proportions dans train, val et test).
2. **Pourquoi.** Le choix des classes minoritaires doit reposer sur des chiffres observés, pas sur une intuition. Le second graphique montre si le test externe a la même répartition que le train, ce qui influence l'interprétation des métriques finales.
3. **Paramètres importants.**
   - **Ratio de déséquilibre** = effectif max / effectif min. Vaut 1 si toutes les classes ont la même taille.
   - **Entropie normalisée** : mesure entre 0 et 1 de l'uniformité des proportions ; 1 signifie équilibre parfait.
4. **Résultat attendu.** La fiche du professeur indique que PathMNIST est **peu déséquilibré**. Si votre sortie le confirme (ratio faible, entropie proche de 1), cela justifie de **créer artificiellement** des classes rares à la cellule 8, comme le demande la fiche. **On ne conclut qu'après avoir lu les chiffres.**
5. **Erreurs fréquentes.** Analyser le déséquilibre sur le test (on regarde le train pour décider) ; confondre « peu d'images » et « classe difficile » (une classe rare peut être facile à reconnaître, comme le fond de lame) ; afficher des effectifs non triés, ce qui rend le graphique difficile à lire.
6. **À l'oral.** « Nous avons quantifié le déséquilibre naturel du jeu. Comme il est faible, nous ne pouvons pas étudier les classes rares directement : nous créons un régime réduit contrôlé, où nous savons exactement combien d'exemples ont été retirés. »

## Cellule 6 — Partitions officielles : contrôle d'intégrité et de fuite de données

```python
# =====================================================================
# Cellule 6 — Partitions officielles train / val / test
# =====================================================================
TAILLES_DOCUMENTEES = {"train": 89_996, "val": 10_004, "test": 7_180}  # medmnist.INFO["pathmnist"]
for s in SPLITS:
    n = len(DATA[s][1])
    etat = "✅" if n == TAILLES_DOCUMENTEES[s] else "⚠️ différent de la documentation"
    print(f"{s:<5} : {n:>6} images (documenté : {TAILLES_DOCUMENTEES[s]:>6}) {etat}")


def empreintes_images(X: np.ndarray) -> np.ndarray:
    """Empreinte MD5 de chaque image : deux images identiques au pixel près ont la même empreinte."""
    return np.array([hashlib.md5(img.tobytes()).hexdigest() for img in X])


with chrono("Empreintes des images"):
    EMPREINTES = {s: empreintes_images(DATA[s][0]) for s in SPLITS}

print("\nDoublons exacts à l'intérieur de chaque partition :")
for s in SPLITS:
    n_uniques = len(np.unique(EMPREINTES[s]))
    print(f"  {s:<5} : {len(EMPREINTES[s]) - n_uniques} image(s) en double")

print("\nImages identiques partagées entre partitions (risque de fuite) :")
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    communs = np.intersect1d(EMPREINTES[a], EMPREINTES[b])
    print(f"  {a} ∩ {b:<5} : {len(communs)} image(s)")

# Comparaison descriptive des couleurs moyennes (aucune décision n'est prise à partir du test)
print("\nCouleur moyenne par partition (R, G, B dans [0,1]) — description du décalage de centre :")
for s in SPLITS:
    m, sd = stats_canaux(DATA[s][0])
    print(f"  {s:<5} : moyenne {np.round(m, 3)} | écart-type {np.round(sd, 3)}")

# Règle d'usage des partitions, rappelée par écrit
REGLES_PARTITIONS = {
    "train": "entraînement des DDPM et des classifieurs — UNIQUEMENT la version réduite (cellule 8)",
    "val": "early stopping, choix des seuils du filtre, choix des hyperparamètres",
    "test": "évaluation finale uniquement (Partie 7) — centre clinique externe",
}
with open(ART_DIR / "regles_partitions.json", "w") as f:
    json.dump(REGLES_PARTITIONS, f, indent=2, ensure_ascii=False)
for s, r in REGLES_PARTITIONS.items():
    print(f"🔐 {s:<5} → {r}")
```

**Explication — Cellule 6**

1. **Rôle.** Confirmer que l'on utilise les partitions officielles, vérifier qu'aucune image n'est présente en double dans deux partitions, décrire la différence de couleur entre train, val et test, et écrire noir sur blanc l'usage autorisé de chaque partition.
2. **Pourquoi.** Les partitions officielles rendent nos résultats comparables aux travaux publiés. Une image présente à la fois dans le train et le test fausserait l'évaluation (fuite de données). Le test venant d'un autre centre, on s'attend à une coloration différente : il vaut mieux le constater et le décrire dès maintenant.
3. **Paramètres importants.** L'empreinte MD5 d'une image détecte uniquement les copies **exactes** au pixel près. Les quasi-copies (image légèrement décalée ou recolorée) ne sont pas détectées : on traitera ce problème avec une distance entre images à la Partie 5.
4. **Résultat attendu.** Des tailles conformes à la documentation et, normalement, aucune image partagée entre partitions. Si des doublons apparaissent, **il faut nous envoyer la sortie** : on décidera ensemble de les retirer ou non. Les couleurs moyennes du test peuvent différer de celles du train : c'est la signature du changement de centre.
5. **Erreurs fréquentes.** Mélanger train et val puis refaire une partition aléatoire (on perd la comparabilité) ; utiliser le test pour choisir l'époque ou un seuil ; conclure à l'absence totale de fuite alors que le MD5 ne détecte que les copies exactes.
6. **À l'oral.** « Nous gardons les partitions officielles. Le train sert à l'apprentissage, la validation à tous les réglages, et le test, issu d'un autre hôpital, n'est ouvert qu'une seule fois, à la fin. »

## Cellule 7 — Choix des classes minoritaires à partir des effectifs observés

```python
# =====================================================================
# Cellule 7 — Classement des classes et décision sur les classes rares
# =====================================================================
classement = DESEQUILIBRE[["classe", "effectif_train", "proportion_%"]].copy()
classement.insert(0, "rang (1 = moins représentée)", range(1, N_CLASSES + 1))
display(classement.round(2))

# Effectif approximatif obtenu pour chaque classe selon le taux de rareté envisagé
TAUX_ENVISAGES = (0.01, 0.05)
simulation = pd.DataFrame(
    {f"{int(t * 100)} % gardés": np.round(n_train * t).astype(int) for t in TAUX_ENVISAGES},
    index=[f"{k} {CLASSES_COURT[k]}" for k in range(N_CLASSES)],
)
simulation.insert(0, "effectif complet", n_train)
print("Effectif qu'aurait chaque classe si on la rendait rare :")
display(simulation)

# -------------------------------------------------------------------------
# ✋ DÉCISION DU GROUPE — à remplir APRÈS lecture des tableaux ci-dessus.
# Laisser None tant que la décision n'est pas prise : la cellule 8 refusera de s'exécuter.
#   CLASSES_RARES  : liste de 2 ou 3 labels (entiers de 0 à 8)
#   TAUX_RARETE    : fraction des images gardées pour ces classes (fiche : 0.01 ou 0.05)
#   FRACTION_AUTRES: fraction gardée pour les autres classes (1.0 = toutes)
# -------------------------------------------------------------------------
CLASSES_RARES = None      # exemple de syntaxe : [7, 8]   (ce n'est PAS une recommandation)
TAUX_RARETE = None        # exemple de syntaxe : 0.05
FRACTION_AUTRES = 1.0

if CLASSES_RARES is None or TAUX_RARETE is None:
    print("✋ Décision en attente : renseigner CLASSES_RARES et TAUX_RARETE, puis réexécuter cette cellule.")
else:
    assert 2 <= len(CLASSES_RARES) <= 3, "La fiche demande 2 ou 3 classes rares."
    assert all(0 <= c < N_CLASSES for c in CLASSES_RARES), "Labels hors de [0, 8]."
    assert len(set(CLASSES_RARES)) == len(CLASSES_RARES), "Classe en double."
    assert 0 < TAUX_RARETE < 1 and 0 < FRACTION_AUTRES <= 1
    print("Classes rares retenues :", [f"{c} {CLASSES_COURT[c]}" for c in CLASSES_RARES])
    print(f"Taux de rareté : {TAUX_RARETE:.0%} | fraction gardée pour les autres classes : {FRACTION_AUTRES:.0%}")
```

**Explication — Cellule 7**

1. **Rôle.** Classer les classes de la moins à la plus représentée, simuler l'effectif qu'aurait chaque classe si on la rendait rare (1 % ou 5 %), puis enregistrer **la décision du groupe** dans trois variables.
2. **Pourquoi.** Le choix des classes rares est une décision expérimentale : elle doit être justifiée par les effectifs observés et écrite explicitement dans le notebook, pas cachée dans le code. Tant que la décision n'est pas prise, la cellule 8 est bloquée volontairement.
3. **Paramètres importants.**
   - `CLASSES_RARES` : 2 ou 3 labels.
   - `TAUX_RARETE` : 5 % laisse assez d'images pour entraîner le générateur conditionnel sur ces classes ; 1 % est un régime extrême où le risque de mémorisation est maximal.
   - `FRACTION_AUTRES` : 1.0 garde tout le reste du train. Une valeur plus petite réduirait le temps d'entraînement des classifieurs (Partie 6).
4. **Critères proposés pour choisir les classes** (à appliquer à vos chiffres) :
   - partir des classes **déjà les moins représentées** : la rareté artificielle prolonge alors un déséquilibre réel ;
   - éviter les classes **triviales** à reconnaître, comme le fond de lame (presque uniforme) : les rendre rares ne poserait aucun problème au classifieur et l'expérience ne montrerait rien ;
   - privilégier des classes ayant un intérêt médical (par exemple les tissus liés au cancer) ou une ressemblance visuelle avec une autre classe, car c'est là que des données en plus peuvent aider.
5. **Erreurs fréquentes.** Choisir les classes en regardant les performances sur le test ; choisir une classe triviale ; choisir un taux si faible qu'il reste quelques dizaines d'images (le DDPM risque alors de les recopier).
6. **À l'oral.** « PathMNIST étant presque équilibré, nous avons créé un déséquilibre contrôlé : nous avons choisi telles classes, pour telles raisons, et gardé seulement X % de leurs images. Cela nous permet de mesurer précisément l'effet des images synthétiques. »

> 👉 **Envoyez-nous la sortie des cellules 5 et 7** avant de remplir ces variables : nous vous proposerons un choix argumenté à partir de vos effectifs réels.

## Cellule 8 — Construction du jeu d'entraînement réduit (reproductible)

```python
# =====================================================================
# Cellule 8 — Jeu d'entraînement réduit (régime « classes rares »)
# =====================================================================
assert CLASSES_RARES is not None and TAUX_RARETE is not None, (
    "Décision manquante : renseigner CLASSES_RARES et TAUX_RARETE dans la cellule 7, puis la réexécuter."
)


def construire_train_reduit(y, classes_rares, taux_rarete, fraction_autres, seed):
    """Retourne les indices (dans le train officiel) des images conservées.

    - Chaque classe a son propre générateur aléatoire, initialisé par (seed, classe) :
      changer le taux d'une classe ne modifie pas les images gardées dans les autres.
    - On garde les n premières images d'une permutation fixe : les sous-ensembles sont
      emboîtés (les images gardées à 1 % font partie de celles gardées à 5 %).
    """
    indices = []
    for c in range(N_CLASSES):
        idx_c = np.flatnonzero(y == c)
        rng_c = np.random.default_rng([seed, c])
        permutation = rng_c.permutation(idx_c)
        fraction = taux_rarete if c in classes_rares else fraction_autres
        n_gardes = max(1, int(round(fraction * len(idx_c))))
        indices.append(permutation[:n_gardes])
    return np.sort(np.concatenate(indices))


with chrono("Construction du jeu réduit"):
    IDX_TRAIN_REDUIT = construire_train_reduit(y_train, CLASSES_RARES, TAUX_RARETE, FRACTION_AUTRES, SEED)

# --- Vérification de la reproductibilité : une seconde construction doit donner exactement les mêmes indices
verif = construire_train_reduit(y_train, CLASSES_RARES, TAUX_RARETE, FRACTION_AUTRES, SEED)
assert np.array_equal(IDX_TRAIN_REDUIT, verif), "Construction non reproductible !"
assert len(np.unique(IDX_TRAIN_REDUIT)) == len(IDX_TRAIN_REDUIT), "Indices en double !"
EMPREINTE_REDUIT = hashlib.md5(IDX_TRAIN_REDUIT.astype(np.int64).tobytes()).hexdigest()

X_train_reduit = X_train[IDX_TRAIN_REDUIT]
y_train_reduit = y_train[IDX_TRAIN_REDUIT]
IDX_RETIRES = np.setdiff1d(np.arange(len(y_train)), IDX_TRAIN_REDUIT)  # images exclues de TOUT entraînement

# --- Tableau avant / après ---
n_reduit = effectifs_par_classe(y_train_reduit)
COMPARAISON = pd.DataFrame({
    "classe": [f"{CLASSES_COURT[k]} — {CLASSES_FR[k]}" for k in range(N_CLASSES)],
    "statut": ["RARE" if k in CLASSES_RARES else "" for k in range(N_CLASSES)],
    "train_officiel": n_train,
    "train_reduit": n_reduit,
    "fraction_gardee_%": 100 * n_reduit / n_train,
}, index=pd.Index(range(N_CLASSES), name="label"))
display(COMPARAISON.round(2))
print(f"Train réduit : {len(y_train_reduit)} images "
      f"({100 * len(y_train_reduit) / len(y_train):.1f} % du train officiel) | "
      f"ratio de déséquilibre : {n_reduit.max() / n_reduit.min():.1f}")
print(f"Empreinte des indices (à comparer entre membres du groupe) : {EMPREINTE_REDUIT}")

# --- Graphique avant / après (échelle logarithmique pour voir les classes rares) ---
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(N_CLASSES)
ax.bar(x - 0.2, n_train, 0.4, label="train officiel", color="#BBBBBB")
ax.bar(x + 0.2, n_reduit, 0.4, label="train réduit",
       color=["#C44E52" if k in CLASSES_RARES else "#4C72B0" for k in range(N_CLASSES)])
ax.set_yscale("log")
ax.set_xticks(x, [CLASSES_COURT[k] for k in range(N_CLASSES)])
ax.set_ylabel("nombre d'images (échelle log)")
ax.set_title("Effectifs avant et après création des classes rares (rouge)")
ax.legend()
plt.tight_layout()
fig.savefig(FIG_DIR / "p1_train_reduit.png", dpi=150, bbox_inches="tight")
plt.show()

# --- Sauvegarde : indices + configuration, pour que les Parties 2 à 7 utilisent EXACTEMENT les mêmes images
CONFIG_JEU_REDUIT = {
    "seed": SEED,
    "classes_rares": [int(c) for c in CLASSES_RARES],
    "noms_classes_rares": [CLASSES[c] for c in CLASSES_RARES],
    "taux_rarete": TAUX_RARETE,
    "fraction_autres": FRACTION_AUTRES,
    "effectifs_train_reduit": n_reduit.tolist(),
    "n_total": int(len(IDX_TRAIN_REDUIT)),
    "md5_indices": EMPREINTE_REDUIT,
    "md5_pathmnist_npz": md5,
}
np.savez(ART_DIR / "train_reduit_indices.npz", idx_train_reduit=IDX_TRAIN_REDUIT, idx_retires=IDX_RETIRES)
with open(ART_DIR / "config_jeu_reduit.json", "w") as f:
    json.dump(CONFIG_JEU_REDUIT, f, indent=2, ensure_ascii=False)
print(f"\nSauvegardé : {ART_DIR / 'train_reduit_indices.npz'}")
print(f"Sauvegardé : {ART_DIR / 'config_jeu_reduit.json'}")

# --- Aperçu des images rares conservées (ce sont les SEULES que le DDPM verra pour ces classes)
fig, axes = plt.subplots(len(CLASSES_RARES), 12, figsize=(12, 1.3 * len(CLASSES_RARES)), squeeze=False)
rng = np.random.default_rng(SEED)
for i, c in enumerate(CLASSES_RARES):
    idx_c = np.flatnonzero(y_train_reduit == c)
    choix = rng.choice(idx_c, size=min(12, len(idx_c)), replace=False)
    for j in range(12):
        axes[i, j].axis("off")
        if j < len(choix):
            axes[i, j].imshow(X_train_reduit[choix[j]], interpolation="nearest")
    axes[i, 0].text(-3, 14, f"{c} {CLASSES_COURT[c]}", ha="right", va="center", fontsize=9)
fig.suptitle("Images réelles conservées pour les classes rares (train réduit)")
plt.tight_layout()
fig.savefig(FIG_DIR / "p1_classes_rares_conservees.png", dpi=150, bbox_inches="tight")
plt.show()
```

**Explication — Cellule 8**

1. **Rôle.** Construire le **jeu d'entraînement réduit** : on garde seulement `TAUX_RARETE` des images des classes rares choisies (et `FRACTION_AUTRES` des autres), de façon parfaitement reproductible, puis on sauvegarde les indices et la configuration.
2. **Pourquoi.** C'est la base commune de toutes les expériences : le DDPM **et** les classifieurs A, B et C seront entraînés sur exactement ces images réelles. Seule différence entre A, B et C : ce que l'on ajoute (rien, de l'augmentation classique, ou des images synthétiques). Toute différence de performance pourra donc être attribuée à cet ajout, et non à un changement de données.
3. **Paramètres importants.**
   - `seed` combinée au numéro de classe → mêmes images gardées à chaque exécution, chez chaque membre du groupe ;
   - sous-ensembles **emboîtés** : si l'on compare plus tard 1 % et 5 %, les images à 1 % sont incluses dans celles à 5 % ;
   - `md5_indices` : une empreinte courte ; si deux membres obtiennent la même, ils ont exactement le même jeu réduit.
4. **Résultat attendu.** Un tableau avant/après où seules les classes rares sont fortement réduites, un graphique en échelle log, deux fichiers sauvegardés et un aperçu des images rares conservées.
5. **Erreurs fréquentes.**
   - **La plus grave :** entraîner le DDPM sur le train **complet**. Il aurait alors vu 100 % des images des classes rares, et ses images synthétiques apporteraient des informations que le classifieur réduit n'est pas censé avoir : c'est une fuite de données qui rendrait l'expérience C artificiellement favorable.
   - Utiliser les images retirées (`IDX_RETIRES`) comme validation supplémentaire ou pour le filtre : elles sont exclues de toute la suite.
   - Réduire aussi la validation et le test : ils restent **intacts**, pour mesurer les performances sur la distribution naturelle.
6. **À l'oral.** « Notre jeu réduit est défini par une graine et sauvegardé sous forme d'indices. Le générateur et les trois classifieurs partent des mêmes images réelles ; la seule variable de l'expérience est la nature des données ajoutées. »

## Synthèse de la Partie 1 et prochaine étape

**À rédiger à partir de vos sorties** (ne pas compléter avant d'avoir exécuté) :
- tailles des partitions et résultat du contrôle MD5 / doublons ;
- ratio de déséquilibre et entropie normalisée du train officiel ;
- classes rares retenues, taux de rareté et justification ;
- effectifs du jeu réduit et empreinte `md5_indices`.

**Fichiers produits** (dans `/kaggle/working/medsynth/`) : `figures/p1_*.png`, `artefacts/stats_pixels_train.json`, `artefacts/regles_partitions.json`, `artefacts/train_reduit_indices.npz`, `artefacts/config_jeu_reduit.json`.

**Partie 2 (DDPM inconditionnel)** : elle relira `train_reduit_indices.npz` pour entraîner le générateur **uniquement** sur le train réduit.
