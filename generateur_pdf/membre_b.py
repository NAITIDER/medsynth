from common import *

b = Builder()
page_de_garde(
    b, "B", "souhaib", "Modèles de diffusion et génération d'images",
    "Tu construis le générateur du projet : calendrier de bruit, U-Net, DDPM inconditionnel de référence, DDPM "
    "conditionnel par embedding de classe et Classifier-Free Guidance. Tu es sur le chemin critique : ton "
    "checkpoint conditionnel et tes lots synthétiques alimentent le filtre de siham, puis l'expérience C de "
    "yassine. Tout ton code se teste sans attendre personne ; seuls les entraînements longs attendent les indices "
    "définitifs du train réduit (S1-J2).",
    [["`medsynth/diffusion.py`, `medsynth/unet.py` testés", "siham, yassine", "S1-J5"],
     ["`ckpt/ddpm_uncond_v01_best.pt` + grille", "siham, notebook final", "S2-J1"],
     ["`ckpt/ddpm_cond_v01_best.pt` + `generer()`", "siham", "S2-J5"],
     ["lots `synth_ddpm_cond_v01_w{w}_s0.npz` (balayage de w)", "siham", "S2-J5 à S3-J1"],
     ["lot final + schéma d'architecture annoté", "siham, puis yassine", "S3-J1 / S3-J3"]])

equipe(b, "souhaib (B)")

b.h1("2. Objectifs de ta partie")
b.ol(["Implémenter un DDPM correct et testé (processus avant, perte de prédiction du bruit, échantillonnage ancestral).",
      "Entraîner un DDPM **inconditionnel** de référence sur le train réduit (exigence A de la fiche).",
      "Entraîner un DDPM **conditionnel** dont l'embedding de classe est injecté dans les blocs du U-Net (exigence B).",
      "Réaliser l'amélioration obligatoire (exigence C) : **Classifier-Free Guidance**, avec un balayage de l'échelle w pour étudier le compromis fidélité/diversité. Secours : pondération des classes rares.",
      "Générer et livrer les lots synthétiques au format du contrat, avec des métadonnées qui permettent de tout reproduire.",
      "Justifier devant le professeur le calendrier de bruit, le nombre de pas et l'architecture."])

b.h1("3. Bases théoriques du DDPM")
b.h2("3.1 Processus avant (bruitage)")
b.p("On fixe T pas et une suite de variances β₁ < … < β_T. Chaque pas ajoute un peu de bruit gaussien :")
b.code('''
q(x_t | x_{t-1}) = N( sqrt(1 - β_t) · x_{t-1} ,  β_t · I )
α_t = 1 - β_t        ᾱ_t = α_1 · α_2 · … · α_t
''')
b.p("Propriété clé : on peut bruiter directement x₀ jusqu'au pas t, sans passer par les pas intermédiaires. C'est "
    "ce qui rend l'entraînement rapide : on tire un t au hasard par image.")
b.code('''
q(x_t | x_0) = N( sqrt(ᾱ_t) · x_0 ,  (1 - ᾱ_t) · I )
x_t = sqrt(ᾱ_t) · x_0 + sqrt(1 - ᾱ_t) · ε ,   ε ~ N(0, I)
''')
b.p("Quand ᾱ_T ≈ 0, x_T est presque un bruit pur indépendant de x₀ : c'est le point de départ de la génération.")
b.h2("3.2 Fonction de perte : prédire le bruit")
b.p("Le réseau ε_θ(x_t, t, c) reçoit l'image bruitée, le pas t et (cas conditionnel) la classe c, et prédit le "
    "bruit ε qui a été ajouté. Ho et al. (2020) montrent que la borne variationnelle se réduit, à des poids près, "
    "à une erreur quadratique sur ε ; ils utilisent la version non pondérée, plus stable :")
b.code('''
L_simple = E_{x_0, c, t ~ U{1..T}, ε} [ || ε - ε_θ( sqrt(ᾱ_t) x_0 + sqrt(1 - ᾱ_t) ε , t , c ) ||² ]
''')
b.p("Pourquoi ε plutôt que x₀ : la cible a toujours la même échelle (variance 1) quel que soit t, ce qui facilite "
    "l'apprentissage, et c'est la paramétrisation de référence de la fiche (« perte de prédiction du bruit »).")
b.h2("3.3 Échantillonnage ancestral")
b.code('''
x_T ~ N(0, I)
pour t = T, …, 1 :
    z ~ N(0, I) si t > 1, sinon z = 0
    x_{t-1} = 1/sqrt(α_t) · ( x_t - β_t / sqrt(1 - ᾱ_t) · ε_θ(x_t, t, c) ) + σ_t · z
    avec σ_t² = β_t   (ou β̃_t = β_t · (1 - ᾱ_{t-1}) / (1 - ᾱ_t) ; les deux sont valables)
retourner clamp(x_0, -1, 1)
''')
b.h2("3.4 Calendrier de bruit et nombre de pas : choix à justifier")
b.table([["Choix", "Valeur proposée", "Justification", "Alternative testée si le temps le permet"],
         ["Nombre de pas T", "1000", "valeur de Ho et al. ; avec le calendrier linéaire, ᾱ_T est de l'ordre de 4·10⁻⁵, x_T est donc pratiquement du bruit pur", "génération en 100 à 250 pas (sous-échantillonnage DDIM) pour accélérer les gros lots"],
         ["Calendrier", "linéaire, β de 1e-4 à 0,02", "référence documentée, utilisée sur CIFAR-10 en 32 px, résolution proche de la nôtre", "cosinus (Nichol et Dhariwal, 2021), qui détruit l'information plus progressivement ; à comparer sur les grilles et sur la fidélité mesurée par siham"],
         ["σ_t", "σ_t² = β_t", "choix simple de Ho et al.", "β̃_t"]],
        [2.6, 3, 6.4, 5])
b.note("Affiche la courbe de ᾱ_t et une grille d'une même image bruitée à t = 0, 100, 250, 500, 750, 1000 : "
       "c'est la figure qui justifie le calendrier à l'oral.")

b.h1("4. Architecture U-Net et conditionnement")
b.h2("4.1 U-Net pour du 28 × 28")
b.p("Le U-Net prédit un tenseur de même taille que son entrée. Son encodeur réduit la résolution pour capter le "
    "contexte global (texture du tissu), son décodeur la remonte, et les connexions de saut transmettent les détails "
    "fins. 28 se divise deux fois par 2 : trois niveaux 28 → 14 → 7, sans rembourrage.")
b.table([["Niveau", "Résolution", "Canaux", "Blocs", "Attention"],
         ["entrée", "28 × 28", "3 → 64", "convolution 3 × 3", "non"],
         ["encodeur 1", "28 × 28", "64", "2 ResBlocks, puis sous-échantillonnage (convolution pas 2)", "non"],
         ["encodeur 2", "14 × 14", "128", "2 ResBlocks, puis sous-échantillonnage", "non"],
         ["encodeur 3", "7 × 7", "128", "2 ResBlocks", "oui (self-attention, 4 têtes)"],
         ["milieu", "7 × 7", "128", "ResBlock, attention, ResBlock", "oui"],
         ["décodeur 3 à 1", "7 → 14 → 28", "128, 128, 64", "concaténation du saut, 2 ResBlocks, sur-échantillonnage (plus proche voisin + convolution)", "oui à 7 × 7"],
         ["sortie", "28 × 28", "64 → 3", "GroupNorm, SiLU, convolution 3 × 3 initialisée à zéro", "non"]],
        [2.6, 2.3, 2.3, 7.3, 2.5])
b.p("ResBlock : GroupNorm(8) → SiLU → convolution 3 × 3 → ajout de l'embedding projeté → GroupNorm → SiLU → "
    "dropout 0,1 → convolution 3 × 3, plus le raccourci. Compte les paramètres avec `sum(p.numel() for p in "
    "unet.parameters())` et note-le dans la configuration ; réduis `canaux_base` à 32 si l'entraînement est trop lent.")
b.h2("4.2 Embedding du temps et de la classe")
b.code('''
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
''')
b.p("Dans chaque ResBlock, `emb` passe par SiLU et une couche linéaire vers le nombre de canaux du bloc, puis "
    "s'ajoute comme un biais par canal à la carte de features. C'est « l'embedding de classes injecté dans les "
    "blocs » demandé par la fiche : la classe agit à toutes les résolutions, pas seulement à l'entrée. Variante "
    "possible (à mentionner, pas obligatoire) : modulation échelle + décalage, comme FiLM / AdaGN.")
b.h2("4.3 Classifier-Free Guidance (amélioration retenue)")
b.p("On entraîne **un seul** réseau à la fois conditionnel et inconditionnel : avec une probabilité p = 0,1, le "
    "label de l'exemple est remplacé par la classe nulle (9). À la génération, on combine les deux prédictions :")
b.code('''
ε̂ = (1 + w) · ε_θ(x_t, t, c) - w · ε_θ(x_t, t, ∅)
w = 0 : conditionnel pur
w > 0 : on pousse vers ce qui distingue la classe c (plus fidèle, moins divers)
''')
b.p("Implémentation : on double le batch (`x` répété, labels `[c, ∅]`), un seul passage avant, puis on sépare. "
    "Coût : deux fois plus de calcul par pas de génération, aucun coût en entraînement.")
b.note("**Secours prévu par la fiche :** si la guidance ne donne rien d'exploitable, l'amélioration devient la "
       "pondération des classes rares : sur-échantillonnage des classes rares dans le DataLoader du DDPM "
       "(`WeightedRandomSampler`), et comparaison avec le modèle non pondéré. Décision à prendre au plus tard S3-J1.")

b.h1("5. Implémentation")
b.h2("5.1 Module `diffusion.py`")
b.code('''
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
''')
b.h2("5.2 DDPM inconditionnel (`02_ddpm_uncond.ipynb`)")
b.ol(["Clonage du code, chargement `charger_split(\"train_reduit\")`, vérification `md5_indices`.",
      "`UNet(n_classes=None)`, `PlanningBruit.lineaire()`, configuration `configs/ddpm_uncond_v01.yaml`.",
      "Boucle d'entraînement (5.4), checkpoints toutes les 5 000 itérations et en fin de session.",
      "Grille de 100 échantillons (graine 0), courbe de perte entraînement et validation.",
      "Livrable : `ckpt/ddpm_uncond_v01_best.pt`, `figures/p2_grille_uncond.png`."])
b.p("Rôle dans le projet : référence de qualité visuelle et base de comparaison. Il ne produit pas de labels, donc "
    "il ne sert pas à l'expérience C ; siham compare sa distance de Fréchet à celle du modèle conditionnel.")
b.h2("5.3 DDPM conditionnel (`03_ddpm_cond_cfg.ipynb`)")
b.ol(["Même notebook de base, `UNet(n_classes=9)`, `p_nul = 0.1`.",
      "Entraînement long (2 à 3 sessions Kaggle avec reprise depuis checkpoint).",
      "Grille 9 × 10 par classe à w = 0, à placer à côté de la grille réelle de la Partie 1 (même disposition).",
      "Balayage w ∈ {0 ; 0,5 ; 1 ; 2 ; 3 ; 5} : 200 images par classe et par w, même graine.",
      "Lot final à la valeur de w choisie avec siham."])
b.h2("5.4 Boucle d'entraînement et paramètres")
b.table([["Paramètre", "Valeur de départ", "Remarque"],
         ["Optimiseur", "AdamW, lr 2e-4, weight decay 0", "warm-up linéaire sur 1 000 itérations"],
         ["Batch", "128", "256 si la mémoire du T4 le permet"],
         ["Précision", "mixte (`torch.autocast` float16 + `GradScaler`)", "≈ 2 × plus rapide sur T4"],
         ["Gradient", "clipping de norme 1,0", "stabilité"],
         ["EMA des poids", "décroissance 0,9995, mise à jour à chaque itération", "on échantillonne toujours avec les poids EMA"],
         ["Durée", "à fixer après mesure du débit (itérations/s) au test rapide", "viser au moins 50 000 itérations pour le conditionnel ; noter la durée réelle"],
         ["Validation", "perte sur 2 000 images de val, t et bruit fixés par graine, toutes les 2 000 itérations", "comparable d'un point à l'autre ; sert au choix de `_best.pt`"],
         ["Échantillons de contrôle", "grille 9 × 8, graine fixe, toutes les 10 000 itérations", "suivi visuel"],
         ["Données", "`train_reduit` uniquement, `PathMNISTDataset` sans augmentation (option : symétries)", "jamais le train complet"]],
        [3.2, 6.4, 7.4])
b.code('''
for x0, y in chargeur:                                   # x0 f32 (B,3,28,28) [-1,1], y int64
    with torch.autocast("cuda", dtype=torch.float16):
        perte = perte_ddpm(unet, x0.cuda(), y.cuda(), planning, p_nul=cfg["p_nul"])
    optim.zero_grad(set_to_none=True)
    scaler.scale(perte).backward(); scaler.unscale_(optim)
    nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
    scaler.step(optim); scaler.update(); ema.update(unet); pas += 1
    if pas % 5000 == 0: sauver_checkpoint(...)            # format du contrat
''')
b.h2("5.5 Contraintes GPU Kaggle")
b.ul(["Accélérateur GPU T4 ou P100, une seule carte (pas de multi-GPU, inutile ici).",
      "Une session est limitée en durée et le quota GPU hebdomadaire est partagé entre toutes tes sessions : vérifie les valeurs actuelles dans les paramètres de ton compte Kaggle et note-les dans le registre.",
      "Lancer les runs longs en *Save Version > Save & Run All* (exécution en arrière-plan, sorties conservées).",
      "Reprise : le notebook cherche le dernier `ckpt/ddpm_cond_v01_ep*.pt` dans `medsynth-ckpt` et repart de `pas`, `etat_optim`, `etat_ema`.",
      "Si ton quota est épuisé, yassine ou siham lancent une session de reprise sur leur compte (même commit, même config)."])

b.h1("6. Tests rapides avant l'entraînement complet")
b.p("Tous ces tests tournent en moins de 10 minutes au total. Aucun entraînement long ne démarre avant qu'ils soient verts.")
b.table([["#", "Test", "Comment", "Résultat attendu"],
         ["T1", "Formes", "`unet(x, t, y)` avec x (8,3,28,28)", "sortie (8,3,28,28), float32, sans NaN"],
         ["T2", "Calendrier", "tracer ᾱ_t", "décroissant, ᾱ_1 ≈ 1, ᾱ_T proche de 0"],
         ["T3", "Forme fermée", "10 000 tirages de `q_sample` sur un x₀ constant", "moyenne ≈ sqrt(ᾱ_t)·x₀, variance ≈ 1 − ᾱ_t"],
         ["T4", "Surapprentissage", "un batch fixe de 64 images, 1 000 itérations", "la perte baisse nettement et régulièrement (sinon bug dans `q_sample` ou la cible)"],
         ["T5", "Échantillonnage", "U-Net non entraîné, T = 50", "images finies dans [-1, 1], forme correcte"],
         ["T6", "Mini-entraînement", "jeu provisoire, 3 000 itérations, `canaux_base=32`", "grilles qui ressemblent vaguement à des tissus (couleurs H&E)"],
         ["T7", "Conditionnement", "même bruit initial, deux labels différents", "deux images différentes ; avec labels identiques, images identiques"],
         ["T8", "Guidance", "w = 0 contre w = 3 sur le mini-modèle", "le code tourne ; w = 3 change visiblement les images"],
         ["T9", "Reproductibilité", "`generer(seed=0)` deux fois", "tableaux uint8 strictement égaux"],
         ["T10", "Checkpoint", "sauver, recharger, regénérer", "sorties identiques ; clés du contrat présentes"],
         ["T11", "Format de lot", "`np.load(lot)`", "`images` uint8 (N,28,28,3), `labels` int64 (N,), JSON complet"],
         ["T12", "Débit", "100 itérations chronométrées", "itérations/s notées : elles fixent la durée du run long"]],
        [1.0, 2.8, 5.9, 7.3])
b.code('''
# tests/test_diffusion.py (extrait)
def test_conditionnement_change_la_sortie():
    unet = UNet(canaux_base=32, n_classes=9).eval(); pl = PlanningBruit.lineaire(T=50)
    a, _ = generer(unet, pl, classes=[2], n_par_classe=4, n_pas=50, seed=0, device="cpu")
    b, _ = generer(unet, pl, classes=[7], n_par_classe=4, n_pas=50, seed=0, device="cpu")
    assert a.dtype == np.uint8 and a.shape == (4, 28, 28, 3)
    assert not np.array_equal(a, b)
''')

b.h1("7. Génération et sauvegarde des images synthétiques")
b.ol(["Charger `ckpt/ddpm_cond_v01_best.pt` avec `charger_generateur` (poids EMA).",
      "Balayage : `generer(classes=range(9), n_par_classe=200, w=w, seed=0)` pour chaque w ; un fichier par w.",
      "Lot final : uniquement les classes rares, `n_par_classe = ceil(n_requis_par_classe / (1 − taux_rejet_mesuré))` avec une marge de 20 %. `n_requis_par_classe` vient de yassine (README), le taux de rejet de siham.",
      "Génération par batch de 500, graine du lot dans le JSON, durée mesurée (`duree_s`).",
      "Vérifier T11, calculer le MD5 du `.npz`, l'ajouter au dataset `medsynth-synth` et au registre du README."])
b.code('''
images, labels = generer(unet, planning, classes=CLASSES_RARES, n_par_classe=n, w=w_choisi,
                         n_pas=1000, seed=0, batch=500)
nom = f"synth_ddpm_cond_v01_w{w_choisi}_s0"
np.savez_compressed(SYNTH_DIR / f"{nom}.npz", images=images, labels=labels)
json.dump({"checkpoint": "ckpt/ddpm_cond_v01_best.pt", "w": w_choisi, "n_pas": 1000, "seed": 0,
           "n_par_classe": n, "classes": CLASSES_RARES, "md5_indices": cfg["md5_indices"],
           "date": str(date.today()), "duree_s": duree},
          open(SYNTH_DIR / f"{nom}.json", "w"), indent=2)
''')
b.p("Chronomètre d'abord 100 images à 1 000 pas : si le lot final est trop long, utilise un sous-échantillonnage "
    "des pas (DDIM, 250 pas), en l'écrivant dans `n_pas` et dans le rapport. Ne change pas de méthode entre le "
    "balayage de w et le lot final.")

b.h1("8. Checkpoints, métadonnées et interfaces attendus par les autres")
b.table([["Livrable", "Format exact", "Pour qui", "Quand"],
         ["`diffusion.py`, `unet.py`", "signatures du contrat ; `generer` et `charger_generateur` importables sans GPU", "siham (intégration à blanc I1)", "S1-J5"],
         ["`ckpt/ddpm_uncond_v01_best.pt`", "dict du contrat, `modele=\"ddpm_uncond\"`", "siham (distance de Fréchet de référence)", "S2-J1"],
         ["`ckpt/ddpm_cond_v01_ep*.pt` intermédiaires", "dict du contrat", "siham (premières mesures)", "dès S2-J3"],
         ["`ckpt/ddpm_cond_v01_best.pt`", "dict du contrat, `etat_ema` obligatoire", "siham", "S2-J5"],
         ["Lots du balayage de w", "`synth_ddpm_cond_v01_w{w}_s0.npz` + `.json`", "siham", "S2-J5 à S3-J1"],
         ["Lot final", "`synth_ddpm_cond_v01_w{w_choisi}_s1.npz` + `.json` (graine 1, distincte du balayage)", "siham, puis yassine", "S3-J1"],
         ["Grilles et schéma", "`figures/p2_*.png`, `p3_*.png`, `p4_*.png`, schéma U-Net annoté", "notebook final", "S3-J3"]],
        [4.2, 6.2, 3.8, 2.8])

b.h1("9. Tâches, statut et dépendances")
b.h2("9.1 Tâches dans l'ordre")
b.table([["#", "Tâche", "Statut", "Début", "Fin visée"],
         ["B1", "Valider le contrat v1.0 (signatures `generer`, format des lots et checkpoints)", "[INDÉPENDANTE]", "S1-J1", "S1-J1"],
         ["B2", "`PlanningBruit`, `q_sample`, `perte_ddpm`, tests T2-T3", "[INDÉPENDANTE]", "S1-J1", "S1-J2"],
         ["B3", "`unet.py` (temps + classe), tests T1, T4", "[INDÉPENDANTE]", "S1-J1", "S1-J3"],
         ["B4", "`p_sample`, `generer` avec guidance, tests T5, T7-T11", "[INDÉPENDANTE]", "S1-J2", "S1-J4"],
         ["B5", "Mini-entraînement T6 et mesure du débit T12 (jeu provisoire)", "[INDÉPENDANTE]", "S1-J3", "S1-J4"],
         ["B6", "DDPM inconditionnel sur le train réduit définitif", "[DÉPENDANTE]", "S1-J3", "S2-J1"],
         ["B7", "DDPM conditionnel, run long avec reprise", "[DÉPENDANTE]", "S1-J4", "S2-J5"],
         ["B8", "Balayage de w et livraison des lots", "[PARALLÈLE]", "S2-J5", "S3-J1"],
         ["B9", "Choix de w avec siham, lot final", "[INTÉGRATION]", "S3-J1", "S3-J1"],
         ["B10", "Schéma d'architecture, grilles finales, rédaction des parties 2 à 4", "[PARALLÈLE]", "S2-J1", "S4-J2"]],
        [0.8, 8.4, 2.8, 1.5, 1.5])
b.h2("9.2 Tes dépendances envers yassine (A) et siham (C)")
b.table([["Tâche", "Responsable externe", "Livrable attendu", "Statut", "Ce que tu fais pendant l'attente"],
         ["B6, B7 runs longs", "yassine (A)", "`train_reduit_indices.npz` + `config_jeu_reduit.json` définitifs dans `medsynth-artefacts` ; levée S1-J2", "[DÉPENDANTE]", "B2 à B5 sur un jeu provisoire (`[7, 8]` à 5 %, marqué `PROVISOIRE`, construit avec la cellule 8) ; aucun résultat de ce jeu n'est rapporté"],
         ["Chargement des données", "yassine (A)", "`data.py` (S1-J3)", "[PARALLÈLE]", "charger le `.npz` directement avec les conventions du contrat, puis remplacer par `charger_split`"],
         ["Taille du lot final", "yassine (A) et siham (C)", "`n_requis_par_classe` (S2-J2) et taux de rejet mesuré au balayage (S3-J1)", "[DÉPENDANTE]", "préparer le notebook de génération paramétré"],
         ["B9 choix de w", "siham (C)", "`results/qualite_*.csv` par w : taux d'acceptation du filtre, diversité, distances au plus proche voisin ; levée S3-J1", "[INTÉGRATION]", "grilles par w, rédaction de la partie guidance"],
         ["Contrôle du conditionnement", "siham (C)", "`clf_filtre` gelé (S1-J5) pour mesurer si les images d'une classe sont reconnues", "[PARALLÈLE]", "contrôle visuel (T7) en attendant"]],
        [2.5, 2.5, 5.2, 2.6, 4.2])
b.p("**Règle de choix de w, fixée à l'avance pour éviter de choisir « à l'œil » :** parmi les w testés, on retient "
    "celui qui maximise le taux d'acceptation du filtre (mesuré avec `clf_filtre`) sur les classes rares, à "
    "condition que la diversité intra-classe reste au moins à 80 % de celle des images réelles et que le taux de "
    "quasi-copies ne dépasse pas celui de w = 0. La fidélité finale est ensuite mesurée par `clf_eval`, distinct, "
    "pour ne pas évaluer avec l'outil qui a servi à choisir.")

b.h1("10. Ton planning personnel")
b.table([["Semaine", "Objectifs", "Livrables", "Point de contrôle"],
         ["S1", "B1 à B5, lancement B6 (J3) et B7 (J4)", "modules testés, débit mesuré", "J5 : intégration à blanc avec `generer()`"],
         ["S2", "B6 terminé, B7 en sessions successives", "`ddpm_uncond_v01_best.pt` (J1), `ddpm_cond_v01_best.pt` (J5)", "J5 : premier vrai lot w = 0"],
         ["S3", "B8, B9, B10", "lots par w, lot final, schéma U-Net", "J1 : w choisi et lot livré"],
         ["S4", "B10, relecture, répétition", "grilles finales, parties 2 à 4 du notebook", "J4 : répétition"]],
        [1.5, 4.5, 6, 5])

contrat(b, "11")
planning(b, "12")
coordination(b, "13")

b.h1("14. Checklist de validation")
b.check(["Tests T1 à T12 verts et `tests/test_diffusion.py` dans le dépôt",
         "Courbe ᾱ_t et grille de bruitage progressif produites (justification du calendrier)",
         "DDPM inconditionnel et conditionnel entraînés sur le **train réduit** (`md5_indices` dans chaque checkpoint)",
         "Échantillonnage avec les poids EMA, graine écrite dans chaque JSON de lot",
         "Grille 9 × 10 par classe à côté de la grille réelle de la Partie 1",
         "Balayage de w livré, w choisi selon la règle écrite (pas sur le test)",
         "Lot final au format du contrat, MD5 dans le registre, durée de génération notée",
         "Configurations YAML et commit Git dans chaque checkpoint",
         "Schéma d'architecture annoté (niveaux, canaux, injection de l'embedding, guidance)",
         "Tu sais expliquer `filtrer()` (siham) et le protocole A/B/C (yassine)"])

b.h1("15. Ta contribution à la soutenance")
b.p("**Bloc 2 (≈ 7 minutes) :** processus avant et forme fermée, perte de prédiction du bruit, échantillonnage, "
    "calendrier et nombre de pas justifiés, U-Net annoté, injection de l'embedding de classe, Classifier-Free "
    "Guidance, grilles réelles contre synthétiques par classe, effet de w sur les images.")
b.p("**Interfaces à savoir expliquer :** `generer()` et le format des lots (ce que reçoit siham), pourquoi le DDPM "
    "est entraîné sur le train réduit (lien avec la fuite de données de yassine).")
b.p("**Questions que tu dois maîtriser :**")
b.ul(["Pourquoi prédire ε plutôt que x₀ ? Que devient la borne variationnelle avec cette paramétrisation ?",
      "Pourquoi T = 1000 ? Que se passerait-il avec 100 pas à l'entraînement ? Linéaire ou cosinus à 28 px ?",
      "À quoi sert l'EMA ? Comment avez-vous jugé que l'entraînement était suffisant ?",
      "Où l'embedding de classe est-il injecté ? Pourquoi l'additionner à l'embedding de temps ?",
      "Expliquez la formule de la CFG. Pourquoi faut-il abandonner le label à l'entraînement ? Pourquoi p = 0,1 ?",
      "Que montre le balayage de w sur le compromis fidélité/diversité ? Sur quelles données avez-vous choisi w ?",
      "Le modèle a-t-il mémorisé des images des classes rares ? (lien avec l'analyse des plus proches voisins de siham)"])

construire("/mnt/project-files/medsynth/MedSynth_Plan_Membre_B.pdf", "MedSynth — Plan de travail du membre B (souhaib)", b)
print("ok B")
