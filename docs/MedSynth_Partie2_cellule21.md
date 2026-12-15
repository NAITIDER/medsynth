## Cellule 21 — Choix de l'échantillonneur : d'où vient la saturation de DDIM ?

> **Nouvelle session Kaggle ?** Exécuter d'abord **les cellules 9 à 14 seulement** (quelques minutes, elles redéfinissent les fonctions et le schedule). **Ne pas relancer les cellules 15 à 20**, et surtout pas la 16 (entraînement de 8 h).
> Le fichier `A_ema.pt` doit être accessible : soit dans `/kaggle/working/medsynth/checkpoints/` (même session), soit en ajoutant la sortie de la version qui a entraîné le modèle : *Add Input → Your Work → Notebooks → ce notebook (onglet Output)*.
> Les fonctions `diagnostics` et `mosaique` des cellules 19-20 sont recopiées ici, donc pas besoin de relancer ces cellules.
> Durée estimée sur T4 : environ 10 minutes (le DDPM 1000 pas représente l'essentiel).

```python
# =====================================================================
# Cellule 21 — Diagnostic de la saturation DDIM et choix de l'échantillonneur
# =====================================================================
# --- 0) Prérequis : fonctions des cellules 9 à 14 ---
manquants = [nom for nom in ("CFG_A", "X_train_reduit", "ALPHAS_BAR", "construire_unet", "vers_uint8",
                             "charger_modele_ema_A", "predire_eps", "_x0_et_eps", "echantillonner_ddpm")
             if nom not in globals()]
assert not manquants, (f"Variables manquantes : {manquants}. "
                       "Exécutez d'abord les cellules 9 à 14 (pas la 15 ni la 16), puis relancez cette cellule.")

# --- Copies des fonctions des cellules 19 et 20 (identiques), pour ne pas relancer ces cellules ---
def mosaique(imgs_uint8: np.ndarray, nrow: int, marge: int = 1) -> np.ndarray:
    n, h, w, c = imgs_uint8.shape
    nlig = math.ceil(n / nrow)
    out = np.full((nlig * (h + marge) - marge, nrow * (w + marge) - marge, c), 255, dtype=np.uint8)
    for i in range(n):
        r, q = divmod(i, nrow)
        out[r * (h + marge):r * (h + marge) + h, q * (w + marge):q * (w + marge) + w] = imgs_uint8[i]
    return out


def diagnostics(imgs_uint8: np.ndarray, n_paires: int = 2000, seed: int = SEED) -> dict:
    x = imgs_uint8.astype(np.float32) / 255
    gris = x.mean(-1)
    lap = (4 * gris[:, 1:-1, 1:-1] - gris[:, :-2, 1:-1] - gris[:, 2:, 1:-1]
           - gris[:, 1:-1, :-2] - gris[:, 1:-1, 2:])
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, len(x), n_paires), rng.integers(0, len(x), n_paires)
    a, b = a[a != b], b[a != b]
    return {
        **{f"moyenne {c}": x[..., k].mean() for k, c in enumerate("RGB")},
        **{f"écart-type {c}": x[..., k].std() for k, c in enumerate("RGB")},
        "texture (écart-type intra-image)": x.std(axis=(1, 2)).mean(),
        "hautes fréquences (|laplacien|)": np.abs(lap).mean(),
        "% pixels saturés (0 ou 255)": 100 * ((imgs_uint8 == 0) | (imgs_uint8 == 255)).mean(),
        "diversité (distance L2 entre 2 images)": np.sqrt(((x[a] - x[b]) ** 2).sum(axis=(1, 2, 3))).mean(),
    }


# --- Modèle EMA entraîné (A_ema.pt) ---
if "MODELE_EMA_A" not in globals():
    existe = CKPT_EMA_A.exists() or (Path("/kaggle/input").exists()
                                     and any(Path("/kaggle/input").rglob("A_ema.pt")))
    assert existe, ("A_ema.pt introuvable. Ajoutez la sortie de la version qui a entraîné le modèle : "
                    "Add Input → Your Work → Notebooks → ce notebook, puis relancez les cellules 9 à 14 et celle-ci.")
    MODELE_EMA_A = charger_modele_ema_A()

# 1) Quantité de signal restante aux tout derniers pas du schedule cosinus
for t in (999, 995, 990, 980, 950):
    ab = ALPHAS_BAR[t].item()
    print(f"alpha_bar[{t}] = {ab:.3e} | facteur d'amplification de l'erreur sur x0 : 1/sqrt(ab) = {1 / math.sqrt(ab):.1e}")


@torch.no_grad()
def echantillonner_ddim_v2(modele, x_T, n_pas=100, eta=0.0, clip_x0=True, seed=0):
    """Même DDIM que la cellule 14, avec une option pour désactiver la troncature de x0."""
    modele.eval()
    g = torch.Generator().manual_seed(seed)
    ts = np.linspace(0, T - 1, n_pas).round().astype(int)[::-1].copy()
    x = x_T.to(DEVICE)
    for k, t in enumerate(ts):
        t_prec = ts[k + 1] if k + 1 < len(ts) else -1
        ab = ALPHAS_BAR[t]
        ab_prec = ALPHAS_BAR[t_prec] if t_prec >= 0 else torch.ones((), device=DEVICE)
        eps = predire_eps(modele, x, t)
        if clip_x0:
            x0, eps = _x0_et_eps(x, eps, ab)
        else:
            x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
        sigma = eta * ((1 - ab_prec) / (1 - ab) * (1 - ab / ab_prec)).sqrt()
        x = ab_prec.sqrt() * x0 + (1 - ab_prec - sigma ** 2).clamp(min=0).sqrt() * eps
        if eta > 0 and t_prec >= 0:
            x = x + sigma * torch.randn(x.shape, generator=g).to(DEVICE)
    return vers_uint8(x).cpu().permute(0, 2, 3, 1).numpy()


# 2) Mêmes 256 bruits de départ pour toutes les variantes
N_DIAG = 256
X_T_DIAG = torch.randn((N_DIAG, 3, 28, 28), generator=torch.Generator().manual_seed(SEED + 3000))

VARIANTES = {
    "DDIM 100, eta=0, clip (actuel)": lambda: echantillonner_ddim_v2(MODELE_EMA_A, X_T_DIAG, 100, 0.0, True),
    "DDIM 100, eta=0, sans clip":     lambda: echantillonner_ddim_v2(MODELE_EMA_A, X_T_DIAG, 100, 0.0, False),
    "DDIM 100, eta=1, clip":          lambda: echantillonner_ddim_v2(MODELE_EMA_A, X_T_DIAG, 100, 1.0, True, seed=1),
    "DDIM 250, eta=0, clip":          lambda: echantillonner_ddim_v2(MODELE_EMA_A, X_T_DIAG, 250, 0.0, True),
    "DDPM 1000 (référence)":          lambda: echantillonner_ddpm(MODELE_EMA_A, N_DIAG, seed=1, bs=N_DIAG, x_T=X_T_DIAG),
}

rng = np.random.default_rng(SEED)
reel = X_train_reduit[rng.choice(len(X_train_reduit), 5000, replace=False)]
stats_reel = diagnostics(reel)

IMAGES_DIAG, lignes = {}, {}
for nom, f in VARIANTES.items():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    debut = time.perf_counter()
    IMAGES_DIAG[nom] = f()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    d = diagnostics(IMAGES_DIAG[nom])
    lignes[nom] = {
        "s / image": (time.perf_counter() - debut) / N_DIAG,
        **{f"ratio écart-type {c}": d[f"écart-type {c}"] / stats_reel[f"écart-type {c}"] for c in "RGB"},
        "ratio texture": d["texture (écart-type intra-image)"] / stats_reel["texture (écart-type intra-image)"],
        "ratio hautes fréq.": d["hautes fréquences (|laplacien|)"] / stats_reel["hautes fréquences (|laplacien|)"],
        "% saturés": d["% pixels saturés (0 ou 255)"],
    }
    print(f"✓ {nom}")

TABLE_DIAG = pd.DataFrame(lignes).T
ratios = TABLE_DIAG[[c for c in TABLE_DIAG.columns if c.startswith("ratio")]]
TABLE_DIAG["écart moyen au réel (%)"] = 100 * (ratios - 1).abs().mean(axis=1)
print(f"\nRéel (train réduit) : % pixels saturés = {stats_reel['% pixels saturés (0 ou 255)']:.4f}")
display(TABLE_DIAG.round(4))

# 3) Règle de choix fixée AVANT de regarder le résultat :
#    l'échantillonneur le plus rapide dont l'écart moyen au réel est < 10 % et dont le taux de
#    pixels saturés est < 0,2 %. Si aucun ne passe : DDPM 1000.
ok = TABLE_DIAG[(TABLE_DIAG["écart moyen au réel (%)"] < 10) & (TABLE_DIAG["% saturés"] < 0.2)]
ECHANTILLONNEUR_RETENU = ok["s / image"].idxmin() if len(ok) else "DDPM 1000 (référence)"
print(f"\n👉 Échantillonneur retenu selon la règle : {ECHANTILLONNEUR_RETENU}")
with open(ART_DIR / "choix_echantillonneur.json", "w") as f:
    json.dump({"retenu": ECHANTILLONNEUR_RETENU, "table": TABLE_DIAG.round(5).to_dict()}, f, indent=2, ensure_ascii=False)

# 4) Grilles côte à côte (32 premières images, même bruit de départ)
fig, axes = plt.subplots(1, len(IMAGES_DIAG), figsize=(4 * len(IMAGES_DIAG), 4.4))
for ax, (nom, imgs) in zip(axes, IMAGES_DIAG.items()):
    ax.imshow(mosaique(imgs[:32], nrow=8), interpolation="nearest")
    ax.set_title(nom, fontsize=9)
    ax.axis("off")
plt.tight_layout()
fig.savefig(FIG_DIR / "p2_choix_echantillonneur.png", dpi=150, bbox_inches="tight")
plt.show()
```

**Explication — Cellule 21**

1. **Rôle.** Comprendre pourquoi les échantillons DDIM de la cellule 18 sont trop contrastés et contiennent des pixels saturés, puis choisir l'échantillonneur utilisé dans la suite du projet avec une règle écrite à l'avance.
2. **Pourquoi.** La cellule 20 a montré que DDIM 100 pas donne des écarts-types de couleur environ 1,25 à 1,45 fois ceux du réel et beaucoup plus de pixels à 0 ou 255, alors que le DDPM 1000 pas est très proche du réel. Le modèle est donc bon : le défaut vient de l'échantillonneur. Hypothèse : avec le schedule cosinus, il ne reste presque plus de signal au pas t = 999 ; l'estimation de x0 y divise une petite erreur par un nombre minuscule, puis la troncature à [-1, 1] produit des valeurs extrêmes. DDIM avec η = 0 ne réinjecte pas de hasard pour corriger ; le DDPM ancestral, si.
3. **Paramètres importants.** `eta` (0 = déterministe, 1 = autant de hasard que DDPM), `clip_x0` (troncature de l'estimation de x0), `n_pas`. La règle de choix (écart < 10 %, saturation < 0,2 %) est fixée avant d'exécuter, et comparée au **train réduit**, jamais au test.
4. **Résultat attendu.** Un tableau de 5 lignes et 5 grilles. Si une variante DDIM passe la règle, on la garde (rapide) ; sinon on utilise DDPM 1000 pas, environ 10 fois plus lent.
5. **Erreurs fréquentes.** Choisir l'échantillonneur « à l'œil » sur les grilles ; comparer des variantes avec des bruits de départ différents ; régler l'échantillonneur sur le test.
6. **À l'oral.** « La perte et les contrôles montraient un modèle sain, mais DDIM produisait des images trop contrastées. Avec le même modèle et le même bruit de départ, nous avons comparé plusieurs échantillonneurs et retenu celui qui reproduit le mieux les statistiques du train réduit, selon une règle fixée à l'avance. »
