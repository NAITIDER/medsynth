"""Mise en page commune des trois plans MedSynth (reportlab)."""
import re
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                                Table, TableStyle, PageBreak, Preformatted, KeepTogether,
                                CondPageBreak)
from reportlab.platypus.tableofcontents import TableOfContents

D = "/usr/share/fonts/truetype/dejavu/"
L = "/usr/share/fonts/truetype/liberation/"
pdfmetrics.registerFont(TTFont("Sans", D + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("Sans-B", D + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Sans-I", L + "LiberationSans-Italic.ttf"))
pdfmetrics.registerFont(TTFont("Sans-BI", L + "LiberationSans-BoldItalic.ttf"))
pdfmetrics.registerFont(TTFont("Mono", D + "DejaVuSansMono.ttf"))
addMapping("Sans", 0, 0, "Sans"); addMapping("Sans", 1, 0, "Sans-B")
addMapping("Sans", 0, 1, "Sans-I"); addMapping("Sans", 1, 1, "Sans-BI")

BLEU = colors.HexColor("#1F3A5F")
BLEU_CLAIR = colors.HexColor("#E8EEF5")
GRIS = colors.HexColor("#555555")
FOND_CODE = colors.HexColor("#F4F5F7")
COUL_STATUT = {"INDÉPENDANTE": "#2E7D32", "PARALLÈLE": "#1565C0",
               "DÉPENDANTE": "#C62828", "INTÉGRATION": "#6A1B9A"}

S = {
    "corps": ParagraphStyle("corps", fontName="Sans", fontSize=9.6, leading=13.4, spaceAfter=5),
    "cell": ParagraphStyle("cell", fontName="Sans", fontSize=8.2, leading=10.6),
    "cellh": ParagraphStyle("cellh", fontName="Sans-B", fontSize=8.2, leading=10.6, textColor=colors.white),
    "h1": ParagraphStyle("h1", fontName="Sans-B", fontSize=16, leading=20, textColor=BLEU,
                         spaceBefore=6, spaceAfter=10),
    "h2": ParagraphStyle("h2", fontName="Sans-B", fontSize=12, leading=15, textColor=BLEU,
                         spaceBefore=10, spaceAfter=5),
    "h3": ParagraphStyle("h3", fontName="Sans-B", fontSize=10.2, leading=13, textColor=colors.black,
                         spaceBefore=7, spaceAfter=3),
    "puce": ParagraphStyle("puce", fontName="Sans", fontSize=9.6, leading=13.2, leftIndent=14,
                           bulletIndent=4, spaceAfter=2.5),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=7.6, leading=9.6),
    "note": ParagraphStyle("note", fontName="Sans", fontSize=9.2, leading=12.6, textColor=colors.black),
    "toc1": ParagraphStyle("toc1", fontName="Sans", fontSize=10, leading=15, leftIndent=6),
    "toc2": ParagraphStyle("toc2", fontName="Sans", fontSize=8.8, leading=12, leftIndent=24,
                           textColor=GRIS),
}


def fmt(t):
    """Échappe le texte, puis **gras**, *italique*, `code`."""
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    codes = []
    def _c(m):
        codes.append(m.group(1)); return f"\x00{len(codes) - 1}\x00"
    t = re.sub(r"`([^`]+)`", _c, t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)
    t = re.sub("\x00(\\d+)\x00", lambda m: '<font name="Mono" size="8.4" color="#8B1A1A">'
               + codes[int(m.group(1))] + "</font>", t)
    for k, c in COUL_STATUT.items():
        t = t.replace("[" + k + "]", f'<font name="Sans-B" size="6.8" color="{c}">[{k}]</font>')
    return t


def P(t, st="corps"):
    return Paragraph(fmt(t), S[st])


class Doc(BaseDocTemplate):
    def __init__(self, chemin, titre_court, **kw):
        super().__init__(chemin, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                         topMargin=2 * cm, bottomMargin=2 * cm, title=titre_court,
                         author="Équipe MedSynth", **kw)
        self.titre_court = titre_court
        fr = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("garde", [fr], onPage=lambda c, d: None),
                               PageTemplate("normal", [fr], onPage=self._pied)])
        self._n = 0

    def _pied(self, c, d):
        c.saveState()
        c.setFont("Sans", 7.8); c.setFillColor(GRIS)
        c.drawString(2 * cm, 1.2 * cm, self.titre_court)
        c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")
        c.setStrokeColor(BLEU_CLAIR); c.setLineWidth(0.8)
        c.line(2 * cm, 1.5 * cm, A4[0] - 2 * cm, 1.5 * cm)
        c.drawString(2 * cm, A4[1] - 1.3 * cm, "MedSynth — IA générative visuelle — 5e année")
        c.restoreState()

    def beforeDocument(self):
        self._n = 0

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            lvl = 0 if f.style.name == "h1" else 1
            txt = f.getPlainText()
            self._n += 1
            key = f"h{self._n}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(txt, key, level=lvl, closed=lvl > 0)
            self.notify("TOCEntry", (lvl, txt, self.page, key))


class Builder:
    def __init__(self):
        self.s = []

    def h1(self, t):
        self.s += [CondPageBreak(6 * cm), P(t, "h1")]

    def h2(self, t):
        self.s += [CondPageBreak(5.5 * cm), P(t, "h2")]

    def h3(self, t):
        self.s += [CondPageBreak(4 * cm), P(t, "h3")]

    def p(self, *ts):
        for t in ts:
            self.s.append(P(t))

    def ul(self, items):
        for it in items:
            self.s.append(Paragraph(fmt(it), S["puce"], bulletText="•"))
        self.s.append(Spacer(1, 3))

    def ol(self, items):
        for i, it in enumerate(items, 1):
            self.s.append(Paragraph(fmt(it), S["puce"], bulletText=f"{i}."))
        self.s.append(Spacer(1, 3))

    def check(self, items):
        for it in items:
            self.s.append(Paragraph(fmt(it), S["puce"], bulletText="☐"))
        self.s.append(Spacer(1, 3))

    def code(self, t):
        for ligne in t.splitlines():
            if len(ligne) > 100:
                print("LIGNE DE CODE TROP LONGUE:", len(ligne), ligne[:60])
        pre = Preformatted(t.strip("\n"), S["code"])
        tb = Table([[pre]], colWidths=[17 * cm])
        tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), FOND_CODE),
                                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#D0D4DA")),
                                ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                                ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        self.s += [tb, Spacer(1, 6)]

    def note(self, t, couleur="#FFF6E0", bord="#E0A800"):
        tb = Table([[P(t, "note")]], colWidths=[17 * cm])
        tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(couleur)),
                                ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(bord)),
                                ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 5),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        self.s += [tb, Spacer(1, 7)]

    def table(self, rows, widths):
        tot = sum(widths)
        w = [x / tot * 17 * cm for x in widths]
        data = [[Paragraph(fmt(c.replace("`", "")), S["cellh"]) for c in rows[0]]]
        data += [[Paragraph(fmt(c), S["cell"]) for c in r] for r in rows[1:]]
        tb = Table(data, colWidths=w, repeatRows=1)
        st = [("BACKGROUND", (0, 0), (-1, 0), BLEU),
              ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C2CE")),
              ("VALIGN", (0, 0), (-1, -1), "TOP"),
              ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
              ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
        for i in range(1, len(data)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#F5F8FB")))
        tb.setStyle(TableStyle(st))
        self.s += [tb, Spacer(1, 8)]

    def br(self):
        self.s.append(PageBreak())


def page_de_garde(b, lettre, nom, role, resume, livrables):
    st_t = ParagraphStyle("t", fontName="Sans-B", fontSize=26, leading=32, textColor=BLEU, alignment=TA_CENTER)
    st_s = ParagraphStyle("s", fontName="Sans", fontSize=13, leading=18, textColor=GRIS, alignment=TA_CENTER)
    st_m = ParagraphStyle("m", fontName="Sans-B", fontSize=17, leading=22, alignment=TA_CENTER)
    b.s += [Spacer(1, 3.2 * cm), Paragraph("MedSynth", st_t),
            Paragraph("Génération conditionnelle de patches histologiques par diffusion (DDPM, U-Net, PathMNIST)", st_s),
            Spacer(1, 1.6 * cm), Paragraph(f"Plan de travail — Membre {lettre}", st_m),
            Spacer(1, 0.3 * cm),
            Paragraph(f"Membre {nom} · {role}", ParagraphStyle("n", parent=st_s, fontSize=12.5, textColor=colors.black)),
            Spacer(1, 1.4 * cm)]
    tb = Table([[P(resume, "note")]], colWidths=[15 * cm])
    tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), BLEU_CLAIR), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    b.s += [tb, Spacer(1, 0.8 * cm)]
    rows = [["Livrable principal", "Destinataire", "Échéance"]] + livrables
    b.table(rows, [7, 4, 3])
    b.s += [Spacer(1, 1.2 * cm),
            Paragraph("Module IA générative visuelle — cycle ingénieur, 5e année — équipe de 3 · Kaggle, Python, PyTorch",
                      ParagraphStyle("f", parent=st_s, fontSize=9)),
            Paragraph("Version 1.0 du 11 décembre 2026 — contrat technique commun v1.0 (identique dans les trois plans)",
                      ParagraphStyle("f2", parent=st_s, fontSize=9))]
    from reportlab.platypus.doctemplate import NextPageTemplate
    b.s += [NextPageTemplate("normal"), PageBreak()]
    toc = TableOfContents()
    toc.levelStyles = [S["toc1"], S["toc2"]]
    toc.dotsMinLevel = 0
    b.s += [Paragraph("Sommaire", ParagraphStyle("h1s", parent=S["h1"])), toc, PageBreak()]


def construire(chemin, titre_court, b):
    d = Doc(chemin, titre_court)
    d.multiBuild(b.s)


# ---------------------------------------------------------------------------
# Sections communes (identiques dans les trois PDF)
# ---------------------------------------------------------------------------
def equipe(b, moi):
    b.h1("1. L'équipe et le projet en une page")
    b.p("Le projet est une chaîne de sept étapes partagée en trois responsabilités. Le seul vrai goulot est le "
        "DDPM conditionnel entraîné : tout le reste peut avancer sur des données provisoires jusqu'à sa livraison.",
        "**Question de recherche.** Des images produites par un DDPM conditionnel, puis filtrées, améliorent-elles "
        "le F1 macro et le rappel des classes rendues rares de PathMNIST, sans recopier les images d'entraînement ?")
    rows = [["Membre", "Rôle (lettre)", "Possède", "Notebooks"],
            ["yassine", "A — Données et classification",
             "train réduit et ses indices, `data.py`, ResNet-18 commun, augmentation classique, `metriques.py`, "
             "15 entraînements A/B/C, évaluation unique sur test",
             "`01_donnees`, `06_experiences_ABC`"],
            ["souhaib", "B — Modèles de diffusion",
             "calendrier de bruit, U-Net, DDPM inconditionnel, DDPM conditionnel, Classifier-Free Guidance, "
             "checkpoints, `generer()`, lots synthétiques",
             "`02_ddpm_uncond`, `03_ddpm_cond_cfg`"],
            ["siham", "C — Qualité et intégration",
             "`clf_filtre` et `clf_eval` gelés, filtre (confiance + quasi-copie), seuils sur validation, fidélité, "
             "diversité, mémorisation, analyse des échecs, notebook final",
             "`04_clf_auxiliaires`, `05_filtre_qualite`, `07_evaluation_finale`, `MedSynth_final`"]]
    b.table(rows, [2.2, 3.4, 8, 4.4])
    b.p(f"Ce document est le plan du membre **{moi}**. Les deux autres membres ont un plan de même structure ; "
        "les sections « Contrat technique », « Planning commun » et « Coordination » sont identiques dans les trois.")
    b.h2("Règles non négociables")
    b.ul(["Résolution 28 × 28 native de PathMNIST. Aucun agrandissement 28 → 64 (il n'ajoute aucune information).",
          "Le DDPM (inconditionnel et conditionnel), les classifieurs auxiliaires et les classifieurs A/B/C sont "
          "entraînés **uniquement sur le train réduit**. Les images retirées (`idx_retires`) ne servent à rien.",
          "La **validation officielle** sert à l'early stopping, aux seuils du filtre, au choix de l'échelle de "
          "guidance w et aux hyperparamètres.",
          "Le **test officiel** (centre clinique externe) est ouvert **une seule fois**, en semaine 4, après le gel "
          "de tous les checkpoints.",
          "Le classifieur qui mesure la fidélité (`clf_eval`) est **distinct** de celui du filtre (`clf_filtre`).",
          "Aucun chiffre n'est écrit à la main : tout résultat cité provient d'un fichier JSON ou CSV produit par un "
          "notebook versionné. Les images synthétiques ne sont pas déclarées utiles avant la mesure A/B/C.",
          "Les images générées sont des échantillons expérimentaux, pas des données diagnostiques validées."])
    b.h2("Ce qui existe déjà : la Partie 1")
    b.p("`MedSynth_Partie1.ipynb` (en cours chez yassine) télécharge `pathmnist.npz` officiel (Zenodo, MD5 "
        "`a8b06965200029087d5bd730944a56c1`), vérifie formes et labels, mesure le déséquilibre (ratio max/min, "
        "entropie normalisée), contrôle les doublons exacts entre partitions et construit un train réduit "
        "reproductible : graine `SEED = 42` combinée au numéro de classe, sous-ensembles emboîtés (1 % ⊂ 5 %). "
        "Elle sauvegarde `artefacts/train_reduit_indices.npz` (clés `idx_train_reduit`, `idx_retires`), "
        "`artefacts/config_jeu_reduit.json` (avec `md5_indices`), `artefacts/stats_pixels_train.json` et "
        "`artefacts/regles_partitions.json`. Le choix `CLASSES_RARES` (2 ou 3 labels) et `TAUX_RARETE` "
        "(0,01 ou 0,05) est volontairement bloqué en cellule 7 jusqu'à la lecture des effectifs réels.")


def contrat(b, n):
    b.h1(f"{n}. Contrat technique commun v1.0")
    b.p("Ce contrat est identique dans les trois plans. Il est validé par les trois membres le premier jour "
        "(S1-J1), copié dans `CONTRAT.md` et tagué `contrat-v1.0` dans Git. Toute modification passe par une "
        "pull request approuvée par les deux autres membres et un nouveau numéro de version (v1.1, v1.2…).")
    b.h2("Images, labels, partitions")
    b.table([["Élément", "Convention"],
             ["Images stockées (disque, échanges)", "`np.uint8`, forme `(N, 28, 28, 3)`, RGB, canaux en dernier, valeurs 0 à 255 (format du `.npz` officiel)"],
             ["Images dans les modèles (DDPM et classifieurs)", "`torch.float32`, forme `(B, 3, 28, 28)`, valeurs dans [-1, 1] : `x = u8 / 127.5 - 1`"],
             ["Retour en image", "`u8 = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)` puis permutation vers `(N, 28, 28, 3)`"],
             ["Statistiques de pixels", "`stats_pixels_train.json` (train officiel) : comparaisons de couleur uniquement, pas de seconde normalisation"],
             ["Labels", "`np.int64`, forme `(N,)`, valeurs 0 à 8, noms dans `constantes.CLASSES` et `CLASSES_COURT` (ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM). Le label 9 est la classe « nulle » de la guidance, interne au DDPM"],
             ["Partitions", "`train_reduit` (indices de `train_reduit_indices.npz`), `val` et `test` officiels intacts. `idx_retires` n'est jamais chargé"],
             ["Intégrité", "chaque notebook vérifie `md5_pathmnist_npz` et `md5_indices` de `config_jeu_reduit.json` au chargement (assertion bloquante)"],
             ["Graines", "données : `SEED = 42` ; A/B/C : 0, 1, 2 ; `clf_filtre` : 100 ; `clf_eval` : 200 ; génération : graine écrite dans les métadonnées du lot"],
             ["Accès au test", "`charger_split(\"test\")` lève une erreur sauf si la variable d'environnement `MEDSYNTH_TEST_AUTORISE=1` (positionnée une seule fois, S4-J1)"]],
            [4.5, 12.5])
    b.h2("Interfaces Python")
    b.p("**Données** — `medsynth/data.py` (responsable : yassine).")
    b.code('''
def charger_split(nom: Literal["train_reduit", "val", "test"],
                  racine: Path = ART_DIR) -> tuple[np.ndarray, np.ndarray]:
    """(X uint8 (N,28,28,3), y int64 (N,)). Vérifie les MD5. Refuse 'test' sans autorisation."""

def vers_tenseur(X_u8: np.ndarray) -> torch.Tensor:   # (N,28,28,3) u8 -> (N,3,28,28) f32 [-1,1]
def vers_uint8(x: torch.Tensor) -> np.ndarray:        # inverse exact

class PathMNISTDataset(torch.utils.data.Dataset):
    def __init__(self, X_u8: np.ndarray, y: np.ndarray, transform=None): ...
    def __getitem__(self, i) -> tuple[torch.Tensor, int]: ...   # (x f32 [-1,1] (3,28,28), y)
''')
    b.p("**Génération conditionnelle** — `medsynth/diffusion.py` (responsable : souhaib).")
    b.code('''
@torch.no_grad()
def generer(modele: UNet, planning: PlanningBruit, classes: Sequence[int], n_par_classe: int,
            w: float = 0.0, n_pas: int = 1000, seed: int = 0, batch: int = 500,
            device: str = "cuda") -> tuple[np.ndarray, np.ndarray]:
    """(images uint8 (N,28,28,3), labels int64 (N,)), N = len(classes) * n_par_classe.
    Guidance : eps = (1 + w) * eps(x_t, t, c) - w * eps(x_t, t, nul) ; w = 0 : conditionnel pur."""

def charger_generateur(chemin_ckpt: str, device="cuda") -> tuple[UNet, PlanningBruit]:
    """Recharge les poids EMA et le planning à partir d'un checkpoint du contrat."""
''')
    b.p("**Filtre de qualité** — `medsynth/filtre.py` (responsable : siham).")
    b.code('''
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
''')
    b.p("**Métriques** — `medsynth/metriques.py` (responsable : yassine).")
    b.code('''
def evaluer(modele: nn.Module, X_u8: np.ndarray, y: np.ndarray, batch=1024) -> dict:
    """{'f1_macro', 'exactitude', 'rappel_par_classe' [9], 'f1_par_classe' [9],
        'matrice_confusion' 9x9}"""

def sauver_resultat(res: dict, experience: str, ratio: int, graine: int, split: str,
                    **meta) -> Path:
    """Écrit results/{split}/{experience}_r{ratio}_s{graine}.json"""
''')
    b.h2("Fichiers échangés")
    b.table([["Fichier", "Producteur", "Contenu", "Consommateurs"],
             ["`artefacts/train_reduit_indices.npz` + `config_jeu_reduit.json`", "yassine",
              "`idx_train_reduit`, `idx_retires` (int64) ; classes rares, taux, effectifs, `md5_indices`", "souhaib, siham"],
             ["`ckpt/{modele}_vNN_ep{EEE}.pt`, `_best.pt`", "chaque propriétaire",
              "dict : `modele`, `version`, `epoque`, `pas`, `etat_modele`, `etat_ema`, `etat_optim`, `config`, `md5_indices`, `metrique_val`, `commit_git`", "tous"],
             ["`synth/synth_{modele}_vNN_w{w}_s{graine}.npz` + `.json`", "souhaib",
              "`images` uint8 (N,28,28,3), `labels` int64 (N,) ; JSON : `checkpoint`, `w`, `n_pas`, `seed`, `n_par_classe`, `classes`, `md5_indices`, `date`, `duree_s`", "siham"],
             ["`synth/filtre_{lot}.csv`", "siham", "une ligne par image (colonnes de `filtrer()`)", "siham, notebook final"],
             ["`synth/synth_filtre_{lot}.npz` + `.json`", "siham", "images acceptées seulement, mêmes clés ; JSON : seuils, taux de rejet par classe", "yassine"],
             ["`configs/filtre_vNN.yaml`", "siham", "seuils par classe et leur justification (quantile, précision visée)", "tous"],
             ["`results/{val|test}/{exp}_r{ratio}_s{graine}.json`", "yassine",
              "`experience`, `ratio_synth`, `graine`, `split`, métriques, `checkpoint`, `lot_synth`, `md5_indices`", "siham"],
             ["`results/qualite_{lot}.csv`", "siham", "fidélité, diversité, distance de Fréchet, distances au plus proche voisin, par classe", "souhaib, notebook final"]],
            [5, 2.2, 7.3, 2.5])
    b.p("`ratio_synth` = nombre d'images synthétiques ajoutées par classe rare, divisé par le nombre d'images "
        "réelles gardées pour cette classe. Valeurs prévues : 1, 3 et 10 (0 pour A et B).")
    b.h2("Dépôt, artefacts et nommage")
    b.code('''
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
''')
    b.ul(["**Dans Git :** code, YAML, `CONTRAT.md`, notebooks sans sorties lourdes, `results/`, figures finales, `config_jeu_reduit.json`.",
          "**Hors Git (`.gitignore` : `*.pt`, `*.npz`, `data/`, `ckpt/`, `synth/`) :** `pathmnist.npz`, checkpoints, lots synthétiques, `train_reduit_indices.npz`. Ils vivent dans trois datasets Kaggle privés partagés entre les trois comptes : `medsynth-artefacts` (yassine), `medsynth-ckpt` et `medsynth-synth` (souhaib et siham). Chaque notebook les ajoute via *Add Input*.",
          "**Version de modèle `vNN` :** incrémentée à chaque changement de configuration ; configuration dans `configs/{modele}_vNN.yaml`.",
          "**Checkpoints :** `{modele}_vNN_ep{EEE}.pt` toutes les 10 époques, `{modele}_vNN_best.pt` pour le meilleur sur validation. Modèles : `ddpm_uncond`, `ddpm_cond`, `clf_filtre`, `clf_eval`, `clf_A`, `clf_B`, `clf_C` (A/B/C : `clf_C_v01_r3_s1_best.pt`).",
          "**Versions de dataset Kaggle :** message = fichier ajouté + hash du commit Git.",
          "**Branches :** `main` protégée, une branche par membre (`yassine/…`, `souhaib/…`, `siham/…`), fusion par pull request relue par un autre membre, `pytest -q tests/` vert avant fusion."])
    b.p("Dans un notebook Kaggle (Internet activé, jeton GitHub rangé dans *Add-ons > Secrets*) :")
    b.code('''
from kaggle_secrets import UserSecretsClient
jeton = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone -q https://{jeton}@github.com/<compte>/medsynth.git /kaggle/working/medsynth_code
!cd /kaggle/working/medsynth_code && git checkout <commit>   # commit noté dans le README
import sys; sys.path.insert(0, "/kaggle/working/medsynth_code")
from medsynth.data import charger_split
''')


def planning(b, n):
    b.h1(f"{n}. Planning commun sur quatre semaines")
    b.p("Règle : tests rapides d'abord, entraînements longs ensuite. Aucun run de plus d'une heure avant que les "
        "tests rapides du module concerné soient verts. Dates proposées : S1 du 14 au 20 décembre, S2 du 21 au 27, "
        "S3 du 28 décembre au 3 janvier, S4 du 4 au 10 janvier. Les vacances tombent en S2 et S3 : décaler les "
        "semaines d'un bloc ne change pas l'ordre des dépendances.")
    b.table([["Semaine", "Objectif", "yassine (A)", "souhaib (B)", "siham (C)", "Synchronisation"],
             ["S1", "Contrat gelé, code testé, train réduit définitif",
              "Partie 1 finie, décision classes rares (J2), `data.py`, ResNet-18, augmentation, premiers runs A",
              "`diffusion.py`, `unet.py`, tests rapides, run court inconditionnel (J3)",
              "`filtre.py` testé sur faux synthétiques, `clf_filtre` et `clf_eval` (J3-J5)",
              "J1 contrat v1.0 · J2 même `md5_indices` chez les trois · J5 intégration à blanc (I1)"],
             ["S2", "Générateur conditionnel entraîné, seuils calibrés",
              "A et B (3 graines), `metriques.py`, pipeline C testé sur faux lot",
              "DDPM inconditionnel complet ; DDPM conditionnel long (2-3 sessions) ; premiers lots w = 0",
              "seuils sur validation, `filtre_v01.yaml`, mesures sur checkpoints intermédiaires",
              "J1 grilles inconditionnelles · J5 checkpoint conditionnel livré, premier vrai lot (I2)"],
             ["S3", "Lot synthétique final, expériences C",
              "9 runs C, tableau A/B/C sur validation",
              "balayage w ∈ {0 ; 0,5 ; 1 ; 2 ; 3 ; 5}, lot final, schéma d'architecture",
              "fidélité/diversité par w, choix de w, filtrage du lot final (J1), analyse des échecs, squelette du notebook final",
              "J1 w choisi, lot filtré livré (I3) · J5 tableau validation complet, gel des checkpoints"],
             ["S4", "Test unique, notebook, soutenance",
              "évaluation unique sur test (J1), moyenne ± écart-type",
              "grilles finales, relecture des parties 2 à 4",
              "intégration, notebook exécuté de haut en bas, figures finales",
              "J1 test (I4) · J2 notebook complet · J4 répétition · J5 livraison"]],
            [1.3, 2.6, 3.4, 3.4, 3.4, 3.4])
    b.p("**Chemin critique.** Décision des classes rares (yassine, S1-J2) → DDPM conditionnel entraîné (souhaib, "
        "fin S2) → balayage de w et choix (souhaib + siham, S3-J1) → filtrage du lot final (siham, S3-J1) → runs C "
        "(yassine, S3) → test unique (S4-J1) → notebook final. Un jour de retard sur un de ces maillons décale la "
        "livraison d'un jour. Les runs A et B, les classifieurs auxiliaires et le code du filtre n'y sont pas.")


def coordination(b, n):
    b.h1(f"{n}. Coordination et gestion des blocages")
    b.ul(["Chaque soir avant 21 h, message de trois lignes dans le groupe : **Terminé** (avec le nom du fichier livré), **En cours**, **Bloqué par** (qui, quel livrable).",
          "Deux réunions de 30 minutes par semaine (lundi et jeudi) : registre des livrables, dépendances de la semaine, décisions sur les blocages.",
          "Toute dépendance a une ligne dans le registre du README : livrable, responsable, date promise, format, statut.",
          "Modification d'interface = pull request sur `CONTRAT.md`, approuvée par les deux autres, annoncée dans le groupe. Jamais de changement silencieux.",
          "Chaque module est testé seul (`tests/`) avant d'être intégré ; intégration progressive en quatre jalons I1 à I4.",
          "**Règle des 24 heures :** un livrable du chemin critique en retard de plus de 24 h déclenche une décision à la réunion suivante (version provisoire, version simplifiée ou réaffectation).",
          "Un entraînement long n'arrête personne : il tourne en arrière-plan (*Save Version > Save & Run All*), son responsable avance sur ses tests, figures ou sa partie du notebook."])
    b.table([["Situation", "Réponse immédiate", "Pendant ce temps"],
             ["Indices du train réduit en retard", "jeu provisoire `[7, 8]` à 5 % marqué `PROVISOIRE` (pas une recommandation de classes)", "souhaib et siham font leurs tests ; seuls les runs longs attendent"],
             ["DDPM conditionnel en retard", "travail sur le dernier checkpoint intermédiaire", "souhaib réduit le U-Net ou répartit l'entraînement sur un autre compte"],
             ["CFG ne fonctionne pas", "amélioration de secours prévue par la fiche : pondération des classes rares dans le DDPM", "siham compare w = 0 et pondération"],
             ["Filtre en retard", "yassine lance C-brut (lot non filtré)", "C-filtré devient une comparaison supplémentaire"],
             ["Runs C trop longs", "2 graines pour le ratio le moins prometteur, écrit dans le rapport", "les trois comptes lancent chacun 3 runs"],
             ["Membre absent plusieurs jours", "réaffectation de sa tâche critique au membre le moins chargé sur le chemin critique", "le membre absent reprend une tâche hors chemin critique"]],
            [4, 6.5, 6.5])
