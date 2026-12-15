# MedSynth

**Génération d'images médicales synthétiques par diffusion pour rééquilibrer les classes rares de PathMNIST.**

Projet du cours *IA générative visuelle* (5ᵉ année, cycle ingénieur, EMSI), réalisé par Yassine Nait Ider, Souhaib Madhour et Siham Essaji.

![Images réelles et synthétiques](figures/reel_vs_synthetique.png)

## Équipe

| Membre | GitHub | Rôle |
|---|---|---|
| Yassine Nait Ider | [@NAITIDER](https://github.com/NAITIDER) | Données, jeu réduit, classifieurs et expériences A/B/C/CB |
| Souhaib Madhour | [@SouhaibMAD](https://github.com/SouhaibMAD) | Modèles de diffusion, échantillonneur et guidage CFG |
| Siham Essaji | [@cuervo0102](https://github.com/cuervo0102) | Filtre qualité et évaluation |

## Question de recherche

Des images produites par un DDPM conditionnel par classe, puis filtrées, améliorent-elles le macro-F1 et le rappel des classes rendues artificiellement rares dans PathMNIST, sans copier le jeu d'entraînement ?

## Démarche

1. **Données.** PathMNIST (MedMNIST v3, 28 × 28, 9 types de tissus). Trois classes (mucus MUC, muqueuse normale NORM, stroma STR) sont réduites à 5 % de leurs images, ce qui donne un jeu d'entraînement contrôlé de 65 967 images.
2. **Générateur.** U-Net de 27 M de paramètres entraîné de zéro comme DDPM conditionnel, avec 10 % d'abandon de l'étiquette pour permettre le *classifier-free guidance* (CFG).
3. **Guidage.** Un poids de guidage w = 2 fait passer la fidélité de classe des images rares générées de 77,1 % à 99,6 %, sans quasi-copie détectée des images d'entraînement.
4. **Filtre qualité.** Un classifieur auxiliaire et un contrôle de distance aux images d'entraînement écartent les images douteuses ou trop proches.
5. **Classifieurs.** Un même ResNet-18 est entraîné dans quatre conditions, sur trois graines :
   - **A** : jeu réel réduit ;
   - **B** : A + augmentation classique ;
   - **C** : A + images synthétiques filtrées ;
   - **CB** : A + augmentation classique + images synthétiques filtrées.

![Effet du guidage CFG](figures/cfg_w0_w2_w4.png)

## Résultats (jeu de test externe officiel)

| Condition | Macro-F1 test |
|---|---|
| A (réel seul) | 0,768 |
| C (réel + synthétique) | 0,793 |
| B (augmentation classique) | 0,834 |
| **CB, ratio 3** | **0,857 ± 0,016** |

La combinaison augmentation classique + images synthétiques donne le meilleur macro-F1 (+0,023 ± 0,019 par rapport à B, positif pour chaque graine mais non significatif). La baisse de 0,10 à 0,14 de macro-F1 entre validation et test montre que le changement de centre clinique, plus que la rareté des classes, est la limite principale.

![Macro-F1 par condition](figures/resultats_f1.png)

> Les images générées sont des échantillons expérimentaux, pas des données diagnostiques validées.

## Contenu du dépôt

| Dossier | Contenu |
|---|---|
| [`notebooks/`](notebooks) | Notebooks Kaggle (GPU T4) : données et jeu réduit (Partie 1), DDPM (Partie 3), choix de l'échantillonneur, CFG (Partie 4), filtre (Partie 5), classifieurs A/B, C et CB avec évaluation sur le test |
| [`article_ieee/`](article_ieee) | Article au format IEEE (source LaTeX `medsynth.tex`, PDF et figures) |
| [`rapport/`](rapport) | Rapport complet (PDF et source LaTeX avec ses figures) |
| [`livrables/`](livrables) | Script de l'oral et questions possibles du jury |
| [`figures/`](figures) | Figures principales du projet |
| [`docs/`](docs) | Plan d'équipe, plans par membre (Markdown et PDF) et notes de rédaction |
| [`generateur_pdf/`](generateur_pdf) | Scripts Python qui produisent les PDF des plans par membre |

## Reproduire

Les notebooks sont prévus pour Kaggle avec un GPU T4. Ils téléchargent PathMNIST depuis la source officielle MedMNIST (contrôle MD5) et utilisent des graines fixes. L'ordre conseillé est : Partie 1, Partie 3, choix de l'échantillonneur, Partie 4, Partie 5, Classifieurs A/B, Classifieurs C et test, puis Condition CB et test.

## Référence

J. Yang *et al.*, « MedMNIST v2 : A large-scale lightweight benchmark for 2D and 3D biomedical image classification », *Scientific Data*, 2023.
