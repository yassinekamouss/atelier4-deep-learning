# Lab 4 — Deep Learning Génératif avec PyTorch (AE, VAE & DCGAN)

**Université Abdelmalek Essaadi — Faculté des Sciences et Techniques de Tanger (FSTT)**  
**Département Génie Informatique — Cycle d'Ingénieur LSI — Module : Deep Learning**  
**Encadrant :** Pr. ELAACHAK Lotfi | **Réalisé par :** Yassine Kamouss  
**Environnement d'exécution :** Google Colab — GPU **NVIDIA Tesla T4** (`PyTorch` / `CUDA`)

---

## En bref (TL;DR)

Ce dépôt implémente, entraîne et compare **3 architectures génératives en PyTorch** sur deux datasets différents :

| Modèle | Dataset | Objectif | Résultat clé |
| :--- | :--- | :--- | :--- |
| **Auto-Encoder (AE)** | MNIST (`28×28`, gris) | Compression & reconstruction | **BCE Test = `135.26`** (reconstructions nettes, espace latent non régularisé) |
| **Variational AE (VAE)** | MNIST (`28×28`, gris) | Génération via espace latent probabiliste | **BCE Test = `137.23`** \| **KL = `6.83`** (espace continu $\mathcal{N}(0, I)$, génération fluide) |
| **DCGAN** | Abstract Art Gallery (`64×64`, RGB) | Génération d'œuvres abstraites | **80 époques** \| `Loss_G`: `11.26 → 4.09` \| **KL RGB moy. = `0.2469`** |

> **Navigation rapide :** [Partie 1 : AE & VAE](#partie-1--auto-encoder-ae-et-variational-auto-encoder-vae--mnist) · [Partie 2 : DCGAN](#partie-2--deep-convolutional-gan-dcgan--abstract-art-gallery) · [Comparaison globale](#comparaison-globale--ae-vs-vae-vs-gan) · [Synthèse personnelle](#synthèse-personnelle-des-apprentissages) · [Structure & Exécution](#structure-du-dépôt--reproduction)

---

## Partie 1 : Auto-Encoder (AE) et Variational Auto-Encoder (VAE) — MNIST

- **Dataset :** [MNIST](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) — `50 000` train / `10 000` validation / `10 000` test (`28×28`, normalisé dans `[0, 1]`).
- **Notebook exécuté :** [`notebooks/Part1_AE_VAE_MNIST.ipynb`](notebooks/Part1_AE_VAE_MNIST.ipynb)
- **Code des modèles :** [`src/ae_vae_models.py`](src/ae_vae_models.py)

### 1.1 Architectures & Hyperparamètres retenus

Les deux modèles partagent le même squelette convolutif (`Conv2d` + `BatchNorm2d` + `ReLU` → goulot d'étranglement → `ConvTranspose2d` + `Sigmoid`) afin que la comparaison soit parfaitement équitable :

| Paramètre | Auto-Encoder (AE) | Variational Auto-Encoder (VAE) |
| :--- | :---: | :---: |
| Nombre de paramètres | `1 648 131` | `1 648 645` |
| Dimension latente (`latent_dim`) | `2` *(visualisation 2D directe)* | `2` *(visualisation 2D + manifold)* |
| Batch Size / Époques | `128` / `25` | `128` / `25` |
| Optimiseur | `Adam (lr=1e-3, wd=1e-5)` | `Adam (lr=1e-3, wd=1e-5)` |
| Fonction de perte | `BCE` (par image) | `BCE + 1.0 × KL Divergence` |

### 1.2 Résultats quantitatifs (Test Set — 10 000 images)

| Modèle | Val Loss (Époque 25) | Test Recon Loss (BCE) | Test KL Divergence | Test Total Loss |
| :--- | :---: | :---: | :---: | :---: |
| **Auto-Encoder (AE)** | `136.08` | **`135.26`** | — | `135.26` |
| **Variational Auto-Encoder (VAE)** | `144.53` *(Recon: `137.69`, KL: `6.84`)* | `137.23` | **`6.83`** | `144.07` |

### 1.3 Courbes d'entraînement & Qualité de reconstruction

![Courbes de perte AE vs VAE](results/part1_ae_vae/ae_vae_loss_curves.png)
*Les deux modèles convergent proprement sans surapprentissage. La KL divergence du VAE se stabilise autour de `6.8`.*

![Reconstructions AE vs VAE](results/part1_ae_vae/ae_vae_reconstructions.png)
*Avec seulement 2 dimensions latentes, l'AE et le VAE reconstruisent fidèlement la structure des chiffres (l'AE est légèrement plus net de `1.97` BCE car non contraint par la KL).*

### 1.4 Espace Latent & Génération

![Comparaison de l'espace latent AE vs VAE](results/part1_ae_vae/latent_space_comparison.png)
*Différence majeure : l'espace de l'**AE** (gauche) s'étire librement et laisse des zones vides ; celui du **VAE** (droite) est compact, centré autour de `(0, 0)` et suit $\mathcal{N}(0, I)$.*

| Manifold 2D du VAE (`[-2.5, 2.5]²`) | Nouveaux chiffres générés ($z \sim \mathcal{N}(0, I)$) |
| :---: | :---: |
| ![Manifold 2D VAE](results/part1_ae_vae/vae_latent_manifold.png) | ![Chiffres générés VAE](results/part1_ae_vae/vae_generated_samples.png) |

### 1.5 Ce qu'il faut retenir (Partie 1)
- **AE = meilleur compresseur** (`135.26` BCE), mais **mauvais générateur** car son espace latent n'est pas continu.
- **VAE = véritable modèle génératif** : au prix d'un très léger coût en reconstruction (`+1.97` BCE), la **KL Divergence** structure l'espace latent en clusters organisés et continus, permettant de générer de nouveaux chiffres cohérents en échantillonnant $z \sim \mathcal{N}(0, I)$.

---

## Partie 2 : Deep Convolutional GAN (DCGAN) — Abstract Art Gallery

- **Dataset :** [Abstract Art Gallery](https://www.kaggle.com/datasets/bryanb/abstract-art-gallery) — **`2 872` œuvres abstraites RGB** redimensionnées en `64×64`, avec retournement horizontal aléatoire et normalisation dans `[-1, 1]`.
- **Notebook exécuté :** [`notebooks/Part2_GAN_AbstractArt.ipynb`](notebooks/Part2_GAN_AbstractArt.ipynb)
- **Code des modèles :** [`src/dcgan_models.py`](src/dcgan_models.py)

### 2.1 Architecture DCGAN & Hyperparamètres

| Composant | Configuration |
| :--- | :--- |
| **Generator (`netG`)** | `3 576 704` paramètres — `z (100)` → 5 couches `ConvTranspose2d` + `BatchNorm2d` + `ReLU` → `Tanh` (`3×64×64`) |
| **Discriminator (`netD`)** | `2 765 568` paramètres — `3×64×64` → 5 couches `Conv2d` + `BatchNorm2d` + `LeakyReLU(0.2)` → logit scalaire |
| **Initialisation** | Normale DCGAN : $\mathcal{N}(0, 0.02)$ (Conv) et $\mathcal{N}(1, 0.02)$ (BatchNorm) |
| **Loss & Stabilisation** | `BCEWithLogitsLoss` + *Label Smoothing* (`0.9` pour les images réelles) |
| **Optimizers** | `Adam (lr=0.0002, betas=(0.5, 0.999))` pour G et D |
| **Entraînement** | `80` époques · `batch_size = 64` (`44` batches/époque) · GPU Tesla T4 |

### 2.2 Suivi de l'entraînement

| Époque | `Loss_D` | `Loss_G` | $D(x)$ *(Vraies)* | $D(G(z))$ *(Générées)* | Divergence JS estimée |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `01` | `0.9363` | `11.2646` | `0.718` | `0.001` | `0.2250` |
| `10` | `0.6845` | `4.6964` | `0.781` | `0.034` | `0.3509` |
| `25` | `0.7194` | `4.3661` | `0.755` | `0.044` | `0.3335` |
| `50` | `0.7197` | `3.8318` | `0.737` | `0.056` | `0.3333` |
| `60` | `0.7447` | **`3.6529`** | `0.728` | `0.055` | `0.3208` |
| `80` | `0.6786` | `4.0908` | `0.754` | `0.051` | `0.3538` |

![Courbes d'évaluation DCGAN](results/part2_gan/gan_evaluation_curves.png)
*Dynamique adversariale classique : `Loss_G` chute fortement au début puis oscille autour de `3.7 – 4.1`, tandis que `Loss_D` reste stable autour de `0.68 – 0.75`.*

### 2.3 Progression visuelle & Comparaison Originales vs Générées

![Progression de l'entraînement DCGAN](results/part2_gan/gan_training_progression.png)
*Évolution sur un vecteur de bruit fixe : du bruit brut à l'époque 1 vers des compositions colorées et texturées à l'époque 80.*

![Comparaison images originales vs générées](results/part2_gan/real_vs_generated.png)
*Côte à côte : 64 œuvres originales du dataset (gauche) vs 64 œuvres abstraites générées par notre DCGAN (droite).*

![Comparaison des distributions RGB](results/part2_gan/rgb_distribution_comparison.png)
*Validation quantitative : les distributions d'intensité des canaux Rouge, Vert et Bleu des images générées suivent de près celles des originales (**KL Divergence moyenne = `0.2469`**).*

### 2.4 Ce qu'il faut retenir (Partie 2)
- **Stabilité atteinte sans mode collapse** : les techniques DCGAN (initialisation $\mathcal{N}(0, 0.02)$, `LeakyReLU`, `Adam` $\beta_1 = 0.5$, *label smoothing*) ont maintenu un entraînement stable sur les 80 époques et produit une grande variété de palettes.
- **Équilibre G / D** : le Discriminateur reste légèrement dominant ($D(x) \approx 0.75$, $D(G(z)) \approx 0.05$), ce qui est fréquent sur un petit dataset artistique très hétérogène (`2 872` images). Des pistes d'amélioration naturelles seraient un entraînement plus long, la *data augmentation* différentiable (DiffAugment) ou une loss **WGAN-GP**.
- **Qualité visuelle** : malgré la résolution `64×64`, le Générateur capture fidèlement les harmonies de couleurs, les contrastes et les coups de pinceau abstraits du dataset original.

---

## Comparaison globale : AE vs VAE vs GAN

| Critère | Auto-Encoder (AE) | Variational AE (VAE) | DCGAN |
| :--- | :--- | :--- | :--- |
| **Principe** | Compression déterministe | Espace latent probabiliste + KL | Jeu adversarial Générateur vs Discriminateur |
| **Stabilité d'entraînement** | Très stable | Très stable | Sensible aux hyperparamètres |
| **Espace latent** | Non structuré (trous) | Continu & régularisé ($\mathcal{N}(0, I)$) | Continu mais sans encodeur direct |
| **Capacité générative** | Faible | Bonne (images légèrement floues) | Élevée (textures riches & variées) |
| **Cas d'usage idéal** | Compression, débruitage | Génération contrôlée, interpolation | Synthèse d'images réalistes / artistiques |

---

## Synthèse personnelle des apprentissages

Ce Lab 4 m'a permis de passer de la théorie des modèles génératifs à leur implémentation complète sous **PyTorch** :
1. **Maîtrise pratique de PyTorch** : construction de `Dataset` / `DataLoader` sur mesure, gestion du GPU (`cuda`), initialisation explicite des poids, écriture de boucles d'entraînement modulaires et suivi de métriques personnalisées.
2. **Compréhension concrète du rôle de la KL Divergence** : visualiser côte à côte l'espace latent 2D de l'AE et du VAE rend immédiatement évident pourquoi la régularisation probabiliste et le *reparameterization trick* transforment un simple compresseur en véritable générateur.
3. **Expérience directe de l'entraînement adversarial (GAN)** : contrairement aux modèles supervisés ou aux AE/VAE où la perte baisse de manière monotone, piloter un GAN exige de surveiller simultanément `Loss_G`, `Loss_D`, $D(x)$ et $D(G(z))$ pour maintenir l'équilibre entre les deux réseaux.
4. **Évaluation rigoureuse en IA générative** : j'ai appris à combiner analyse visuelle (reconstructions, manifold 2D, grilles comparatives) et indicateurs quantitatifs (BCE, KL Divergence, estimation de divergence JS et comparaison statistique des distributions RGB).

---

## Structure du dépôt & Reproduction

```text
atelier4/
├── README.md                          # Ce rapport synthétique
├── Atelier4.md                        # Cahier des charges du Lab 4
├── requirements.txt                   # Dépendances Python
├── notebooks/
│   ├── Part1_AE_VAE_MNIST.ipynb       # Partie 1 exécutée (AE & VAE sur MNIST)
│   └── Part2_GAN_AbstractArt.ipynb    # Partie 2 exécutée (DCGAN sur Abstract Art Gallery)
├── src/
│   ├── ae_vae_models.py               # Classes ConvAutoEncoder, ConvVAE et vae_loss_function
│   └── dcgan_models.py                # Classes Generator, Discriminator et weights_init
└── results/
    ├── part1_ae_vae/                  # 5 figures générées (Partie 1)
    └── part2_gan/                     # 5 figures générées (Partie 2)
```

Pour reproduire les expériences localement :
```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```
*(Ou ouvrez directement les notebooks dans Google Colab / Kaggle avec un GPU activé.)*
