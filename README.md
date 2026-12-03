# Lab 4 — Generative Deep Learning with PyTorch (AE, VAE & DCGAN)

**Université Abdelmalek Essaadi — Faculté des Sciences et Techniques de Tanger (FSTT)**  
**Département Génie Informatique — Cycle d'Ingénieur LSI — Module : Deep Learning**  
**Encadrant :** Pr. ELAACHAK Lotfi  
**Étudiant :** *(À compléter : Votre Nom & Prénom)*

---

## Objectif du Lab

Ce laboratoire a pour objectif de maîtriser la bibliothèque **PyTorch** afin de concevoir, entraîner, évaluer et comparer trois architectures fondamentales d'IA générative :
1. **Auto-Encoder (AE)** convolutif sur **MNIST**
2. **Variational Auto-Encoder (VAE)** convolutif sur **MNIST**
3. **Deep Convolutional GAN (DCGAN)** sur **Abstract Art Gallery**

---

## Structure du dépôt

```text
atelier4/
├── Atelier4.md                        # Cahier des charges du Lab 4
├── GUIDE_ETAPES.md                    # Guide complet pas-à-pas d'exécution et de livraison
├── README.md                          # Rapport du Lab 4
├── requirements.txt                   # Dépendances Python
├── notebooks/
│   ├── Part1_AE_VAE_MNIST.ipynb       # Partie 1 : AE & VAE sur MNIST
│   └── Part2_GAN_AbstractArt.ipynb    # Partie 2 : DCGAN sur Abstract Art Gallery
├── src/
│   ├── ae_vae_models.py               # Architectures PyTorch AE & VAE
│   └── dcgan_models.py                # Architectures PyTorch DCGAN (Generator & Discriminator)
└── results/
    ├── part1_ae_vae/                  # Courbes, reconstructions et espaces latents (Partie 1)
    └── part2_gan/                     # Courbes, progression et œuvres générées (Partie 2)
```

---

## Partie 1 : Auto-Encoder (AE) et Variational Auto-Encoder (VAE) — MNIST

- **Dataset :** [MNIST Dataset (Kaggle)](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) — 60 000 images d'entraînement (50k train / 10k val) + 10 000 images de test (`28×28`, niveaux de gris).
- **Notebook :** [`notebooks/Part1_AE_VAE_MNIST.ipynb`](notebooks/Part1_AE_VAE_MNIST.ipynb)

### Architectures & Hyperparamètres retenus

| Hyperparamètre | Auto-Encoder (AE) | Variational Auto-Encoder (VAE) |
| :--- | :--- | :--- |
| Architecture | Encodeur/Décodeur Convolutif (`Conv2d` / `ConvTranspose2d`) | Encodeur/Décodeur Convolutif + `fc_mu`, `fc_logvar` |
| Dimension latente (`latent_dim`) | `2` *(visualisation directe 2D)* | `2` *(visualisation directe 2D + manifold)* |
| Batch Size | `128` | `128` |
| Optimiseur | `Adam (lr=1e-3, weight_decay=1e-5)` | `Adam (lr=1e-3, weight_decay=1e-5)` |
| Nombre d'époques | `25` | `25` |
| Fonction de perte | `BCE` (par image) | `BCE + β · KL Divergence` (`β = 1.0`) |

### Résultats quantitatifs (Test Set)

*(Complétez les valeurs ci-dessous après exécution du notebook Partie 1)*

| Modèle | Reconstruction Loss (BCE) | KL Divergence | Total Loss |
| :--- | :---: | :---: | :---: |
| **Auto-Encoder (AE)** | `TODO` | — | `TODO` |
| **Variational Auto-Encoder (VAE)** | `TODO` | `TODO` | `TODO` |

### Courbes d'entraînement & Reconstructions

![Courbes AE vs VAE](results/part1_ae_vae/ae_vae_loss_curves.png)

![Reconstructions AE vs VAE](results/part1_ae_vae/ae_vae_reconstructions.png)

### Espace Latent & Génération

![Espace Latent AE vs VAE](results/part1_ae_vae/latent_space_comparison.png)

![Manifold 2D VAE](results/part1_ae_vae/vae_latent_manifold.png)

![Échantillons générés VAE](results/part1_ae_vae/vae_generated_samples.png)

### Conclusion (Partie 1)
- L'**Auto-Encoder** minimise uniquement la perte de reconstruction, ce qui donne des reconstructions légèrement plus nettes, mais un espace latent irrégulier contenant des zones vides impropres à la génération aléatoire.
- Le **VAE** ajoute la régularisation **KL Divergence**, forçant l'espace latent à suivre $\mathcal{N}(0, I)$. Cela crée un espace continu et organisé par classes permettant d'échantillonner et de générer de nouveaux chiffres réalistes avec des transitions fluides.

---

## Partie 2 : Deep Convolutional GAN (DCGAN) — Abstract Art Gallery

- **Dataset :** [Abstract Art Gallery (Kaggle)](https://www.kaggle.com/datasets/bryanb/abstract-art-gallery) — images RGB redimensionnées en `64×64` et normalisées dans `[-1, 1]`.
- **Notebook :** [`notebooks/Part2_GAN_AbstractArt.ipynb`](notebooks/Part2_GAN_AbstractArt.ipynb)

### Architecture & Hyperparamètres retenus

| Hyperparamètre | Valeur |
| :--- | :--- |
| Architecture | DCGAN (`ConvTranspose2d` pour G, `Conv2d` + `LeakyReLU(0.2)` pour D) |
| Initialisation des poids | $\mathcal{N}(0, 0.02)$ (Conv), $\mathcal{N}(1, 0.02)$ (BatchNorm) |
| Taille des images | `64 × 64 × 3` |
| Dimension du bruit (`nz`) | `100` |
| Feature maps (`ngf` / `ndf`) | `64` / `64` |
| Loss Function | `BCEWithLogitsLoss` + *Label Smoothing* (`0.9` pour réels) |
| Optimizers | `Adam (lr=0.0002, betas=(0.5, 0.999))` |
| Batch Size / Époques | `64` / `80` (sur GPU) |

### Courbes d'entraînement & Divergence

![Courbes GAN](results/part2_gan/gan_evaluation_curves.png)

### Progression & Comparaison Originales vs Générées

![Progression GAN](results/part2_gan/gan_training_progression.png)

![Originales vs Générées](results/part2_gan/real_vs_generated.png)

![Comparaison distributions RGB](results/part2_gan/rgb_distribution_comparison.png)

### Conclusion (Partie 2)
- L'entraînement d'un GAN suit une dynamique adversariale où `G_loss` et `D_loss` oscillent autour d'un équilibre plutôt que de décroître de manière monotone.
- Grâce aux bonnes pratiques DCGAN (initialisation spécifique, `BatchNorm`, `LeakyReLU`, `Adam` avec $\beta_1 = 0.5$, *label smoothing*), l'entraînement reste stable et évite le *mode collapse* brutal.
- Les œuvres générées reproduisent fidèlement les palettes colorimétriques et les textures abstraites du dataset original (confirmé visuellement et par la faible divergence KL sur les histogrammes RGB).

---

## Synthèse personnelle des apprentissages

Au cours de ce Lab 4, nous avons appris à :
1. **Maîtriser PyTorch en pratique** : création de `Dataset`/`DataLoader` personnalisés, écriture de boucles d'entraînement complètes, gestion du GPU (`cuda`), initialisation personnalisée des poids et suivi métrique.
2. **Comprendre la différence entre compression et génération** : un **AE** compresse efficacement mais ne structure pas son espace latent ; un **VAE** introduit une formulation probabiliste (*reparameterization trick* + *KL Divergence*) rendant l'espace latent continu et échantillonnable.
3. **Appréhender les défis des GANs** : l'optimisation simultanée de deux réseaux en compétition (Générateur vs Discriminateur) est sensible aux hyperparamètres et nécessite des techniques de stabilisation dédiées (architecture DCGAN, *label smoothing*, suivi de $D(x)$ et $D(G(z))$).
4. **Évaluer des modèles génératifs** : au-delà de la simple perte d'entraînement, l'évaluation passe par la visualisation de l'espace latent, la comparaison qualitative des échantillons générés et l'analyse statistique des distributions (KL/JS divergence).
