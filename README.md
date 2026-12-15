# Détection et segmentation des lésions de sclérose en plaques sur IRM FLAIR 2D

> **English summary.** Group computer-vision project (team of 4, ESI). On 2D axial FLAIR MRI slices of multiple sclerosis patients, we train a slice classifier (ResNet18), explain it with Grad-CAM, and segment lesions with a U-Net, then test whether the three components can help each other. Models are developed on one public dataset (60 patients) with a patient-level split and evaluated, frozen, on an independent dataset from another hospital (30 patients). Main results: classification AUC ROC 0.96 on the internal test set and 0.88 on the external set; U-Net Dice 0.41 internal and 0.24 external. Most collaboration strategies give no measurable gain; we report this with patient-level bootstrap confidence intervals and multiple seeds.

## Problème

La sclérose en plaques (SEP) provoque des lésions de la substance blanche, visibles en IRM FLAIR sous forme de zones hyperintenses. Elles sont petites, nombreuses et varient beaucoup d'un patient, d'un centre et d'un scanner à l'autre.

Question du projet : la classification, l'explicabilité (Grad-CAM) et la segmentation peuvent-elles collaborer pour mieux détecter et localiser les lésions, et ce gain tient-il sur des données d'un autre centre ?

## Données

Les données ne sont pas dans ce dépôt. Le notebook les télécharge depuis leurs sources officielles.

| Rôle | Dataset | Patients | Licence |
|---|---|---|---|
| A : développement (train / val / test) | Brain MRI Dataset of Multiple Sclerosis with Consensus Manual Lesion Segmentation (Muslim et al., 2022), [Mendeley Data](https://data.mendeley.com/datasets/8bctsm8jz7/1), DOI 10.17632/8bctsm8jz7.1 | 60 | CC BY 4.0 |
| B : test externe, jamais utilisé pour entraîner ou régler | 3D-MR-MS, Université de Ljubljana (Lesjak et al., Neuroinformatics, 2018), [page du dataset](https://lit.fe.uni-lj.si/en/research/resources/3D-MR-MS/) | 30 | CC BY-NC-ND |

Chaque patient a une IRM FLAIR et un masque de lésions de consensus établi par des experts.

## Méthode

- **Prétraitement identique pour A et B** : orientation canonique, coupes axiales 2D, masque du cerveau par une règle commune, z-score par patient, redimensionnement 256 × 256 (bilinéaire pour l'image, plus proche voisin pour le masque).
- **Split par patient** sur A : 70 / 15 / 15 % (42 / 9 / 9 patients), avec une vérification qu'aucun patient n'est dans deux ensembles. Époques et seuils choisis sur la validation de A uniquement.
- **Classification** : ResNet18 pré-entraîné ImageNet, une coupe est positive si son masque contient au moins un pixel lésionnel. Comparé à DenseNet121.
- **Explicabilité** : Grad-CAM sur `layer4`, mesure Energy Inside (part de la carte dans le masque expert), sanity check avec un réseau à poids aléatoires.
- **Segmentation** : baseline par seuillage d'intensité, U-Net 2D (BCE + Dice). Comparé à Attention U-Net et ResUNet-18.
- **Collaboration** : revue des désaccords classifieur / U-Net, réexamen des coupes où le classifieur voit une lésion que le U-Net ne voit pas, filtre Grad-CAM, U-Net guidé par Grad-CAM, modèle multitâche, fusion par régression logistique. Chaque stratégie est comparée à un contrôle aléatoire.
- **Statistiques** : intervalles de confiance à 95 % par bootstrap sur les patients, 3 graines d'entraînement.

## Résultats

Modèles et seuils figés, graine 42. A_test = 9 patients (226 coupes), B = 30 patients (10 073 coupes).

| Tâche | Métrique | Test interne A | Test externe B |
|---|---|---|---|
| Classification (ResNet18) | AUC ROC [IC 95 %] | 0,960 [0,933 – 0,978] | 0,882 [0,859 – 0,906] |
| | AUC PR | 0,972 | 0,890 |
| | Rappel / spécificité (seuil figé) | 0,904 / 0,867 | 0,697 / 0,888 |
| Segmentation (U-Net) | Dice moyen, coupes positives | 0,412 | 0,240 |
| | Rappel des régions | 0,725 | 0,255 |
| Segmentation (baseline seuillage) | Dice moyen, coupes positives | 0,126 | 0,129 |

Sur 3 graines, l'AUC ROC du ResNet18 vaut 0,952 ± 0,008 sur A_test et 0,864 ± 0,018 sur B. DenseNet121 et Attention U-Net ne font pas mieux que ResNet18 et U-Net.

Ce qu'on retient :

- La baisse de A à B vient en partie d'un décalage de calibration : avec un seuil adapté à B, le rappel remonte à 0,85.
- La revue des coupes où classifieur et U-Net sont en désaccord capte environ 40 % des erreurs du classifieur pour 15 à 17 % des coupes revues (revue simulée avec les masques experts, donc borne haute).
- Les gains de segmentation par collaboration sont très faibles (+0,002 de Dice au mieux). Le U-Net guidé par Grad-CAM fait moins bien que le U-Net seul.
- Sur B, les cartes Grad-CAM ne se concentrent pas sur les lésions mieux qu'un réseau à poids aléatoires : on les utilise pour analyser le classifieur, pas comme preuve de localisation.

Prototype de recherche sur coupes 2D : aucune conclusion clinique.

## Contenu du dépôt

- `LivrableFinal.ipynb` : le notebook complet, avec les sorties de l'exécution de référence (figures compressées pour alléger le dépôt).
- Pas de données ni de poids de modèles : voir ci-dessous pour les obtenir.

## Lancer le notebook

1. Ouvrir `LivrableFinal.ipynb` dans Google Colab.
2. Exécution > Modifier le type d'exécution : GPU, et RAM élevée si possible (l'exécution d'origine a utilisé un GPU L4 et 57 Go de RAM ; sous 20 Go, le notebook passe seul en mode économe avec une seule graine).
3. Exécution > Tout exécuter et autoriser l'accès à Google Drive. Le dataset A est téléchargé par l'API Mendeley et copié dans `MyDrive/projet_sep/dataset_A` ; le dataset B est téléchargé depuis le site de Ljubljana. Les chemins se règlent dans la cellule de configuration (`A_DIR`, `B_DIR`, `OUT_DIR`).
4. Les modèles entraînés et les résultats (CSV, figures) sont enregistrés dans `MyDrive/CV_SEP_livrable_final`. S'ils existent déjà, ils sont rechargés au lieu d'être réentraînés.

Environnement de l'exécution : Python 3.13, PyTorch 2.14, torchvision 0.29, nibabel 5.4, scikit-learn, scipy, pandas.

## Équipe

Projet de groupe réalisé à l'ESI en équipe de quatre :

- Ibtissam EL ASSLOUJ
- Abdeljalil IDALAHAJ
- Hind ELYOUBI
- Brahim MEKKAOUI

## Références

- Muslim A. M. et al. *Brain MRI dataset of multiple sclerosis with consensus manual lesion segmentation and patient meta information.* Data in Brief, 2022.
- Lesjak Ž., Galimzianova A., Špiclin Ž. et al. *A novel public MR image dataset of multiple sclerosis patients with lesion segmentations based on multi-rater consensus.* Neuroinformatics, 2018.
- Selvaraju R. R. et al. *Grad-CAM.* ICCV, 2017.
- Adebayo J. et al. *Sanity checks for saliency maps.* NeurIPS, 2018.
