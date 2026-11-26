# Décodage des mouvements de la main par fusion EEG / EMG

Système de reconnaissance des gestes de la main à partir de deux signaux physiologiques complémentaires : l'**EEG**, qui reflète l'intention motrice au niveau cortical, et l'**EMG**, qui mesure l'activation musculaire effective. Deux réseaux de neurones convolutifs 1D sont entraînés indépendamment sur chaque modalité, puis combinés selon deux stratégies de fusion multimodale.

Chaque modèle est accompagné d'une **interface graphique interactive** permettant de charger les données, naviguer entre les époques et lancer une classification époque par époque avec affichage du geste prédit et de son niveau de confiance.

Applications visées : prothèses myoélectriques et rééducation neuromotrice.

> Projet de Fin d'Année 2 réalisé à l'École Nationale d'Ingénieurs de Tunis (ENIT), Département Génie Électrique. Soutenu le 29/04/2026.

---

## 1. Principe de fonctionnement

```text
         ┌─── EEG (60 canaux) ──> Welch, Hjorth, entropies ──> CNN 1D ──┐
Sujet ───┤                                                              ├──> Fusion ──> Geste
         └─── EMG (7 canaux) ───> temporel, AR, ondelettes ──> CNN 1D ──┘
                                                                   │
                        Fusion précoce  : concaténation des vecteurs de caractéristiques
                        Fusion tardive  : moyenne pondérée des sorties softmax
```

1. **Acquisition** — signaux EEG et EMG enregistrés simultanément avec le même amplificateur, garantissant leur synchronisation.
2. **Extraction** — descripteurs calculés séparément pour chaque modalité, puis classés par score de discrimination.
3. **Classification unimodale** — un CNN 1D par modalité.
4. **Fusion** — deux stratégies implémentées et comparées : au niveau des caractéristiques (*early*) et au niveau des décisions (*late*).
5. **Démonstration** — interfaces graphiques Python pour la classification en temps réel.

---

## 2. Base de données

| Caractéristique | Valeur |
| --- | --- |
| Sujets | 25 (15 hommes, 10 femmes), 20–34 ans, tous droitiers |
| Sessions | 3, espacées d'une semaine |
| Tâches motrices | 11 (6 atteintes du bras, 3 préhensions, 2 torsions du poignet) + repos |
| Paradigmes | Mouvement réel (*realMove*) et imagerie motrice (*MI*) |
| Essais | 82 500 au total |
| EEG | 60 canaux (montage actiCAP étendu 64), références Fpz et FCz |
| EMG | 7 canaux sur le bras droit |
| Échantillonnage | 2 500 Hz |
| Format | `.mat` (données converties), `.eeg` / `.vhdr` / `.vmrk` (données brutes) |

Les signaux EEG fournis ont été débruités par analyse en composantes indépendantes (ICA, algorithme Infomax) pour retirer les artefacts oculaires. Les impédances d'électrodes étaient maintenues sous 15 kΩ.

**Les données ne sont pas incluses dans ce dépôt** (volume trop important). Elles sont disponibles publiquement sur GigaDB ; placer les fichiers `.mat` dans `data/` avant exécution.

---

## 3. Extraction des caractéristiques

### EMG — 3 familles

| Famille | Descripteurs |
| --- | --- |
| Temporels | MAV, RMS, VAR, SSI, LOG, IEMG, WL, AAC, DASDV |
| Fréquentiels | Énergies de bande (50–150, 150–300, 300–500 Hz), moments spectraux SM1–SM3, coefficients autorégressifs AR(4) estimés par Yule-Walker |
| Ondelettes | Énergies par sous-bande issues de la DWT, brutes et normalisées |

Descripteur le plus discriminant : `CH0_P_50_150` (score 0,067) — l'énergie basse fréquence du canal proximal, cohérente avec la concentration de l'énergie EMG dans cette bande lors de contractions modérées.

### EEG — 2 familles

| Famille | Descripteurs |
| --- | --- |
| Fréquentiels | Puissance par bande (δ, θ, α/µ, β, γ) estimée par la méthode de Welch (fenêtre de Hanning) |
| Complexité | Entropie spectrale, entropie de Shannon sur amplitudes, paramètres de Hjorth (Activity, Mobility, Complexity) |

Descripteur le plus discriminant : `F5_Comp` (score 0,075). Les dix meilleurs descripteurs se concentrent sur les régions **frontales gauches** (F5, F3, Fp1, AF3) — cohérent avec l'implication du cortex préfrontal dorsolatéral dans la planification du mouvement, et avec la dominance hémisphérique controlatérale puisque les tâches mobilisent le membre supérieur droit.

### Bilan comparatif

| Critère | EMG | EEG |
| --- | --- | --- |
| Famille dominante | Temporelle (55 %) | Complexité (60 %) |
| Meilleur descripteur | `CH0_P_50_150` (0,067) | `F5_Comp` (0,075) |
| Canal / région dominant | CH0 (muscle proximal) | Frontale gauche |
| Sensibilité aux artefacts | Faible | Élevée (oculaires, musculaires) |

---

## 4. Modèles

### CNN EEG — 4 classes

`Fermer_Main`, `Ouvrir_Main`, `Repos`, `Rotation`

| Bloc | Filtres | Sortie |
| --- | --- | --- |
| Bloc 1 | 64 | (None, 15, 64) |
| Bloc 2 | 128 | (None, 7, 128) |
| Bloc 3 | 256 | (None, 3, 256) |

Chaque bloc suit le schéma `Conv1D → BatchNormalization → MaxPooling1D`, suivi de `Flatten → Dense(256, ReLU) → Dropout → Dense(4, softmax)`.

Répartition : 8 044 époques d'entraînement / 1 006 validation / 1 006 test (80 / 10 / 10), chaque époque décrite par un vecteur de 15 caractéristiques.

### CNN EMG — 7 classes

Deux blocs convolutifs (32 → 64 filtres) suivant le schéma `Conv1D → BatchNormalization → Activation → MaxPooling1D`, puis `GlobalAveragePooling1D → Dense(7, softmax)`. Le pooling global remplace le `Flatten` classique, ce qui réduit le nombre de paramètres et améliore la généralisation.

### Stratégies de fusion

| Critère | Fusion précoce | Fusion tardive |
| --- | --- | --- |
| Niveau de fusion | Caractéristiques | Décisions (scores softmax) |
| Avantage | Capture les corrélations inter-modalités | Réutilise les modèles unimodaux tels quels |
| Complexité | Élevée (espace joint haute dimension) | Faible (moyenne pondérée) |
| Robustesse à la perte d'une modalité | Faible | Élevée (dégradation progressive) |
| Synchronisation temporelle | Requise | Non contraignante |

---

## 5. Résultats

| Modèle | Accuracy | F1-Score |
| --- | --- | --- |
| CNN EEG (4 classes) | **86,08 %** | 85,45 % |
| CNN EMG (7 classes) | **82,90 %** | ≈ 82 % |
| Fusion précoce | 55,6 % | 50,4 % |
| Fusion tardive | 44,4 % | 27,4 % |

Métriques détaillées du CNN EEG : précision 86,24 %, rappel 86,10 %.

**Analyse par classe (EEG, ensemble de test)** — `Rotation` est la mieux reconnue (243/251, 96,8 %) et `Ouvrir_Main` atteint 236/251 (93,6 %). La classe `Repos` reste la plus difficile (154/252, 61,1 %), confondue avec `Fermer_Main` (43 cas) et `Ouvrir_Main` (33 cas) — ce qui s'explique physiologiquement par l'absence d'activité corticale motrice nette au repos.

**Sur les résultats de fusion** — les deux stratégies restent en deçà des modèles unimodaux. L'entraînement a été mené sur un sous-ensemble réduit du corpus, en raison des limitations de stockage et de temps de calcul de la machine utilisée. Ces chiffres constituent donc une validation préliminaire du pipeline de fusion, non une mesure de son potentiel réel : la littérature BCI rapporte typiquement un gain de 5 à 15 points pour la fusion EEG+EMG. Un entraînement sur le corpus complet, assorti des améliorations listées ci-dessous, est nécessaire pour conclure.

---

## 6. Perspectives

- **Synchronisation temporelle** — compenser le délai de conduction neuromusculaire entre EEG et EMG (50 à 150 ms selon la tâche et le sujet), déterminant pour la fusion précoce.
- **Réduction de dimension** — la concaténation des top-10 descripteurs EEG (60 canaux) et EMG (7 canaux) produit un vecteur très haute dimension ; une ACP ou une LDA limiterait le surapprentissage.
- **Normalisation par modalité** — EEG et EMG ont des échelles d'amplitude et des dynamiques très différentes ; une normalisation Z-score par canal et par session éviterait que le classifieur de fusion ne privilégie une modalité.
- **Déploiement embarqué** — porter les modèles sur carte de développement pour mesurer latence et portabilité en conditions réelles.

---

## 7. Environnement et exécution

**Prérequis :** Python 3, Anaconda, TensorFlow / Keras, scikit-learn, SciPy, NumPy, PyWavelets.

```bash
git clone https://github.com/<utilisateur>/<nom-du-depot>.git
cd <nom-du-depot>
pip install -r requirements.txt
```

Placer ensuite les fichiers `.mat` téléchargés depuis GigaDB dans `data/`, puis exécuter les notebooks dans l'ordre : extraction des caractéristiques → entraînement → fusion. Les interfaces graphiques se lancent depuis `interfaces/`.

---

## 8. Compétences mises en œuvre

- Traitement du signal physiologique : Welch, DWT, modélisation autorégressive, paramètres de Hjorth, mesures d'entropie
- Extraction et sélection de caractéristiques multimodales
- Conception et entraînement de CNN 1D (TensorFlow / Keras)
- Fusion multimodale : stratégies précoce et tardive
- Évaluation rigoureuse : matrices de confusion, accuracy, précision, rappel, F1-score
- Développement d'interfaces graphiques Python pour la démonstration temps réel

---

## 9. Auteurs

**Aya Jouini** et **Hela Hamouda** — élèves ingénieures en Génie Électrique, ENIT
Encadrant : **M. Zied Lachiri**
Jury : Mme Aicha Bouzid (présidente), Mme Sawssen Lahiani (rapporteure)
Année universitaire 2025/2026
