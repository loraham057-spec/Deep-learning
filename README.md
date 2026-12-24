# Deep-learning
Le rendu du travail de deep learning M1 DIT
# DEVOIR — CNN entraîné de zéro vs transfert d’apprentissage
## Master IA · Cohorte de mars · Animals-10

### Objectif

Comparer un CNN entraîné de zéro et un modèle préentraîné sur les **dix classes**
d’[Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10).
Analyser leur convergence, leurs performances par classe et leur coût
d’entraînement. Les conclusions doivent s’appuyer sur vos mesures.

### 1. Données et protocole commun

- Utilisez les dix classes, sans revenir à une classification binaire.
- Présentez les effectifs et les éventuels problèmes de qualité du corpus.
- Utilisez un split **stratifié et reproductible 70 % / 15 % / 15 %**
  (train/validation/test, à l’arrondi près). Conservez `split.csv`, le seed,
  `class_to_idx`, la version du dataset et toute exclusion documentée.
- Gardez les mêmes partitions pour toutes les expériences. Le test ne sert ni
  au réglage des hyperparamètres, ni au choix du modèle ou de l’époque.
- Appliquez l’augmentation au train uniquement. La validation et le test doivent
  avoir un prétraitement déterministe, compatible avec les poids préentraînés.
- Annoncez un budget comparable : même taille d’image, même nombre maximal
  d’époques et même règle d’arrêt anticipé si elle est utilisée. Documentez le
  batch size, les transformations et les différences justifiées. Le learning
  rate peut être différent selon la famille et l’optimiseur, avec un effort de
  recherche comparable.
- Travaillez sur le corpus complet pour les résultats finaux. Un petit
  sous-ensemble fixe peut servir au débogage ; identifiez ces essais comme tels.

### 2. Deux familles de modèles

**A — CNN entraîné de zéro.** Concevez une architecture avec au moins **trois
blocs convolutifs**, une initialisation aléatoire, de la **Batch Normalization**
et du **Dropout**. Justifiez l’emplacement de ces deux composants.

**B — Transfert d’apprentissage.** Choisissez une base préentraînée, par exemple
ResNet-18, MobileNet ou EfficientNet, et adaptez sa tête aux dix classes.
Indiquez l’architecture, la référence exacte des poids, les couches gelées et les
couches entraînées. Justifiez le gel de la base ou son fine-tuning, ainsi que les
couches de régularisation conservées ou ajoutées. Si la base contient des BatchNorm,
expliquez comment vous gérez leurs statistiques lorsque vous la gelez.

Pour une classification à classe unique, le réseau doit produire **10 logits par
image**. Avec `CrossEntropyLoss`, les cibles sont des indices entiers entre 0 et 9 ;
ne placez pas de Softmax avant cette perte. Pour les prédictions, utilisez la
classe du logit maximal. Voir la
[documentation de CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).

### 3. Optimisation : au moins quatre entraînements

Testez **deux optimiseurs pour chacune des deux familles**, par exemple SGD avec
momentum et Adam. Vous devez donc présenter au minimum :

| Expérience | Famille | Optimiseur |
|---|---|---|
| A1 | CNN de zéro | SGD, par exemple |
| A2 | CNN de zéro | Adam, par exemple |
| B1 | Transfert | SGD, par exemple |
| B2 | Transfert | Adam, par exemple |

Conservez la même architecture et les mêmes prétraitements entre A1 et A2,
puis entre B1 et B2, afin d’interpréter l’effet de l’optimiseur. Documentez les
hyperparamètres ajustés pour chaque essai.

Recherchez un learning rate adapté par essais documentés ou avec un scheduler.
Réinitialisez le modèle et l’optimiseur à chaque essai indépendant ; ne poursuivez
pas un entraînement précédent en le présentant comme une nouvelle expérience.
Entraînez sur GPU si disponible et indiquez le matériel ainsi que les temps mesurés.

### 4. Métriques et suivi

À **chaque époque**, consignez sur le **train et la validation** :

- loss moyenne par image ;
- accuracy ;
- précision macro ;
- rappel macro ;
- F1 macro, retenu comme critère de sélection du meilleur checkpoint.

Une métrique macro est la moyenne non pondérée des scores calculés séparément
pour chaque classe. Utilisez les dix classes et explicitez le traitement des
divisions par zéro, par exemple `average="macro"`, `labels=range(10)` et
`zero_division=0` avec scikit-learn. Le F1 macro est la moyenne des F1 de classe,
pas le F1 recalculé à partir de la précision macro et du rappel macro.

Calculez les métriques à partir de **toutes les prédictions de l’époque** ; ne
moyennez pas directement les précisions/rappels/F1 des lots. Pour la loss, tenez
compte de la taille du dernier lot. Utilisez `model.train()` pour l’apprentissage
et `model.eval()` avec `torch.no_grad()` pour la validation et le test.
Voir la [documentation des métriques macro](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html).

Tracez les courbes train/validation et comparez la convergence et les signes de
surapprentissage. Précisez que les métriques de train sont obtenues avec
augmentation si c’est le cas.

### 5. Sauvegarde et test final

Sauvegardez localement le meilleur checkpoint de chaque entraînement selon le
**F1 macro de validation**. Conservez au minimum les poids (`state_dict`), la
configuration du modèle, l’époque, le score de validation, `class_to_idx` et le
prétraitement requis. Les fichiers `.pt`/`.pth` ne doivent pas être poussés sur GitHub.

Choisissez ensuite **une configuration par famille** sur la validation. Rechargez
chacun de ces **deux checkpoints** et réalisez le test final. Évaluez les deux sur
exactement les mêmes images de test. Ne recommencez pas le réglage à partir de
ces résultats.

Rapportez pour chacun : loss, accuracy, précision macro, rappel macro, F1 macro,
précision/rappel/F1 et effectif par classe, matrice de confusion avec noms des
classes et au moins **cinq erreurs commentées**. Expliquez les écarts entre
validation et test, ainsi que les limites de vos conclusions avec une seule graine.

### 6. Résultats et analyse attendus

Présentez un tableau des **quatre expériences ou plus** : hyperparamètres,
nombre de paramètres entraînables, meilleure époque, F1 macro de validation,
durée d’entraînement. Présentez séparément le tableau des métriques de test des
**deux modèles sélectionnés**. Joignez les courbes, matrices et exemples d’erreurs.

Rédigez une comparaison argumentée en deux ou trois paragraphes : vitesse de
convergence, surapprentissage, classes difficiles, effet de l’optimiseur et
compromis performance/coût. Distinguez les observations et vos hypothèses
explicatives. Proposez des améliorations réalistes.

### 7. Livrables et dépôt GitHub

```text
cnn-animals10-<NomPrenom>/
├── notebook.ipynb
├── README.md
├── requirements.txt              # ou environment.yml
├── .gitignore
├── artifacts/
│   ├── split.csv
│   └── class_to_idx.json
├── results/                      # historiques CSV, tableaux, figures légères
└── LICENSE                       # facultatif, pour votre code
```

Votre README doit contenir : l’objectif ; l’environnement et les versions ; la
source, la version et l’organisation des données ; les instructions de
téléchargement ; le protocole et les graines ; les instructions pour lancer les
quatre expériences ; la méthode de sélection ; les instructions de rechargement
et d’évaluation ; les résultats et l’analyse ; les limites et pistes d’amélioration.

Si tout est dans le notebook, indiquez clairement les cellules à exécuter, leur
ordre et les paramètres à modifier. Si vous ajoutez des scripts, fournissez les
commandes correspondantes. Les checkpoints restent locaux ; un lecteur doit
pouvoir les **régénérer** avec vos instructions.

`.gitignore` minimal :

```gitignore
data/
*.zip
*.pt
*.pth
checkpoints/
runs/
wandb/
.ipynb_checkpoints/
.env
kaggle.json
```

Ne poussez ni données, ni poids préentraînés, ni checkpoints, ni identifiants
Kaggle. Les fichiers de configuration, historiques et petites figures sont attendus.

### 8. Évaluation — grille indicative

| Critère | Poids |
|---|---:|
| Rigueur expérimentale, partitions, métriques et test final | 30 % |
| Modèles, régularisation et optimisation | 25 % |
| Clarté du code et structure du dépôt | 20 % |
| README, reproductibilité et analyse des résultats | 20 % |
| Approfondissement : scheduler analysé, répétitions, ablation ou journalisation utile | 5 % |
| **Total** | **100 %** |

La validation, la matrice de confusion et l’analyse des erreurs font partie du
socle attendu. Pour approfondir, vous pouvez répéter les expériences avec
plusieurs graines ou isoler l’effet d’une augmentation ou du fine-tuning.

### 9. Remise

- Une **vidéo de 7 à 10 minutes** présentant votre démarche, vos expériences et vos conclusions.
- Le **lien du dépôt GitHub** à envoyer à [diallomous@gmail.com](mailto:diallomous@gmail.com),
  avec le lien vers la vidéo dans le message ou le README.
- **Date limite :  22 décembre 2026 à 23H59.  heure de Dakar (Africa/Dakar).**

Votre dépôt doit permettre de reproduire les expériences en suivant le README.
