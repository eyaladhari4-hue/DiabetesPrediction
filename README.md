# GlucoRisk — Prédiction du risque de diabète par Data Mining

Mini-projet **Data Mining — 3 DNI — 2026**

> **Groupe :** Aya Ladhari · Nadine Majdoub · Manar Majdi — Classe : 3 DNI2
> **Sujet :** Dépistage du diabète par classification supervisée et clustering K-Means, avec application web de prédiction

![Interface de prédiction](docs/capture_prediction.png)

---

## 1. Description du projet

À partir du jeu de données **Pima Indians Diabetes** (768 patientes, 8 mesures cliniques), le projet :

1. **nettoie et prépare les données** : les zéros physiologiquement impossibles (glycémie, pression, IMC, insuline, pli cutané) sont traités comme des valeurs manquantes ;
2. **optimise** les meilleurs modèles par `GridSearchCV` et **ajuste le seuil de décision** pour favoriser le dépistage (rappel élevé) ;
3. **explique** le modèle : importance des variables par permutation, et règles « SI … ALORS … » extraites d'un arbre de décision ;
4. **segmente les patientes avec K-Means** (non supervisé) en 3 profils de risque, visualisés par ACP ;
5. **déploie** le pipeline final dans une **application web Flask** qui donne la probabilité de diabète, le profil K-Means de la patiente et la position de chacune de ses mesures.

### Algorithmes de Data Mining utilisés

| Tâche | Algorithme(s) | Rôle dans le projet |
|---|---|---|
| Extraction de règles | Arbre de décision (profondeur 3) | Règles lisibles par un médecin |
| Clustering | K-Means (k choisi par coude + silhouette) | Profils de patientes |
| Réduction de dimension | ACP | Visualisation 2D des clusters |

### Résultats

| Métrique (jeu de test, 20 %) | Valeur |
|---|---|
| Modèle retenu | SVM (RBF) calibré, `C=1`, `gamma=0.01` |
| AUC ROC | 0,81 |
| Rappel (diabétiques détectées) | 78 % |
| Accuracy | 71 % |
| Seuil de décision | 0,29 |

| Profil K-Means | Patientes | Taux de diabète |
|---|---|---|
| A · Jeunes, glycémie et IMC normaux | 344 | 14 % |
| B · Plus âgées, grossesses multiples | 250 | 52 % |
| C · Jeunes avec IMC élevé | 173 | 52 % |

La glycémie est de loin la variable la plus déterminante, suivie de l'IMC, du nombre de grossesses et de l'âge.


## 2. Structure du dépôt

```
diabetes-datamining/
├── data/
│   └── pima-indians-diabetes.csv     # jeu de données
├── notebooks/
│   └── TpTraitement_ameliore.ipynb   # analyse complète (exécuté, avec graphiques)
├── models/
│   ├── model.joblib                  # pipeline de classification (imputation + scaler + SVM)
│   ├── kmeans.joblib                 # pipeline de clustering (imputation + scaler + K-Means)
│   └── metadata.json                 # métriques, seuil, profils, importances (lu par l'app)
├── app/
│   ├── app.py                        # serveur Flask + API REST
│   ├── templates/index.html          # interface
│   └── static/style.css, script.js
├── docs/                             # captures d'écran
├── requirements.txt
└── README.md
```

---

## 3. Installation

Prérequis : **Python 3.10 ou plus récent**.

```bash
git clone https://github.com/<votre-compte>/diabetes-datamining.git
cd diabetes-datamining

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

---

## 4. Utilisation

### 4.1 Lancer l'application web

```bash
cd app
python app.py
```

Puis ouvrir **http://127.0.0.1:5000** dans le navigateur.

- Onglet **Prédiction** : saisir les mesures (ou cliquer sur un exemple), puis « Analyser le risque ». Les champs *optionnels* (pression, pli cutané, insuline) peuvent être laissés vides : ils sont imputés comme pendant l'entraînement.
- Onglet **Le modèle** : performances, importance des variables, comparaison des 6 algorithmes et description des profils K-Means.

### 4.2 Ré-entraîner les modèles

Ouvrir et exécuter toutes les cellules du notebook :

```bash
cd notebooks
jupyter notebook TpTraitement_ameliore.ipynb
```

La dernière section régénère `models/model.joblib`, `models/kmeans.joblib` et `models/metadata.json`. C'est nécessaire si vous utilisez une autre version de scikit-learn que 1.9.1.

> Sur Google Colab : téléverser `pima-indians-diabetes.csv` et remplacer `DATA_PATH` par `Path("/content/pima-indians-diabetes.csv")` et `MODELS_DIR` par `Path("/content/models")`.

### 4.3 API REST

`POST /api/predict`

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"pregs":6,"plas":168,"pres":74,"skin":35,"test":210,"BMI":38,"pedi":0.627,"Age":50}'
```

Réponse (extrait) :

```json
{
  "probability": 0.9066,
  "prediction": 1,
  "risk_level": "élevé",
  "threshold": 0.29,
  "cluster": {"id": "1", "name": "B · Plus âgées, grossesses multiples", "diabetes_rate": 0.52},
  "factors": [ ... ],
  "imputed": []
}
```

`GET /api/info` renvoie les métadonnées du modèle (métriques, comparaison, profils).

| Champ | Signification | Unité | Obligatoire |
|---|---|---|---|
| `pregs` | Nombre de grossesses | — | oui |
| `plas` | Glycémie plasmatique 2 h après HGPO | mg/dL | oui |
| `pres` | Pression artérielle diastolique | mm Hg | non |
| `skin` | Pli cutané du triceps | mm | non |
| `test` | Insuline sérique à 2 h | µU/mL | non |
| `BMI` | Indice de masse corporelle | kg/m² | oui |
| `pedi` | Fonction pedigree du diabète | — | oui |
| `Age` | Âge | ans | oui |

---

## 5. Captures d'écran

| Prédiction | Le modèle |
|---|---|
| ![Prédiction](docs/capture_prediction.png) | ![Modèle](docs/capture_modele.png) |

---

## 6. Limites

- Jeu de données petit (768 lignes) et spécifique (femmes d'origine Pima, 21 ans et plus) : les résultats ne se généralisent pas directement à d'autres populations.
- Près de la moitié des valeurs d'insuline et 30 % des plis cutanés sont manquants ; l'imputation par la médiane reste une approximation.
- **Outil pédagogique : il ne remplace pas un diagnostic médical.**

## 7. Technologies

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Jupyter · Flask · HTML/CSS/JavaScript
