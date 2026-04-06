# 🚀 API de Prédiction du Churn Client (Telco)

Bienvenue dans ce projet de prédiction du **churn** (attrition client) basé sur le dataset "Telco Customer Churn". Ce projet propose une solution complète, allant de l'entraînement d'un modèle de Machine Learning à son déploiement via une API Flask avec une interface web moderne.

## 📋 Aperçu du Projet

L'objectif est d'aider les entreprises de télécommunications à identifier les clients susceptibles de résilier leur abonnement. En utilisant un algorithme **Random Forest**, nous analysons les comportements des clients pour prédire la probabilité de départ.

### Fonctionnalités clés :
- **Entraînement Automatisé** : Script de nettoyage, preprocessing et entraînement du modèle.
- **Exploration des Données** : Utilisation du dataset Telco (format CSV).
- **API REST** : Endpoint `/predict` pour envoyer des données client et recevoir une prédiction immédiate.
- **Interface Web Premium** : Design moderne et "glassmorphic" pour tester le modèle manuellement.

---

## 🛠️ Stack Technique

- **Langage** : Python 3.10+
- **Machine Learning** : Scikit-learn (Random Forest), Pandas, NumPy.
- **Backend API** : Flask.
- **Frontend** : HTML5, CSS3 (Vanilla CSS).
- **Sérialisation** : Joblib.

---

## 🚀 Installation et Utilisation

### 1. Cloner le projet
```bash
git clone <url-du-repo>
cd "API de prédiction du churn client"
```

### 2. Installer les dépendances
Il est recommandé d'utiliser un environnement virtuel :
```bash
python -m venv venv
# Sur Windows :
venv\Scripts\activate
# Sur Linux/Mac :
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Entraîner le modèle
Avant de lancer l'API, vous devez générer les fichiers du modèle (`model.joblib`) :
```bash
python train_model.py
```
*Le script affichera les métriques de performance (Précision, Rappel, Score F1).*

### 4. Lancer l'application Flask
```bash
python app.py
```
L'application sera disponible sur `http://127.0.0.1:5000`.

---

## 📁 Structure du Projet

```text
├── app.py                      # Application Flask (API & Routage)
├── train_model.py              # Script d'entraînement du modèle
├── requirements.txt            # Liste des dépendances Python
├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Dataset original
├── model.joblib                # Modèle Random Forest entraîné
├── preprocessing_artifacts.joblib # Scaler et colonnes de référence
├── static/
│   └── style.css               # Design UI (Glassmorphism)
└── templates/
    └── index.html              # Interface utilisateur (Formulaire)
```

---

## 📊 Détails du Modèle

- **Modèle** : `Random Forest Classifier` (100 estimateurs).
- **Preprocessing** :
  - Conversion des types (ex: `TotalCharges`).
  - Encodage "One-Hot" des variables catégorielles.
  - Mise à l'échelle (Standard Scaling) des variables numériques (`tenure`, `MonthlyCharges`).
- **Évaluation** : Le modèle est évalué sur un set de test (20%) avec l'affichage de la matrice de confusion.

---

## 🤝 Contribution

Les contributions sont les bienvenues ! N'hésitez pas à ouvrir une *Issue* ou à soumettre une *Pull Request* pour améliorer le modèle ou le design de l'interface.

---

*Développé avec ❤️ pour l'analyse de données et le déploiement de modèles ML.*
