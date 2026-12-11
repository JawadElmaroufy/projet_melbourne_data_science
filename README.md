#  Prédiction des Prix de l'Immobilier à Melbourne | Melbourne Housing Price Prediction

###  Description du Projet
Ce projet de Data Science a pour objectif de nettoyer, analyser et modéliser les données du marché immobilier de Melbourne (`Melbourne_housing_FULL.csv`) afin de prédire le prix de vente des biens immobiliers (`Price`). Le pipeline est conçu de manière rigoureuse pour éviter toute fuite de données (*Data Leakage*).

###  Pipeline & Méthodologie
1. **Exploration des données (Étape 1) :** Chargement du jeu de données, analyse des dimensions, types de variables, statistiques descriptives, valeurs manquantes et doublons.
2. **Nettoyage & Réduction de dimension (Étape 2) :** Suppression des doublons et élimination des colonnes redondantes ou non pertinentes (`Bedroom2`, `Address`, `Suburb`, `SellerG`, `CouncilArea`), ainsi que l'extraction de l'année et du mois depuis `Date`.
3. **Séparation Train / Test :** Suppression des lignes sans cible (`Price`) et découpage **80% Entraînement / 20% Test** (`random_state=42`) *avant* toute transformation statistique.
4. **Gestion des valeurs manquantes (Étape 3) :** Suppression des colonnes ayant plus de 70 % de valeurs manquantes sur `X_train` et imputation par la médiane (variables numériques) et le mode (variables catégorielles) calculés uniquement sur `X_train`.
5. **Traitement des valeurs aberrantes (Étape 4) :** Visualisation par boxplots et plafonnement (*Winsorization* via l'intervalle interquartile IQR) sur `Price`, `Landsize`, `BuildingArea` et `YearBuilt`.
6. **Encodage & Normalisation (Étape 5) :** Encodage *One-Hot* (`pd.get_dummies`) et standardisation (`StandardScaler` ajusté uniquement sur `X_train`).
7. **Modélisation & Optimisation (Étape 6) :** Entraînement et recherche d'hyperparamètres par validation croisée (`GridSearchCV`, $k=5$) pour deux modèles :
   * **Régression Ridge** (linéaire avec régularisation L2, sur données normalisées).
   * **Forêt Aléatoire (`RandomForestRegressor`)** (modèle non linéaire ensembliste).
8. **Évaluation (Étape 7) :** Comparaison des performances sur l'ensemble de test via $R^2$, MAE, MSE, RMSE et MAPE, accompagnée des graphiques *Prix réel vs Prix prédit*.

###  Structure du Dépôt
* `projet.py` : Script Python complet contenant tout le pipeline de traitement et de modélisation.
* `Melbourne_housing_FULL.csv` : Jeu de données brut sur l'immobilier à Melbourne.
* `correlation_etape2.png` : Matrices de corrélation des variables numériques.
* `boxplots_etape4.png` : Boîtes à moustaches avant traitement des valeurs aberrantes.
* `reel_vs_predit_etape7.png` : Comparaison visuelle entre les prix réels et prédits pour Ridge et Random Forest.

###  Installation & Exécution
```bash
# Cloner le dépôt
git clone https://github.com/JawadElmaroufy/projet_melbourne_data_science.git
cd projet_melbourne_data_science

# Installer les dépendances
pip install numpy pandas matplotlib seaborn scikit-learn

# Lancer le script
python projet.py
```
### Auteurs
- Jawad Elmaroufy — @JawadElmaroufy 
- Marouan Bendaoud — @marouanbendaoud
