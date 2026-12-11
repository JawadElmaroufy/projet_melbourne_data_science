import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)


print("****************************************************Etape 1 :****************************************************")
data_base = pd.read_csv("Melbourne_housing_FULL.csv", parse_dates=["Date"])

print("La taille du base de donnees : \n", data_base.shape,"\n")
print("le type des colonnes : \n", data_base.dtypes ,"\n" )

print(" les statistiques du base de donnees: \n", data_base.describe() ,"\n" )
print(" les valeurs manquantes du base de donnees:\n", data_base.isnull().sum() ,"\n" )
print(" les Doublons du base de donnees: \n", data_base.duplicated().sum() ,"\n" )




print("****************************************************Etape 2 :****************************************************")
   # traitement des lignes en double 
nb_lignes = len(data_base)
data_base = data_base.drop_duplicates()
print("On a enleve " , nb_lignes - len(data_base)  , "doublons.  \n")

    ## colonnes redondantes ou inutiles
corr2  = data_base.select_dtypes("number").corr()
corr = data_base[["Rooms", "Bedroom2"]].corr()
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.heatmap(corr2, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1 , ax=axes[0])
axes[0].set(title="Matrice de corrélation (toutes les variables)")

sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1 ,ax=axes[1])
axes[1].set(title="Corrélation entre Rooms et Bedroom2")

colonnes_supprimees = ["Bedroom2", "Address"]
data_base = data_base.drop(columns=colonnes_supprimees)
plt.title("Corrélation entre Rooms et Bedroom2")
plt.tight_layout()
fig.savefig("correlation_etape2.png", dpi=150)
plt.show()
print("Colonnes supprimées (", len(colonnes_supprimees), ") :", colonnes_supprimees)
print("Nouvelle taille de la base :", data_base.shape, "\n")

print("****************************************************Séparation Train / Test :****************************************************")

# 1. Supprimer uniquement les lignes sans Price et préparer Date avant séparation

data_base = data_base.dropna(subset=["Price"]).reset_index(drop=True) # Supprime les lignes sans prix et  Réinitialise l'index (0, 1, 2...) sans ajouter de colonne
data_base["Annee"] = data_base["Date"].dt.year # Extrait uniquement l'année de la colonne Date en entier (int)
data_base["Mois"] = data_base["Date"].dt.month # meme chose avec mois 

cols_inutiles = ["Date", "Suburb", "SellerG", "CouncilArea"] # Liste des colonnes inutiles pour le modèle (déjà extraites ou trop de valeurs uniques)
data_base = data_base.drop(columns=[c for c in cols_inutiles if c in data_base.columns])  # Supprime les colonnes inutiles uniquement si elles existent encore (évite les erreurs à la réexécution)

# 2. Séparer X et y, puis séparer Train (80%) et Test (20%) AVANT tout calcul statistique
X = data_base.drop(columns=["Price"])
y = data_base["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42                               # Fixe la graine aléatoire pour garantir toujours le même découpage 80% / 20%
)                                             
X_train = X_train.copy()
X_test = X_test.copy()
y_train = y_train.copy()
y_test = y_test.copy()

print("****************************************************Etape 3 :****************************************************")
# Médianes et modes calculés UNIQUEMENT sur X_train
cols_a_supprimer = []
for col in X_train.columns:
    if X_train[col].isna().mean() > 0.70:
        cols_a_supprimer.append(col)             # Ajoute le nom de la colonne à la liste pour la supprimer après la boucle
    elif pd.api.types.is_numeric_dtype(X_train[col]):
        mediane_train = X_train[col].median()    # Calcule la médiane sur X_train uniquement (évite le data leakage et résiste aux valeurs aberrantes)
        X_train[col] = X_train[col].fillna(mediane_train)
        X_test[col] = X_test[col].fillna(mediane_train)
    else:
        if not X_train[col].mode().empty:
            mode_train = X_train[col].mode()[0]
            X_train[col] = X_train[col].fillna(mode_train)
            X_test[col] = X_test[col].fillna(mode_train)

X_train = X_train.drop(columns=cols_a_supprimer)
X_test = X_test.drop(columns=cols_a_supprimer)
print("Valeurs manquantes restantes (Train / Test) :", X_train.isnull().sum().sum(), "/", X_test.isnull().sum().sum())
print("Colonnes supprimées :", cols_a_supprimer, "\n")

print("****************************************************Etape 4 :****************************************************")
colonnes_x_aberrantes = ["Landsize", "BuildingArea", "YearBuilt"]

# 1. Boxplots sur les données d'entraînement uniquement
fig, axes = plt.subplots(1, 4, figsize=(15, 4))
sns.boxplot(y=y_train, ax=axes[0], color="red")
axes[0].set(ylabel="Price", title="Boxplot de Price (Train)")

for i, col in enumerate(colonnes_x_aberrantes, start=1):
    sns.boxplot(y=X_train[col], ax=axes[i], color="red")
    axes[i].set(ylabel=col, title=f"Boxplot de {col} (Train)")

fig.tight_layout()
fig.savefig("boxplots_etape4.png", dpi=150)
plt.show()

# 2. Détection et plafonnement de Price (bornes calculées sur y_train)
Q1_y = y_train.quantile(0.25)
Q3_y = y_train.quantile(0.75)
IQR_y = Q3_y - Q1_y
borne_inf_y = max(0, Q1_y - 1.5 * IQR_y)   # no price negatif
borne_sup_y = Q3_y + 1.5 * IQR_y           # max price

masque_iqr_y = (y_train < borne_inf_y) | (y_train > borne_sup_y)  # true if price inf de born_inf_y ou sup de born_sup_y
nb_iqr_y = masque_iqr_y.sum()            # nbr des valeurs aberrantes


z_y = (y_train - y_train.mean()) / y_train.std() 
nb_z_y = (z_y.abs() > 3).sum()

print("--- Price (Train) ---")
print("  Intervalle IQR : [", round(borne_inf_y, 2), ";", round(borne_sup_y, 2), "]")
print("  Valeurs aberrantes touchées (IQR)      :", nb_iqr_y, "(", round(nb_iqr_y / len(y_train) * 100, 2), "% )")
print("  Valeurs aberrantes détectées (Score Z) :", nb_z_y, "(", round(nb_z_y / len(y_train) * 100, 2), "% )")

y_train.loc[y_train > borne_sup_y] = borne_sup_y
y_train.loc[y_train < borne_inf_y] = borne_inf_y
y_test.loc[y_test > borne_sup_y] = borne_sup_y
y_test.loc[y_test < borne_inf_y] = borne_inf_y

# 3. Détection et plafonnement des variables explicatives (bornes calculées sur X_train)
for col in colonnes_x_aberrantes:
    Q1 = X_train[col].quantile(0.25)
    Q3 = X_train[col].quantile(0.75)
    IQR = Q3 - Q1
    borne_inf = Q1 - 1.5 * IQR
    borne_sup = Q3 + 1.5 * IQR

    if col != "YearBuilt":
        borne_inf = max(0, borne_inf)

    masque_iqr = (X_train[col] < borne_inf) | (X_train[col] > borne_sup)
    nb_iqr = masque_iqr.sum()
    z = (X_train[col] - X_train[col].mean()) / X_train[col].std()
    nb_z = (z.abs() > 3).sum()

    print(f"--- {col} (Train) ---")
    print("  Intervalle IQR : [", round(borne_inf, 2), ";", round(borne_sup, 2), "]")
    print("  Valeurs aberrantes touchées (IQR)      :", nb_iqr, "(", round(nb_iqr / len(X_train) * 100, 2), "% )")
    print("  Valeurs aberrantes détectées (Score Z) :", nb_z, "(", round(nb_z / len(X_train) * 100, 2), "% )")

    X_train.loc[X_train[col] > borne_sup, col] = borne_sup
    X_train.loc[X_train[col] < borne_inf, col] = borne_inf
    X_test.loc[X_test[col] > borne_sup, col] = borne_sup
    X_test.loc[X_test[col] < borne_inf, col] = borne_inf

print("\nPlafonnement terminé sur : ['Price', 'Landsize', 'BuildingArea', 'YearBuilt']\n")



print("****************************************************Etape 5 :****************************************************")
# Encodage catégoriel et alignement des colonnes
X_train = pd.get_dummies(X_train, drop_first=True)
X_test = pd.get_dummies(X_test, drop_first=True)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# Normalisation (fit uniquement sur X_train)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Taille X_train :", X_train.shape, "| Taille X_test :", X_test.shape, "\n")

print("****************************************************Etape 6 :****************************************************")

#ridge(Régression linéaire avec pénalité) : utilisons scaled data
ridge_search = GridSearchCV(Ridge(),{"alpha" : [0.01,0.1,1,10,100]},cv=5)
ridge_search.fit(X_train_scaled, y_train)
y_pred_ridge = ridge_search.predict(X_test_scaled)

#Forêt aléatoire(non linéaire) : on n'est pas besoin de scaled data
forest_search = GridSearchCV(RandomForestRegressor(n_estimators=100, random_state=42,n_jobs=-1),{"max_depth" : [10,20,None]},cv=5)
forest_search.fit(X_train_scaled , y_train)
y_pred_forest = forest_search.predict(X_test_scaled)

#meilleur parametre
print("Meilleur paramètre Ridge :", ridge_search.best_params_)
print("Meilleur paramètre Random Forest :", forest_search.best_params_)

print("****************************************************Etape 7 :****************************************************")

def evaluer(y_reel, y_predict):
    return{
        "R2" : r2_score(y_reel,y_predict),
        "MAE" : mean_absolute_error(y_reel,y_predict),
        "MSE" : mean_squared_error(y_reel,y_predict),
        "RMSE" : np.sqrt(mean_squared_error(y_reel,y_predict)),
        "MAPE" : mean_absolute_percentage_error(y_reel,y_predict)
    }
Resultats = pd.DataFrame({
    "Ridge" : evaluer(y_test,y_pred_ridge),
    "foret aleatoire" : evaluer(y_test,y_pred_forest)
}).T

fig , axes = plt.subplot(1 ,2 ,figsize=(15, 4) ,sharex=True ,sharey= True)

for ax,nom, y_pred in zip(axes,["Ridge","forest aleatoire"],[y_pred_ridge,y_pred_forest]):
    ax.scatter(y_test ,y_pred ,s=8 ,alpha = 0.4)
    limits = [y_test.min(),y_test.max()]
    ax.plot(limits ,limits ,color = "red")
    ax.set(title=nom, xlabel="Prix réel", ylabel="Prix prédit")

fig.tight_layout()
fig.savefig("reel_vs_predit_etape7.png", dpi=150)
plt.show()