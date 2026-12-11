import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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


print("****************************************************Etape 3 :****************************************************")

data_base = data_base.dropna(subset=["Price"]).reset_index(drop=True)
cols_a_supprimer = []
for col in data_base.columns:
    if col == "Price":
        continue

    if data_base[col].isna().mean() > 0.70:
        cols_a_supprimer.append(col)
    elif pd.api.types.is_numeric_dtype(data_base[col]):
        data_base[col] = data_base[col].fillna(data_base[col].median())
    else:
        if not data_base[col].mode().empty:
            data_base[col] = data_base[col].fillna(data_base[col].mode()[0])

data_base = data_base.drop(columns=cols_a_supprimer)
print("Colonnes supprimées :", cols_a_supprimer)
print("Le traitement des valeurs manquantes est terminee \n")

print("****************************************************Etape 4 :****************************************************") 
colonnes_aberrantes = ["Price", "Landsize", "BuildingArea", "YearBuilt"] 
fig, axes = plt.subplots(1, len(colonnes_aberrantes), figsize=(15, 4)) 
for i, col in enumerate(colonnes_aberrantes): 
    sns.boxplot(y=data_base[col], ax=axes[i], color="red") 
    axes[i].set(ylabel=col, title=f"Boxplot de {col}") 

fig.tight_layout()
fig.savefig("boxplots_etape4.png", dpi=150)
plt.show() 
    
for col in colonnes_aberrantes:
         Q1 = data_base[col].quantile(0.25)
         Q3 = data_base[col].quantile(0.75) 
         IQR = Q3 - Q1 
         borne_inf = Q1 - 1.5 * IQR
         borne_sup = Q3 + 1.5 * IQR

         # les  valeur négative n'a pas de sens 
         if col != "YearBuilt": borne_inf = max(0, borne_inf) 

         # selon l'IQR 
         masque_iqr = (data_base[col] < borne_inf) | (data_base[col] > borne_sup)
         nb_iqr = masque_iqr.sum() 
         # Score Z 
         z = (data_base[col] - data_base[col].mean()) / data_base[col].std()
         nb_z = (z.abs() > 3).sum() 
         print(f"--- {col} ---") 
         print("  Intervalle IQR : [", round(borne_inf, 2), ";", round(borne_sup, 2), "]")
         print("  Valeurs aberrantes touchées (IQR)      :", nb_iqr, "(", round(nb_iqr / len(data_base) * 100, 2), "% )") 
         print("  Valeurs aberrantes détectées (Score Z) :", nb_z, "(", round(nb_z / len(data_base) * 100, 2), "% )") 
         
         # 3. Traitement
         data_base.loc[data_base[col] > borne_sup, col] = borne_sup 
         data_base.loc[data_base[col] < borne_inf, col] = borne_inf

print("\n Plafonnement termine sur :", colonnes_aberrantes, "\n")



print("****************************************************Etape 5 :****************************************************")

# 1. Extraire l'année et le mois depuis Date 
data_base["Annee"] = data_base["Date"].dt.year
data_base["Mois"] = data_base["Date"].dt.month

# Supprimer Date et les colonnes catégorielles avec trop de catégories
cols_a_supprimer = ["Date", "Suburb", "SellerG", "CouncilArea"]
data_base = data_base.drop(columns=[c for c in cols_a_supprimer if c in data_base.columns])

# 2. Séparer les variables explicatives (X) et la variable cible (y)
X = data_base.drop(columns=["Price"])
y = data_base["Price"]

# 3. Coder les variables catégorielles restantes (Type, Method, Regionname)
X = pd.get_dummies(X, drop_first=True)

# 4. Séparer en données d'apprentissage (80%) et de test (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Normaliser (centrer et réduire) uniquement après la séparation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Taille X_train :", X_train.shape, "| Taille X_test :", X_test.shape, "\n")

print("****************************************************Etape 6 :****************************************************")
# Méthode 1 : Régression Ridge (méthode linéaire avec réglage du paramètre alpha)
modele_ridge = Ridge(alpha=10.0)
modele_ridge.fit(X_train_scaled, y_train)
y_pred_ridge = modele_ridge.predict(X_test_scaled)

# Méthode 2 : Forêt Aléatoire (méthode à base d'arbres avec réglage de n_estimators et max_depth)
modele_rf = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
modele_rf.fit(X_train, y_train)
y_pred_rf = modele_rf.predict(X_test)

print("Entraînement et prédictions terminés.\n")

print("****************************************************Etape 7 :****************************************************")
def evaluer_modele(y_vrai, y_pred):
    r2 = r2_score(y_vrai, y_pred)
    mae = mean_absolute_error(y_vrai, y_pred)
    mse = mean_squared_error(y_vrai, y_pred)
    rmse = np.sqrt(mse)
    mape = mean_absolute_percentage_error(y_vrai, y_pred) * 100
    return {"R2": r2, "MAE": mae, "MSE": mse, "RMSE": rmse, "MAPE (%)": mape}

resultats = pd.DataFrame({
    "Régression Ridge": evaluer_modele(y_test, y_pred_ridge),
    "Forêt Aléatoire (RF)": evaluer_modele(y_test, y_pred_rf)
})
print("Tableau comparatif des performances :\n")
print(resultats.round(3), "\n")

# Graphique : valeurs réelles contre valeurs prédites
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, y_pred, titre, couleur in zip(
    axes,
    [y_pred_ridge, y_pred_rf],
    ["Régression Ridge", "Forêt Aléatoire"],
    ["steelblue", "forestgreen"]
):
    ax.scatter(y_test, y_pred, alpha=0.3, color=couleur, s=15)
    # Diagonale y = x (prédiction parfaite)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", lw=1.5, label="Prédiction parfaite (y = x)")
    ax.set(xlabel="Prix réel (AUD)", ylabel="Prix prédit (AUD)", title=f"Réel vs Prédit : {titre}")
    ax.legend()

fig.tight_layout()
fig.savefig("comparaison_modeles_etape7.png", dpi=150)
plt.show()