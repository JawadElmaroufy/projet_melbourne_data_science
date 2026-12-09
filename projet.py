import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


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
data_base.drop_duplicates()
print("On a enleve " , nb_lignes - len(data_base)  , "doublons.  \n")

    ## colonnes redondantes ou inutiles

corr = data_base[["Rooms", "Bedroom2"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
colonnes_supprimees = ["Bedroom2", "Address"]
data_base = data_base.drop(columns=colonnes_supprimees)
plt.title("Corrélation entre Rooms et Bedroom2")
plt.tight_layout()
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