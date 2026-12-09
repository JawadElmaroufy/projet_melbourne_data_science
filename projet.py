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

<<<<<<< HEAD
data_base = data_base.drop(columns=cols_a_supprimer)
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
         print("\nPlafonnement termine sur :", colonnes_aberrantes, "\n")

print("****************************************************Etape 5 :****************************************************") 
=======
data_base = data_base.drop(columns=cols_a_supprimer)
>>>>>>> 17868ba9f1288b544673672c94c1c82cf40222a7
