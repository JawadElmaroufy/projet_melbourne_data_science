import numpy as np
import pandas as pd

data_base = pd.read_csv("C:/Users/msi/OneDrive/Desktop/python_data/Projet/Melbourne_housing_FULL.csv", parse_dates=["Date"])

print(data_base.head(3))