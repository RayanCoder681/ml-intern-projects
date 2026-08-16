import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
url = "./../../Data Set For Task/Churn Prdiction Data/churn-bigml-80.csv"

data = pd.read_csv(url)

# print(data.head())
# print(data.info())

#Apply frequency encoding for the state
data['State_Frequency'] = data['State'].map(data['State'].value_counts()) 

#Apply OneHot Encoding for Yes/No feature
encoder = OneHotEncoder(handle_unknown = "ignore", sparse_output = False)
# yes_no_columns = ['International plan','Voice mail plan']
# for column in yes_no_columns :
#     data[column] = encoder.fit_transform(data[column])
#     colonnes = encoder.get_feature_names_out([column])
#     column_encodee = pd.DataFrame(data['column'],column = colonnes)
# print(column_encodee)
# print(data.columns)
# data[' International Plan'] = encoder.fit_transform(data[' International Plan'])
# colonnes = encoder.get_feature_names_out(["Inter_plan"])
# data[' Inter_plan_encodee'] = pd.DataFrame(data[' International Plan'],columns = colonnes) 

data = pd.get_dummies(data, columns=['International Plan'], prefix="Inter_plan")

# encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
# ville_encodee = encoder.fit_transform(df_villes[["ville"]])
# colonnes = encoder.get_feature_names_out(["ville"])
# df_ville_encodee = pd.DataFrame(ville_encodee, columns=colonnes)
# print(df_ville_encodee)