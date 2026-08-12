import numpy as np
import pandas as pd 
from sklearn.preprocessing import MinMaxScaler,OneHotEncoder
from sklearn.model_selection import train_test_split

def preprocess_iris(data_url : "./../../Data Set For Task/1) iris.csv"):

    iris = pd.read_csv(data_url)

    # Nombre et proportion de valeurs manquantes par colonne
    diagnostic = pd.DataFrame({
    "missing_values": iris.isna().sum(),
    "pourcentage": (iris.isna().mean() * 100).round(2),
    })
    # print(diagnostic)

    X = iris.iloc[:, :-1].values
    y = iris.iloc[:, -1].values


    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)



    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.fit_transform(X_test)


    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    y_train_encodee = encoder.fit_transform(pd.DataFrame(y_train))
    y_test_encodee = encoder.fit_transform(pd.DataFrame(y_test))
    colonnes = encoder.get_feature_names_out(["species"])
    #Recuperation
    y_train_encoded = pd.DataFrame(y_train_encodee, columns=colonnes)
    y_test_encoded = pd.DataFrame(y_test_encodee, columns=colonnes)

    return (X_train_scaled,X_test_scaled,y_train_encoded,y_test_encoded)