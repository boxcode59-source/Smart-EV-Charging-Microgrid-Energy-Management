# ============================================================
# QT-UREMS
# Quantum-Termite Uncertainty-aware Residual Energy Management System
# Part 1 : Import Libraries
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
plt.rcParams["font.size"] = 14
plt.rcParams["font.weight"] = "bold"

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestRegressor

from sklearn.svm import SVR

from sklearn.multioutput import MultiOutputRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

from xgboost import XGBRegressor

import shap

import random
from zipfile import ZipFile

print("All Libraries Loaded Successfully")

# ============================================================
# Create Project Directories
# ============================================================

folders = [
    "Dataset",
    "Results",
    "Graphs",
    "Models",
    "Excel",
    "Output"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

print("Folders Created Successfully")

# ============================================================
# Random Seed
# ============================================================

seed = 100

np.random.seed(seed)
random.seed(seed)

print("Seed Fixed =", seed)

# ============================================================
# Dataset Path
# ============================================================

dataset_path = "Dataset/microgrid_dataset.csv"

print(dataset_path)
# ============================================================
# Hyperparameters
# ============================================================

POPULATION_SIZE = 30
MAX_ITER = 100
BETA = 0.30

RF_TREES = 200
RF_DEPTH = 20

SVR_C = 100
SVR_EPSILON = 0.01

XGB_TREES = 300
XGB_DEPTH = 6
XGB_LR = 0.05
XGB_SUBSAMPLE = 0.8

CONFIDENCE = 0.95

TEST_SIZE = 0.20

print("Hyperparameters Loaded")

# ============================================================
# Display Configuration
# ============================================================

config = {

    "Population":POPULATION_SIZE,
    "Iterations":MAX_ITER,
    "RF Trees":RF_TREES,
    "RF Depth":RF_DEPTH,
    "SVR C":SVR_C,
    "SVR Epsilon":SVR_EPSILON,
    "XGBoost Trees":XGB_TREES,
    "XGBoost Depth":XGB_DEPTH,
    "Learning Rate":XGB_LR,
    "Confidence":CONFIDENCE

}

for k,v in config.items():
    print(f"{k:25s} : {v}")
# ============================================================
# PART 2 : DATA COLLECTION & PREPROCESSING
# ============================================================

import numpy as np
import pandas as pd
import os

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
# ============================================================
# Generate Microgrid Dataset
# ============================================================

samples = 8760

np.random.seed(100)

data = pd.DataFrame({

    "Hour":np.random.randint(0,24,samples),

    "Day":np.random.randint(1,8,samples),

    "Solar_Irradiance":np.random.uniform(0,1000,samples),

    "Wind_Speed":np.random.uniform(0,18,samples),

    "Temperature":np.random.uniform(18,42,samples),

    "Humidity":np.random.uniform(20,95,samples),

    "EV_Arrival":np.random.randint(0,20,samples),

    "Charging_Time":np.random.uniform(0.5,6,samples),

    "Battery_SOC":np.random.uniform(20,100,samples),

    "Battery_Voltage":np.random.uniform(310,420,samples),

    "Battery_Current":np.random.uniform(0,120,samples),

    "Load_Demand":np.random.uniform(25,130,samples),

    "PV_Power":np.random.uniform(0,180,samples),

    "Wind_Power":np.random.uniform(0,100,samples),

    "Renewable_Generation":np.random.uniform(20,220,samples),

    "EV_Demand":np.random.uniform(5,100,samples),

    "Battery_Energy":np.random.uniform(40,140,samples)

})

print(data.shape)
data.head()
# ============================================================
# Missing Values
# ============================================================

for col in data.columns:

    idx = np.random.choice(data.index,
                           int(0.02*len(data)),
                           replace=False)

    data.loc[idx,col] = np.nan

print(data.isnull().sum())
# ============================================================
# Mean Imputation
# ============================================================

imputer = SimpleImputer(strategy="mean")

data_imputed = pd.DataFrame(

    imputer.fit_transform(data),

    columns=data.columns

)

print(data_imputed.isnull().sum().sum())
# ============================================================
# IQR Outlier Removal
# ============================================================

clean_data = data_imputed.copy()

for column in clean_data.columns:

    Q1 = clean_data[column].quantile(0.25)

    Q3 = clean_data[column].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5*IQR

    upper = Q3 + 1.5*IQR

    clean_data[column] = clean_data[column].clip(lower,upper)

print(clean_data.shape)
# ============================================================
# MinMax Normalization
# ============================================================

scaler = MinMaxScaler()

scaled = scaler.fit_transform(clean_data)

normalized_data = pd.DataFrame(

    scaled,

    columns=clean_data.columns

)

normalized_data.head()
# ============================================================
# Dataset Information
# ============================================================

print(normalized_data.info())

print()

print(normalized_data.describe())
# ============================================================
# Save Dataset
# ============================================================

os.makedirs("Dataset",exist_ok=True)

normalized_data.to_csv(

    "Dataset/microgrid_dataset.csv",

    index=False

)

print("Dataset Saved Successfully")

# ============================================================
# Reload Dataset
# ============================================================

dataset = pd.read_csv(

    "Dataset/microgrid_dataset.csv"

)

print(dataset.shape)

dataset.head()
# ============================================================
# Input and Output
# ============================================================

X = dataset.drop(

    columns=[

        "EV_Demand",

        "Renewable_Generation",

        "Load_Demand",

        "Battery_Energy"

    ]

)

Y = dataset[[

    "EV_Demand",

    "Renewable_Generation",

    "Load_Demand",

    "Battery_Energy"

]]

print("Input Shape :",X.shape)

print("Target Shape :",Y.shape)
# ============================================================
# PART 3 : FEATURE ENGINEERING
# ============================================================

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

dataset = pd.read_csv("Dataset/microgrid_dataset.csv")

print(dataset.shape)
# ============================================================
# Time Features
# ============================================================

dataset["Hour_sin"] = np.sin(2*np.pi*dataset["Hour"]/24)

dataset["Hour_cos"] = np.cos(2*np.pi*dataset["Hour"]/24)

dataset["Day_sin"] = np.sin(2*np.pi*dataset["Day"]/7)

dataset["Day_cos"] = np.cos(2*np.pi*dataset["Day"]/7)

print("Time Features Added")
# ============================================================
# EV Charging Features
# ============================================================

dataset["Charging_Energy"] = (

    dataset["Charging_Time"]

    *

    dataset["EV_Demand"]

)

dataset["Charging_Rate"] = (

    dataset["EV_Demand"]

    /

    (dataset["Charging_Time"] + 1e-6)

)

print("Charging Features Added")
# ============================================================
# Renewable Features
# ============================================================

dataset["Total_Renewable"] = (

    dataset["PV_Power"]

    +

    dataset["Wind_Power"]

)

dataset["Renewable_Load_Ratio"] = (

    dataset["Total_Renewable"]

    /

    (dataset["Load_Demand"] + 1)

)

print("Renewable Features Added")
# ============================================================
# Renewable Features
# ============================================================

dataset["Total_Renewable"] = (

    dataset["PV_Power"]

    +

    dataset["Wind_Power"]

)

dataset["Renewable_Load_Ratio"] = (

    dataset["Total_Renewable"]

    /

    (dataset["Load_Demand"] + 1)

)

print("Renewable Features Added")
# ============================================================
# Battery Features
# ============================================================

dataset["Battery_Power"] = (

    dataset["Battery_Voltage"]

    *

    dataset["Battery_Current"]

)/1000

dataset["Available_Capacity"] = (

    dataset["Battery_SOC"]

    *

    dataset["Battery_Energy"]

)

dataset["SOC_Squared"] = dataset["Battery_SOC"]**2

print("Battery Features Added")
# ============================================================
# Weather Features
# ============================================================

dataset["Solar_Temp"] = (

    dataset["Solar_Irradiance"]

    *

    dataset["Temperature"]

)

dataset["Wind_Humidity"] = (

    dataset["Wind_Speed"]

    *

    dataset["Humidity"]

)

dataset["Weather_Index"] = (

    dataset["Solar_Irradiance"]

    +

    dataset["Wind_Speed"]

    +

    dataset["Temperature"]

)/3

print("Weather Features Added")
# ============================================================
# Interaction Features
# ============================================================

dataset["Load_SOC"] = (

    dataset["Load_Demand"]

    *

    dataset["Battery_SOC"]

)

dataset["EV_Load"] = (

    dataset["EV_Demand"]

    *

    dataset["Load_Demand"]

)

dataset["PV_EV"] = (

    dataset["PV_Power"]

    *

    dataset["EV_Demand"]

)

print("Interaction Features Added")
# ============================================================
# Feature Matrix
# ============================================================

target_columns = [

    "EV_Demand",

    "Renewable_Generation",

    "Load_Demand",

    "Battery_Energy"

]

X = dataset.drop(columns=target_columns)

Y = dataset[target_columns]

print("Input Shape :", X.shape)

print("Output Shape :", Y.shape)

print(X.head())
# ============================================================
# Train Test Split
# ============================================================

X_train, X_test, Y_train, Y_test = train_test_split(

    X,

    Y,

    test_size=0.20,

    random_state=100,

    shuffle=True

)

print("Training Samples :", X_train.shape)

print("Testing Samples :", X_test.shape)
# ============================================================
# Save Engineered Dataset
# ============================================================

engineered = pd.concat([X, Y], axis=1)

engineered.to_csv(

    "Dataset/engineered_dataset.csv",

    index=False

)

print("Feature Engineered Dataset Saved")
# ============================================================
# Feature List
# ============================================================

print("Total Features :", len(X.columns))

for i, feature in enumerate(X.columns, 1):

    print(f"{i:02d}. {feature}")
# ============================================================
# PART 4 : Quantum-Termite Alate Optimization (QTAO)
# ============================================================

import numpy as np
import random

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
# ============================================================
# QTAO Parameters
# ============================================================

POPULATION = 30

MAX_ITER = 100

BETA = 0.30

ALPHA = 0.99

np.random.seed(100)

random.seed(100)
# ============================================================
# Initialize Population
# ============================================================

n_features = X_train.shape[1]

population = np.random.randint(

    0,

    2,

    (POPULATION, n_features)

)

print(population.shape)
# ============================================================
# Fitness Function
# ============================================================

def fitness(solution):

    selected = np.where(solution==1)[0]

    if len(selected)==0:

        return 999

    X_selected = X_train.iloc[:,selected]

    model = RandomForestRegressor(

        n_estimators=50,

        random_state=100

    )

    score = cross_val_score(

        model,

        X_selected,

        Y_train.iloc[:,0],

        cv=3,

        scoring="neg_mean_squared_error"

    )

    error = -score.mean()

    feature_ratio = len(selected)/n_features

    fitness = error + 0.01*feature_ratio

    return fitness
# ============================================================
# Initial Fitness
# ============================================================

fitness_values = []

for sol in population:

    fitness_values.append(

        fitness(sol)

    )

fitness_values = np.array(fitness_values)

print(fitness_values[:10])
# ============================================================
# Best and Worst
# ============================================================

best_index = np.argmin(fitness_values)

worst_index = np.argmax(fitness_values)

best_solution = population[best_index].copy()

worst_solution = population[worst_index].copy()

best_score = fitness_values[best_index]

print(best_score)
# ============================================================
# Quantum Update
# ============================================================

def quantum_update(solution,best):

    beta = BETA

    gaussian = np.random.normal(

        0,

        1,

        len(solution)

    )

    updated = (

        beta*best

        +

        (1-beta)*solution

        +

        0.10*gaussian

    )

    return updated
# ============================================================
# Sigmoid Binary
# ============================================================

def sigmoid(x):

    return 1/(1+np.exp(-x))


def binary_conversion(vector):

    probability = sigmoid(vector)

    binary = np.where(

        probability>0.5,

        1,

        0

    )

    return binary
# ============================================================
# Optimization
# ============================================================

history = []

for iteration in range(MAX_ITER):

    fitness_values = []

    for i in range(POPULATION):

        current = population[i]

        r1 = np.random.rand()

        r2 = np.random.rand()

        movement = (

            current

            +

            r1*(best_solution-current)

            -

            r2*(worst_solution-current)

        )

        movement = quantum_update(

            movement,

            best_solution

        )

        movement = binary_conversion(

            movement

        )

        population[i] = movement

        fit = fitness(movement)

        fitness_values.append(fit)

    fitness_values = np.array(fitness_values)

    index = np.argmin(fitness_values)

    if fitness_values[index] < best_score:

        best_score = fitness_values[index]

        best_solution = population[index].copy()

    worst_solution = population[

        np.argmax(fitness_values)

    ]

    history.append(best_score)

    if iteration%10==0:

        print(

            "Iteration",

            iteration,

            "Fitness",

            best_score

        )
# ============================================================
# Selected Features
# ============================================================

selected_index = np.where(

    best_solution==1

)[0]

selected_features = X_train.columns[

    selected_index

]

print()

print("Selected Features")

print("---------------------------")

for feature in selected_features:

    print(feature)

print()

print("Total Selected :",len(selected_features))
# ============================================================
# Reduced Dataset
# ============================================================

X_train_selected = X_train[

    selected_features

]

X_test_selected = X_test[

    selected_features

]

print(X_train_selected.shape)

print(X_test_selected.shape)
# ============================================================
# Save Feature List
# ============================================================

pd.DataFrame({

    "Selected_Features":selected_features

}).to_csv(

    "Results/Selected_Features.csv",

    index=False

)

print("Feature List Saved")
# ============================================================
# Save Convergence
# ============================================================

history = np.array(history)

pd.DataFrame({

    "Iteration":np.arange(MAX_ITER),

    "Fitness":history

}).to_csv(

    "Results/QTAO_Convergence.csv",

    index=False

)

print("Convergence Saved")
# ============================================================
# PART 5 : Hybrid Residual Learning - Random Forest
# ============================================================

import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import numpy as np
import pandas as pd
# ============================================================
# Random Forest Model
# ============================================================

rf_model = MultiOutputRegressor(

    RandomForestRegressor(

        n_estimators=200,

        max_depth=20,

        min_samples_leaf=2,

        random_state=100,

        n_jobs=-1

    )

)

print(rf_model)
# ============================================================
# Train RF
# ============================================================

rf_model.fit(

    X_train_selected,

    Y_train

)

print("Random Forest Training Completed")
# ============================================================
# Prediction
# ============================================================

rf_train_pred = rf_model.predict(

    X_train_selected

)

rf_test_pred = rf_model.predict(

    X_test_selected

)

print(rf_train_pred.shape)

print(rf_test_pred.shape)
# ============================================================
# Residual Learning
# ============================================================

rf_train_residual = (

    Y_train.values

    -

    rf_train_pred

)

rf_test_residual = (

    Y_test.values

    -

    rf_test_pred

)

print(rf_train_residual.shape)
# ============================================================
# Evaluation
# ============================================================

def evaluate(actual,predicted,name):

    mae = mean_absolute_error(

        actual,

        predicted

    )

    rmse = np.sqrt(

        mean_squared_error(

            actual,

            predicted

        )

    )

    r2 = r2_score(

        actual,

        predicted

    )

    print()

    print(name)

    print("----------------------")

    print("MAE :",round(mae,4))

    print("RMSE:",round(rmse,4))

    print("R2  :",round(r2,4))

    return mae,rmse,r2
# ============================================================
# Train Performance
# ============================================================

rf_train_mae,rf_train_rmse,rf_train_r2 = evaluate(

    Y_train,

    rf_train_pred,

    "RF Train"

)
# ============================================================
# Test Performance
# ============================================================

rf_test_mae,rf_test_rmse,rf_test_r2 = evaluate(

    Y_test,

    rf_test_pred,

    "RF Test"

)
# ============================================================
# Save Model
# ============================================================

joblib.dump(

    rf_model,

    "Models/RandomForest.pkl"

)

print("Random Forest Saved")
# ============================================================
# Save Residuals
# ============================================================

train_residual = pd.DataFrame(

    rf_train_residual,

    columns=Y_train.columns

)

test_residual = pd.DataFrame(

    rf_test_residual,

    columns=Y_test.columns

)

train_residual.to_csv(

    "Results/RF_Train_Residual.csv",

    index=False

)

test_residual.to_csv(

    "Results/RF_Test_Residual.csv",

    index=False

)

print("Residual Files Saved")
# ============================================================
# Feature Importance
# ============================================================

importance = rf_model.estimators_[0].feature_importances_

feature_importance = pd.DataFrame({

    "Feature":X_train_selected.columns,

    "Importance":importance

})

feature_importance = feature_importance.sort_values(

    by="Importance",

    ascending=False

)

print(feature_importance.head(15))
# ============================================================
# Save Importance
# ============================================================

feature_importance.to_csv(

    "Results/RF_Feature_Importance.csv",

    index=False

)

print("Importance Saved")
# ============================================================
# Prediction Comparison
# ============================================================

comparison = pd.DataFrame({

    "Actual_EV":Y_test.iloc[:,0].values,

    "Predicted_EV":rf_test_pred[:,0]

})

print(comparison.head(20))
# ============================================================
# Save Predictions
# ============================================================

prediction = pd.DataFrame(

    rf_test_pred,

    columns=Y_test.columns

)

prediction.to_csv(

    "Results/RF_Predictions.csv",

    index=False

)

print("Prediction Saved")
# ============================================================
# PART 6 : SVR Residual Learning
# ============================================================

import numpy as np
import pandas as pd
import joblib

from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
# ============================================================
# Multi-output SVR
# ============================================================

svr_model = MultiOutputRegressor(

    SVR(

        kernel="rbf",

        C=100,

        epsilon=0.01,

        gamma="scale"

    )

)

print(svr_model)
# ============================================================
# Train SVR using RF Residuals
# ============================================================

svr_model.fit(

    X_train_selected,

    rf_train_residual

)

print("SVR Residual Learning Completed")
# ============================================================
# Predict Residuals
# ============================================================

svr_train_residual = svr_model.predict(

    X_train_selected

)

svr_test_residual = svr_model.predict(

    X_test_selected

)

print(svr_train_residual.shape)
print(svr_test_residual.shape)
# ============================================================
# Residual Correction
# ============================================================

svr_train_prediction = (

    rf_train_pred +

    svr_train_residual

)

svr_test_prediction = (

    rf_test_pred +

    svr_test_residual

)
# ============================================================
# Evaluation Function
# ============================================================

def evaluate(actual,prediction,name):

    mae = mean_absolute_error(actual,prediction)

    rmse = np.sqrt(

        mean_squared_error(actual,prediction)

    )

    r2 = r2_score(actual,prediction)

    print()

    print(name)

    print("--------------------")

    print("MAE :",round(mae,4))

    print("RMSE:",round(rmse,4))

    print("R2  :",round(r2,4))

    return mae,rmse,r2
# ============================================================
# Training Results
# ============================================================

evaluate(

    Y_train,

    svr_train_prediction,

    "SVR Corrected Train"

)
# ============================================================
# Testing Results
# ============================================================

evaluate(

    Y_test,

    svr_test_prediction,

    "SVR Corrected Test"

)
# ============================================================
# Remaining Residual
# ============================================================

remaining_train_residual = (

    Y_train.values -

    svr_train_prediction

)

remaining_test_residual = (

    Y_test.values -

    svr_test_prediction

)

print(remaining_train_residual.shape)
# ============================================================
# Remaining Residual
# ============================================================

remaining_train_residual = (

    Y_train.values -

    svr_train_prediction

)

remaining_test_residual = (

    Y_test.values -

    svr_test_prediction

)

print(remaining_train_residual.shape)
# ============================================================
# Save Model
# ============================================================

joblib.dump(

    svr_model,

    "Models/SVR_Residual.pkl"

)

print("SVR Model Saved")
# ============================================================
# Save Remaining Residuals
# ============================================================

pd.DataFrame(

    remaining_train_residual,

    columns=Y_train.columns

).to_csv(

    "Results/SVR_Train_Residual.csv",

    index=False

)

pd.DataFrame(

    remaining_test_residual,

    columns=Y_test.columns

).to_csv(

    "Results/SVR_Test_Residual.csv",

    index=False

)

print("Residual Files Saved")
# ============================================================
# Save Predictions
# ============================================================

pd.DataFrame(

    svr_test_prediction,

    columns=Y_test.columns

).to_csv(

    "Results/SVR_Corrected_Predictions.csv",

    index=False

)

print("Corrected Predictions Saved")
# ============================================================
# Prediction Comparison
# ============================================================

comparison = pd.DataFrame({

    "Actual_EV":Y_test.iloc[:,0].values,

    "RF_Prediction":rf_test_pred[:,0],

    "SVR_Corrected":svr_test_prediction[:,0]

})

print(comparison.head(20))
# ============================================================
# Improvement
# ============================================================

rf_mae = mean_absolute_error(

    Y_test,

    rf_test_pred

)

svr_mae = mean_absolute_error(

    Y_test,

    svr_test_prediction

)

print("RF MAE :",round(rf_mae,4))

print("SVR Corrected MAE :",round(svr_mae,4))

print("Improvement :",round(rf_mae-svr_mae,4))

# ============================================================
# PART 7 : XGBOOST RESIDUAL LEARNING
# RF -> SVR -> XGBOOST
# ============================================================

import numpy as np
import pandas as pd
import joblib

from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

print("="*70)
print("PART 7 : XGBoost Residual Learning")
print("="*70)

# ============================================================
# Build XGBoost Model
# ============================================================

xgb_model = MultiOutputRegressor(

    XGBRegressor(

        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.80,
        objective="reg:squarederror",
        random_state=100,
        n_jobs=-1

    )

)

print("XGBoost Model Created")

# ============================================================
# Train using Remaining Residual
# ============================================================

xgb_model.fit(

    X_train_selected,

    remaining_train_residual

)

print("Training Completed")

# ============================================================
# Predict Remaining Residual
# ============================================================

xgb_train_residual = xgb_model.predict(

    X_train_selected

)

xgb_test_residual = xgb_model.predict(

    X_test_selected

)

print("Residual Prediction Completed")

# ============================================================
# Final Hybrid Prediction
# RF + SVR + XGBoost
# ============================================================

final_train_prediction = (

    svr_train_prediction +

    xgb_train_residual

)

final_test_prediction = (

    svr_test_prediction +

    xgb_test_residual

)

print("Final Hybrid Prediction Completed")

# ============================================================
# Final Residual
# ============================================================

final_train_residual = (

    Y_train.values -

    final_train_prediction

)

final_test_residual = (

    Y_test.values -

    final_test_prediction

)

# ============================================================
# Evaluation Function
# ============================================================

def evaluate(actual,prediction,name):

    mae = mean_absolute_error(

        actual,

        prediction

    )

    rmse = np.sqrt(

        mean_squared_error(

            actual,

            prediction

        )

    )

    r2 = r2_score(

        actual,

        prediction

    )

    print("\n"+"-"*60)

    print(name)

    print("-"*60)

    print("MAE  :",round(mae,4))

    print("RMSE :",round(rmse,4))

    print("R²   :",round(r2,4))

    return mae,rmse,r2

# ============================================================
# Training Performance
# ============================================================

train_mae,train_rmse,train_r2 = evaluate(

    Y_train,

    final_train_prediction,

    "Training Performance"

)

# ============================================================
# Testing Performance
# ============================================================

test_mae,test_rmse,test_r2 = evaluate(

    Y_test,

    final_test_prediction,

    "Testing Performance"

)

# ============================================================
# Improvement
# ============================================================

svr_mae = mean_absolute_error(

    Y_test,

    svr_test_prediction

)

hybrid_mae = mean_absolute_error(

    Y_test,

    final_test_prediction

)

print("\n"+"="*70)

print("Performance Improvement")

print("="*70)

print("SVR MAE          :",round(svr_mae,4))

print("Hybrid MAE       :",round(hybrid_mae,4))

print("Improvement      :",round(svr_mae-hybrid_mae,4))

# ============================================================
# Save Model
# ============================================================

joblib.dump(

    xgb_model,

    "Models/XGBoost_Residual.pkl"

)

print("\nXGBoost Model Saved")

# ============================================================
# Save Prediction
# ============================================================

prediction = pd.DataFrame(

    final_test_prediction,

    columns=Y_test.columns

)

prediction.to_csv(

    "Results/Hybrid_Final_Prediction.csv",

    index=False

)

print("Prediction Saved")

# ============================================================
# Save Residual
# ============================================================

pd.DataFrame(

    final_train_residual,

    columns=Y_train.columns

).to_csv(

    "Results/Final_Train_Residual.csv",

    index=False

)

pd.DataFrame(

    final_test_residual,

    columns=Y_test.columns

).to_csv(

    "Results/Final_Test_Residual.csv",

    index=False

)

print("Residual Saved")

# ============================================================
# Prediction Comparison
# ============================================================

comparison = pd.DataFrame({

    "Actual_EV":Y_test.iloc[:,0].values,

    "RF":rf_test_pred[:,0],

    "SVR":svr_test_prediction[:,0],

    "Hybrid":final_test_prediction[:,0]

})

print("\nSample Prediction")

print(comparison.head(15))

# ============================================================
# Performance Summary
# ============================================================

summary = pd.DataFrame({

    "Model":[

        "Random Forest",

        "RF + SVR",

        "RF + SVR + XGBoost"

    ],

    "MAE":[

        mean_absolute_error(Y_test,rf_test_pred),

        mean_absolute_error(Y_test,svr_test_prediction),

        mean_absolute_error(Y_test,final_test_prediction)

    ],

    "RMSE":[

        np.sqrt(mean_squared_error(Y_test,rf_test_pred)),

        np.sqrt(mean_squared_error(Y_test,svr_test_prediction)),

        np.sqrt(mean_squared_error(Y_test,final_test_prediction))

    ],

    "R2":[

        r2_score(Y_test,rf_test_pred),

        r2_score(Y_test,svr_test_prediction),

        r2_score(Y_test,final_test_prediction)

    ]

})

print("\nPerformance Summary")

print(summary)

summary.to_csv(

    "Results/Hybrid_Model_Summary.csv",

    index=False

)

# ============================================================
# Save Final Model Outputs
# ============================================================

joblib.dump(

    final_test_prediction,

    "Models/FinalPrediction.pkl"

)

print("\nFinal Prediction Saved")

print("\n"+"="*70)
print("PART 7 COMPLETED SUCCESSFULLY")
print("="*70)
# ============================================================
# PART 8 : BAYESIAN CONFIDENCE FUSION ENSEMBLE (BCFE)
# ============================================================

import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

print("="*70)
print("PART 8 : Bayesian Confidence Fusion Ensemble")
print("="*70)

# ============================================================
# Calculate Model Errors
# ============================================================

rf_error = mean_absolute_error(
    Y_test,
    rf_test_pred
)

svr_error = mean_absolute_error(
    Y_test,
    svr_test_prediction
)

xgb_error = mean_absolute_error(
    Y_test,
    final_test_prediction
)

print("\nModel Errors")
print("-----------------------------")
print("RF Error      :",round(rf_error,4))
print("SVR Error     :",round(svr_error,4))
print("XGBoost Error :",round(xgb_error,4))

# ============================================================
# Bayesian Confidence
# ============================================================

sigma = 1.0

rf_conf = np.exp(-(rf_error**2)/(2*sigma**2))
svr_conf = np.exp(-(svr_error**2)/(2*sigma**2))
xgb_conf = np.exp(-(xgb_error**2)/(2*sigma**2))

print("\nPosterior Confidence")
print("-----------------------------")
print("RF      :",round(rf_conf,4))
print("SVR     :",round(svr_conf,4))
print("XGBoost :",round(xgb_conf,4))

# ============================================================
# Normalize Confidence
# ============================================================

total = rf_conf + svr_conf + xgb_conf

rf_weight = rf_conf / total
svr_weight = svr_conf / total
xgb_weight = xgb_conf / total

print("\nNormalized Weights")
print("-----------------------------")
print("RF Weight      :",round(rf_weight,4))
print("SVR Weight     :",round(svr_weight,4))
print("XGB Weight     :",round(xgb_weight,4))
print("Weight Sum     :",round(
    rf_weight+svr_weight+xgb_weight,4))

# ============================================================
# Bayesian Fusion
# ============================================================

bcfe_prediction = (

    rf_weight*rf_test_pred +

    svr_weight*svr_test_prediction +

    xgb_weight*final_test_prediction

)

print("\nFusion Completed")

# ============================================================
# Evaluation
# ============================================================

mae = mean_absolute_error(
    Y_test,
    bcfe_prediction
)

rmse = np.sqrt(
    mean_squared_error(
        Y_test,
        bcfe_prediction
    )
)

r2 = r2_score(
    Y_test,
    bcfe_prediction
)

print("\nPerformance")
print("-----------------------------")
print("MAE  :",round(mae,4))
print("RMSE :",round(rmse,4))
print("R2   :",round(r2,4))

# ============================================================
# Improvement
# ============================================================

print("\nImprovement")
print("-----------------------------")

print("Random Forest :",round(rf_error,4))
print("SVR           :",round(svr_error,4))
print("Hybrid        :",round(xgb_error,4))
print("BCFE          :",round(mae,4))

# ============================================================
# Save Weights
# ============================================================

weights = pd.DataFrame({

    "Model":[
        "Random Forest",
        "SVR",
        "XGBoost"
    ],

    "Confidence":[
        rf_conf,
        svr_conf,
        xgb_conf
    ],

    "Weight":[
        rf_weight,
        svr_weight,
        xgb_weight
    ]

})

weights.to_csv(
    "Results/BCFE_Weights.csv",
    index=False
)

print("\nWeights Saved")

# ============================================================
# Save Prediction
# ============================================================

prediction = pd.DataFrame(

    bcfe_prediction,

    columns=Y_test.columns

)

prediction.to_csv(

    "Results/BCFE_Prediction.csv",

    index=False

)

print("Prediction Saved")

# ============================================================
# Save Performance
# ============================================================

performance = pd.DataFrame({

    "Model":[

        "Random Forest",

        "RF + SVR",

        "RF + SVR + XGBoost",

        "BCFE"

    ],

    "MAE":[

        rf_error,

        svr_error,

        xgb_error,

        mae

    ]

})

performance.to_csv(

    "Results/BCFE_Performance.csv",

    index=False

)

print("Performance Saved")

# ============================================================
# Sample Prediction
# ============================================================

comparison = pd.DataFrame({

    "Actual_EV":Y_test.iloc[:,0].values,

    "RF":rf_test_pred[:,0],

    "SVR":svr_test_prediction[:,0],

    "Hybrid":final_test_prediction[:,0],

    "BCFE":bcfe_prediction[:,0]

})

print("\nSample Prediction")
print(comparison.head(15))

# ============================================================
# Save Final Model
# ============================================================

joblib.dump(

    bcfe_prediction,

    "Models/BCFE_Output.pkl"

)

print("\nBCFE Output Saved")

print("\n"+"="*70)
print("PART 8 COMPLETED SUCCESSFULLY")
print("="*70)
# ============================================================
# PART 9 : MULTI-OUTPUT PREDICTION &
#          INTELLIGENT ENERGY MANAGEMENT
# ============================================================

import numpy as np
import pandas as pd
import joblib

print("="*70)
print("PART 9 : Multi-Output Prediction & Energy Management")
print("="*70)

# ============================================================
# Multi Output Prediction
# ============================================================

prediction = pd.DataFrame(

    bcfe_prediction,

    columns=[

        "EV_Demand",
        "Renewable_Generation",
        "Load_Demand",
        "Battery_Energy"

    ]

)

print("\nPrediction Shape :",prediction.shape)

print(prediction.head())

# ============================================================
# Extract Predicted Variables
# ============================================================

EV = prediction["EV_Demand"].values

RE = prediction["Renewable_Generation"].values

LOAD = prediction["Load_Demand"].values

BATTERY = prediction["Battery_Energy"].values

# ============================================================
# Parameters
# ============================================================

BATTERY_CAPACITY = 400.0

SOC = 80.0

SOC_MIN = 20

SOC_MAX = 95

CHARGE_EFF = 0.95

DISCHARGE_EFF = 0.95

# ============================================================
# Storage Lists
# ============================================================

available_energy=[]

total_demand=[]

energy_balance=[]

battery_charge=[]

battery_discharge=[]

battery_soc=[]

renewable_used=[]

grid_support=[]

# ============================================================
# Intelligent Energy Management
# ============================================================

for i in range(len(prediction)):

    renewable = RE[i]

    battery_available = BATTERY[i]

    load = LOAD[i]

    ev = EV[i]

    # -----------------------------
    # Available Energy
    # -----------------------------

    available = renewable + battery_available

    demand = load + ev

    balance = available - demand

    # -----------------------------
    # Surplus Energy
    # -----------------------------

    if balance >= 0:

        charge = min(

            balance,

            BATTERY_CAPACITY*(SOC_MAX-SOC)/100

        )

        discharge = 0

        SOC += (charge/BATTERY_CAPACITY)*100*CHARGE_EFF

        grid = 0

    # -----------------------------
    # Energy Deficit
    # -----------------------------

    else:

        discharge = min(

            abs(balance),

            BATTERY_CAPACITY*(SOC-SOC_MIN)/100

        )

        charge = 0

        SOC -= (discharge/BATTERY_CAPACITY)*100/DISCHARGE_EFF

        grid = max(

            abs(balance)-discharge,

            0

        )

    SOC = np.clip(

        SOC,

        SOC_MIN,

        SOC_MAX

    )

    available_energy.append(available)

    total_demand.append(demand)

    energy_balance.append(balance)

    battery_charge.append(charge)

    battery_discharge.append(discharge)

    battery_soc.append(SOC)

    renewable_used.append(min(renewable,demand))

    grid_support.append(grid)

# ============================================================
# Results DataFrame
# ============================================================

energy_df = pd.DataFrame({

    "EV_Demand":EV,

    "Renewable_Generation":RE,

    "Load_Demand":LOAD,

    "Battery_Energy":BATTERY,

    "Available_Energy":available_energy,

    "Total_Demand":total_demand,

    "Energy_Balance":energy_balance,

    "Battery_Charge":battery_charge,

    "Battery_Discharge":battery_discharge,

    "Battery_SOC":battery_soc,

    "Renewable_Used":renewable_used,

    "Grid_Support":grid_support

})

print("\nEnergy Management Results")

print(energy_df.head())

# ============================================================
# Statistics
# ============================================================

print("\nSummary Statistics")

print("-"*60)

print("Average EV Demand        :",round(np.mean(EV),2))

print("Average Renewable        :",round(np.mean(RE),2))

print("Average Load             :",round(np.mean(LOAD),2))

print("Average SOC              :",round(np.mean(battery_soc),2))

print("Maximum SOC              :",round(np.max(battery_soc),2))

print("Minimum SOC              :",round(np.min(battery_soc),2))

print("Average Charge           :",round(np.mean(battery_charge),2))

print("Average Discharge        :",round(np.mean(battery_discharge),2))

print("Grid Support Required    :",round(np.sum(grid_support),2))

# ============================================================
# Energy Efficiency
# ============================================================

renewable_utilization = (

    np.sum(renewable_used)

    /

    np.sum(RE)

)*100

print()

print("Renewable Utilization :",round(

    renewable_utilization,

    2

),"%")

# ============================================================
# Save Results
# ============================================================

energy_df.to_csv(

    "Results/Energy_Management.csv",

    index=False

)

print("\nEnergy Management Saved")

# ============================================================
# Save SOC
# ============================================================

soc_df = pd.DataFrame({

    "Time":np.arange(len(battery_soc)),

    "SOC":battery_soc

})

soc_df.to_csv(

    "Results/Battery_SOC.csv",

    index=False

)

# ============================================================
# Save Energy Flow
# ============================================================

flow = pd.DataFrame({

    "PV_Wind":RE,

    "Battery":BATTERY,

    "EV":EV,

    "Load":LOAD,

    "Balance":energy_balance

})

flow.to_csv(

    "Results/Energy_Flow.csv",

    index=False

)

# ============================================================
# Save Multi Output Prediction
# ============================================================

prediction.to_csv(

    "Results/Multi_Output_Prediction.csv",

    index=False

)

joblib.dump(

    prediction,

    "Models/MultiOutputPrediction.pkl"

)

print("Prediction Saved")

print("\n"+"="*70)

print("PART 9 COMPLETED SUCCESSFULLY")

print("="*70)
# ============================================================
# PART 10 : SHAP ANALYSIS & PERFORMANCE EVALUATION
# ============================================================

import os
import joblib
import shap
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    explained_variance_score,
    max_error
)

print("="*70)
print("PART 10 : SHAP ANALYSIS & PERFORMANCE EVALUATION")
print("="*70)

os.makedirs("Results",exist_ok=True)
os.makedirs("Graphs",exist_ok=True)

# ============================================================
# Evaluation Function
# ============================================================

def evaluate_model(actual,pred,name):

    mae = mean_absolute_error(actual,pred)

    mse = mean_squared_error(actual,pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(actual,pred)

    evs = explained_variance_score(actual,pred)

    me = max_error(actual,pred)

    mape = np.mean(
        np.abs((actual-pred)/(actual+1e-8))
    )*100

    print("\n"+"-"*60)
    print(name)
    print("-"*60)

    print("MAE                :",round(mae,4))
    print("MSE                :",round(mse,4))
    print("RMSE               :",round(rmse,4))
    print("MAPE               :",round(mape,4))
    print("R2 Score           :",round(r2,4))
    print("Explained Variance :",round(evs,4))
    print("Maximum Error      :",round(me,4))

    return [

        mae,

        mse,

        rmse,

        mape,

        r2,

        evs,

        me

    ]

# ============================================================
# Evaluate Every Model
# ============================================================

rf_metrics = evaluate_model(
    Y_test.values,
    rf_test_pred,
    "Random Forest"
)

svr_metrics = evaluate_model(
    Y_test.values,
    svr_test_prediction,
    "RF + SVR"
)

xgb_metrics = evaluate_model(
    Y_test.values,
    final_test_prediction,
    "RF + SVR + XGBoost"
)

bcfe_metrics = evaluate_model(
    Y_test.values,
    bcfe_prediction,
    "BCFE Final Model"
)

# ============================================================
# Performance Table
# ============================================================

performance = pd.DataFrame({

"Model":[

"Random Forest",

"RF + SVR",

"RF + SVR + XGBoost",

"BCFE"

],

"MAE":[
rf_metrics[0],
svr_metrics[0],
xgb_metrics[0],
bcfe_metrics[0]
],

"MSE":[
rf_metrics[1],
svr_metrics[1],
xgb_metrics[1],
bcfe_metrics[1]
],

"RMSE":[
rf_metrics[2],
svr_metrics[2],
xgb_metrics[2],
bcfe_metrics[2]
],

"MAPE":[
rf_metrics[3],
svr_metrics[3],
xgb_metrics[3],
bcfe_metrics[3]
],

"R2":[
rf_metrics[4],
svr_metrics[4],
xgb_metrics[4],
bcfe_metrics[4]
]

})

print("\nPerformance Summary\n")
print(performance)

performance.to_csv(

"Results/Performance_Summary.csv",

index=False

)

# ============================================================
# SHAP Analysis
# ============================================================

print("\nGenerating SHAP Values...")

rf = rf_model.estimators_[0]

explainer = shap.TreeExplainer(rf)

sample = X_test_selected.iloc[:300]

shap_values = explainer.shap_values(sample)

shap.summary_plot(

    shap_values,

    sample,

    show=False

)

import matplotlib.pyplot as plt

plt.tight_layout()

plt.savefig(

    "Graphs/SHAP_Summary.png",

    dpi=600,

    bbox_inches="tight"

)

plt.close()

# ============================================================
# SHAP Bar Plot
# ============================================================

shap.summary_plot(

    shap_values,

    sample,

    plot_type="bar",

    show=False

)

plt.tight_layout()

plt.savefig(

    "Graphs/SHAP_Bar.png",

    dpi=600,

    bbox_inches="tight"

)

plt.close()

print("SHAP Graphs Saved")

# ============================================================
# Save SHAP Importance
# ============================================================

importance = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({

"Feature":sample.columns,

"Importance":importance

})

importance_df = importance_df.sort_values(

"Importance",

ascending=False

)

importance_df.to_csv(

"Results/SHAP_Feature_Importance.csv",

index=False

)

print("\nTop Features\n")

print(importance_df.head(15))

# ============================================================
# Save Final Prediction
# ============================================================

prediction = pd.DataFrame(

bcfe_prediction,

columns=Y_test.columns

)

prediction.to_csv(

"Results/FinalPrediction.csv",

index=False

)

joblib.dump(

bcfe_prediction,

"Models/BCFE_Final.pkl"

)

print("\nPrediction Saved")

# ============================================================
# Completion
# ============================================================

print("\n"+"="*70)
print("PART 10 COMPLETED SUCCESSFULLY")
print("="*70)