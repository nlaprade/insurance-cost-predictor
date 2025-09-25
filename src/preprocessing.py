
"""
Author: Nicholas Laprade
Date: 2025-09-14
Topic: Insurance Cost Dataset Preprocessing and Data Exploration
Dataset found:
https://www.kaggle.com/datasets/mosapabdelghany/medical-insurance-cost-dataset?select=insurance.csv
"""

import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import tensorflow as tf

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.losses import Huber
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam

from xgboost import XGBRegressor

# Loading data
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
file_path = os.path.join(BASE_DIR, "data", "insurance.csv")
df = pd.read_csv(file_path)

# Simple data exploration
print(df.head())
print(df.info())

# Encoding non-numerical columns
le = LabelEncoder()

df["sex"] = le.fit_transform(df["sex"]) # female = 0, male = 1
df['smoker'] = le.fit_transform(df['smoker']) # no = 0, yes = 1
df['region'] = le.fit_transform(df['region']) # NE = 0, NW = 1, SE = 2, SW = 3

# Heat map
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heapmap of Insurance Data")
plt.show()

smokers = df[df['smoker'] == 1]
non_smokers = df[df['smoker'] == 0]

# Charges vs Age (smoker and non smoker)
plt.figure(figsize=(10,6))
plt.scatter(smokers['age'], smokers['charges'], color='red', label='Smokers', alpha=0.6)
plt.scatter(non_smokers['age'], non_smokers['charges'], color='blue', label='Non-Smokers', alpha=0.6)
plt.title("Charges vs Age: Smokers vs Non Smokers")
plt.xlabel("Age")
plt.ylabel("Charges")
plt.legend()
plt.grid(True)
plt.show()

# Min, max, median variables for smoker and non-smoker
smokers_max = smokers['charges'].max()
smokers_min = smokers['charges'].min()
smokers_median = smokers['charges'].median()
non_smokers_max = non_smokers['charges'].max()
non_smokers_min = non_smokers['charges'].min()
non_smokers_median = non_smokers['charges'].median()

# Formatted summary using above variables
print(f"""
Insurance Charges Summary:
      
Smokers:
    Max Charge:    ${smokers_max:,.2f}
    Min Charge:    ${smokers_min:,.2f}
    Median Charge: ${smokers_median:,.2f}
      
Non-Smokers:
    Max Charge:    ${non_smokers_max:,.2f}
    Min Charge:    ${non_smokers_min:,.2f}
    Median Charge: ${non_smokers_median:,.2f}
      """)

# Dropping columns
"""
Dropping the following columns: sex, children, region
These columns do not provide any strong correlations to the target variable: charges
"""
dropped_columns = ['sex', 'children', 'region']
df.drop(columns=dropped_columns, inplace=True)

print(df[(df['charges'] > 25000) & (df['smoker'] == 0)])
print(df[(df['charges'] > 55000) & (df['smoker'] == 1)])

df['age_bmi'] = df['age'] / (df['bmi'] + 1)
df['age_smoker'] = df['age'] * df['smoker']
df['bmi_smoker'] = df['bmi'] * df['smoker']

# Define thresholds (e.g., 90th percentile within each group)
smoker_threshold = df[df['smoker'] == 1]['charges'].quantile(0.9)
non_smoker_threshold = df[df['smoker'] == 0]['charges'].quantile(0.9)

# Flag outliers
df['outlier'] = ((df['smoker'] == 1) & (df['charges'] > smoker_threshold)) | \
                ((df['smoker'] == 0) & (df['charges'] > non_smoker_threshold))

# Splitting dataset into training, testing, validation sets
X = df.drop(columns='charges')
y = df['charges']

# Choosing a 70/15/15 split (train, test, validation)
# First split: training and temp
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)

# Second split: validation and test
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

y_train_log = np.log1p(y_train)
y_val_log = np.log1p(y_val)
y_test_log = np.log1p(y_test)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(1, activation='linear')
])

optimizer = Adam()

"""
Compiler Decisions:
    Optimizer:
        Adam: adaptive learning/efficiency.
    Loss Function:
        Huber loss: combines mean squared error and mean absolute error due to 
        outliers in data.
    Metrics:
        Mean Absolute Error: measures the average magnitude of errors for
        predictions.
"""

# Huber loss function, set to 1000 for threshold
huber = Huber(delta=1000.0)

model.compile(optimizer=optimizer, loss=huber, metrics=['mae'])

early_stop = EarlyStopping(monitor='val_loss', patience=10, 
                           restore_best_weights=True)

model.fit(X_train_scaled, y_train_log, epochs=100, batch_size=16, validation_data=(X_val_scaled, y_val_log), callbacks=[early_stop], verbose = 1)

y_test_pred_log = model.predict(X_test_scaled)
y_test_pred = np.expm1(y_test_pred_log)

mae = mean_absolute_error(y_test, y_test_pred)

print(f"Test MAE: ${mae:,.2f}")

plt.figure(figsize=(10,6))
plt.scatter(y_test, y_test_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title("Actual vs Predicted Insurance Charges")
plt.grid(True)
plt.show()

r2 = r2_score(y_test, y_test_pred)
print(f"R² Score: {r2:.4f}")

# Create a tidy DataFrame for plotting
plot_df = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_test_pred.flatten(),
    'Smoker': X_test['smoker'].values
})

plt.figure(figsize=(10,6))
sns.scatterplot(data=plot_df, x='Actual', y='Predicted', hue='Smoker', palette={0: 'blue', 1: 'red'}, alpha=0.6)
plt.plot([plot_df['Actual'].min(), plot_df['Actual'].max()],
         [plot_df['Actual'].min(), plot_df['Actual'].max()],
         linestyle='--',
         color='black')
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title("Actual vs Predicted Charges by Smoker Status")
plt.grid(True)
plt.show()

# Instantiate the model
xgb = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# Train on original (non-log) target
xgb.fit(X_train, y_train)

# Predict on test set
y_pred_xgb = xgb.predict(X_test)

# Evaluate performance
xgb_mae = mean_absolute_error(y_test, y_pred_xgb)
xgb_mse = mean_squared_error(y_test, y_pred_xgb)
xgb_r2 = r2_score(y_test, y_pred_xgb)

print(f"XGBoost MAE: ${xgb_mae:,.2f}")
print(f"XGBoost MSE: {xgb_mse:,.2f}")
print(f"XGBoost R² Score: {xgb_r2:.4f}")

"""
Ensemble Stacking:
"""
# Neural net predictions (log-transformed)
y_val_pred_nn_log = model.predict(X_val_scaled)
y_val_pred_nn = np.expm1(y_val_pred_nn_log)

# XGBoost predictions
y_val_pred_xgb = xgb.predict(X_val)

# Combine predictions into new features
stack_X = pd.DataFrame({
    'nn_pred': y_val_pred_nn.flatten(),
    'xgb_pred': y_val_pred_xgb
})

meta_model = LinearRegression()
meta_model.fit(stack_X, y_val)

# Neural net test predictions
y_test_pred_nn_log = model.predict(X_test_scaled)
y_test_pred_nn = np.expm1(y_test_pred_nn_log)

# XGBoost test predictions
y_test_pred_xgb = xgb.predict(X_test)

# Combine into test meta features
stack_X_test = pd.DataFrame({
    'nn_pred': y_test_pred_nn.flatten(),
    'xgb_pred': y_test_pred_xgb
})

# Final stacked prediction
y_test_pred_stack = meta_model.predict(stack_X_test)

# Evaluate
stack_mae = mean_absolute_error(y_test, y_test_pred_stack)
stack_r2 = r2_score(y_test, y_test_pred_stack)

print(f"Stacked MAE: ${stack_mae:,.2f}")
print(f"Stacked R² Score: {stack_r2:.4f}")

# Initialize SHAP for the meta-model
explainer = shap.Explainer(meta_model, stack_X)

# Compute SHAP values
shap_values = explainer(stack_X)

# Summary plot: shows which base model the meta-model relies on more
shap.summary_plot(shap_values, stack_X)

print(meta_model.coef_)
"""
TALK ABOUT THE SPLIT BETWEEN NN AND XGBOOST
"""

shap.initjs()
i = 200

plot = shap.force_plot(
    shap_values[i],
    matplotlib=True
)

base_value = explainer.expected_value
shap_nn = shap_values[i].values[0]
shap_xgb = shap_values[i].values[1]
final_prediction = base_value + shap_nn + shap_xgb

print(f"""
Base Value:        ${base_value:,.2f}
SHAP (nn_pred):    {shap_nn:+,.2f}
SHAP (xgb_pred):   {shap_xgb:+,.2f}
Final Prediction:  ${final_prediction:,.2f}
""")

print("SHAP values:", shap_values[i].values)
print("Raw feature values:", stack_X.iloc[i].values)

# True values
y_true = y_test.values

# Predictions
y_pred_nn = model.predict(X_test).flatten()  # Neural net
y_pred_xgb = xgb.predict(X_test)          # XGBoost

stack_test = pd.DataFrame({
    'nn_pred': y_pred_nn,
    'xgb_pred': y_pred_xgb
})

y_pred_stack = meta_model.predict(stack_test)

import matplotlib.pyplot as plt
import seaborn as sns

# Calibration plot
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_pred_stack, y=y_true)
plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Calibration Plot: Stacked Model")
plt.grid(True)
plt.show()

# Residual plot
residuals = y_true - y_pred_stack
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_pred_stack, y=residuals)
plt.axhline(0, color='r', linestyle='--')
plt.xlabel("Predicted")
plt.ylabel("Residual (Actual - Predicted)")
plt.title("Residual Plot: Stacked Model")
plt.grid(True)
plt.show()

"""
Segmented Modeling:
    Purpose:
        Train specialized models for different cost tiers to improve prediction accuracy,
        especially for high-cost insurance cases where standard models tend to underperform.
"""

# Define segmentation threshold (90th quantile)
segment_threshold = y_train.quantile(0.9)

# Create boolean masks for high-cost and standard samples
high_mask = y_train > segment_threshold
standard_mask = y_train <= segment_threshold

# Segment training data
X_train_high = X_train[high_mask]
y_train_high = y_train[high_mask]

X_train_std = X_train[standard_mask]
y_train_std = y_train[standard_mask]

"""
Segment Specific Model Training:
    Purpose: train seperate models for high-cost and standard-cost segments.
    Both models use identical hyperparameters for consistency.
"""
model_std_segment = XGBRegressor(
    n_estimators=500,
    learning_rate=0.045,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model_std_segment.fit(X_train_std, y_train_std)

model_high_segment = XGBRegressor(
    n_estimators=500,
    learning_rate=0.045,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model_high_segment.fit(X_train_high, y_train_high)

# Routing function to select model based on predicted cost tier
def predict_segmented(X_input):
    base_pred = model_std_segment.predict(X_input)
    threshold = segment_threshold
    final_pred = []

    for i, pred in enumerate(base_pred):
        if pred > threshold:
            corrected = model_high_segment.predict(X_input[i:i+1])[0]
            final_pred.append(corrected)
        else:
            final_pred.append(pred)
    return np.array(final_pred)

# Apply segmented prediction on test set
y_pred_segmented = predict_segmented(X_test)

# Evaluate segmented model performance
segmented_mae = mean_absolute_error(y_test, y_pred_segmented)
segmented_r2 = r2_score(y_test, y_pred_segmented)

print(f"Segmented MAE: ${segmented_mae:,.2f}")
print(f"Segmented R² Score: {segmented_r2:.4f}")

# Calibration plot for segmented model
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_pred_segmented, y=y_test)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Calibration Plot: Segmented Model (90th Percentile)")
plt.grid(True)
plt.show()

# Residual plot for segmented model
residuals_segmented = y_test - y_pred_segmented
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_pred_segmented, y=residuals_segmented)
plt.axhline(0, color='r', linestyle='--')
plt.xlabel("Predicted")
plt.ylabel("Residual (Actual - Predicted)")
plt.title("Residual Plot: Segmented Model (90th Percentile)")
plt.grid(True)
plt.show()

"""
Combining the Stacked Model and Segmented Model
"""
# Base predictions
nn_pred_log = model.predict(X_test_scaled).flatten()
nn_pred = np.expm1(nn_pred_log)
xgb_pred = xgb.predict(X_test)

# Stack prediction
stack_input = pd.DataFrame({
    'nn_pred': nn_pred,
    'xgb_pred': xgb_pred
})
stack_pred = meta_model.predict(stack_input)

"""
For each prediction from the stacked model:
    If the predicted value exceeds the segementation threshold, switch to high-cost segment model.
    Otherwise use the standard-cost segment model.
"""
corrected_pred = []
for i, pred in enumerate(stack_pred):
    if pred > segment_threshold:
        corrected = model_high_segment.predict(X_test[i:i+1])[0]
    else:
        corrected = model_std_segment.predict(X_test[i:i+1])[0]
    corrected_pred.append(corrected)

# Predictions converted to NumPy array for evaluations
final_predictions = np.array(corrected_pred)

# Evaluation
final_mae = mean_absolute_error(y_test, final_predictions)
final_r2 = r2_score(y_test, final_predictions)

print(f"Unified MAE: ${final_mae:,.2f}")
print(f"Unified R² Score: {final_r2:.4f}")

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
folder_path = os.path.join(project_root, 'models')
os.makedirs(folder_path, exist_ok=True)

file_path = os.path.join(folder_path, "unified_predictor.pkl")
with open(file_path, "wb") as f:
    pickle.dump({
        'model': model,
        'xgb': xgb,
        'meta_model': meta_model,
        'model_std_segment': model_std_segment,
        'model_high_segment': model_high_segment,
        'segment_threshold': segment_threshold
    }, f)