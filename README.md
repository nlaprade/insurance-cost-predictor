
# Insurance Cost Prediction with Segmented and Stacked Modeling

This project builds a robust machine learning pipeline to predict individual medical instance charges using health-related and behavioural data. After initial exploration, demographic features with low correlation to target variable are removed to focus the model on high-impact predictors.


## Dataset Description

#### The dataset contains `1,300+` records with the follwoing features:

| Column    | Description     |
| :-------- | :-------        |
| `age`      | `Age of the individual` |
| `sex`     | `Gender` |
| `bmi`     | `Body Mass Index` |
| `children`  | `Number of dependents` |
| `smoker`    |` Smoking Status` |
| `region`    | `Residential region` |
| `charges`   | `Annual medical insurance cost (Target Variable)` |

## Modeling Stategy

### 1. Preprocessing
- Label encoding for categorical variables (`sex, smoker, region`)
- Feature engineering: `age_bmi, age_smoker, bmi_smoker`
- Outlier flagging using `90th` percentile thresholds for smokers and non-smokers

### 2. Neural Networks
- Input: `Scaled features`
- Target: `Log-transformed insurance charges`
- Loss: `Huber (robust to outliers)`
- Optimizer: `Adam`
- Early stopping on validation Loss

### 3. XGBoost
- Trained on original (non-log) Target
- Tuned with 500 estimators, depth 4, and subsampling

### 4. Stacked Ensemble
- Combines predictions from neural network and XGBoost network
- Meta-model: `Linear regression trained on validation predictions`

### 5. Segmented Modeling
- Splits training data at the `90th` percentile of cost
- Trains two separate XGBoost models: `standard-cost cases, high-cost cases`
- Final predictions are routed through the appropriate model based on stacked output


## API Reference

#### Evaluation Metrics

| Model | MAE ($)     | R2 Score               |
| :-------- | :------- | :------------------------- |
| `Neural Network` | `1,432.60` | `0.9597` |
| `XGBoost` | `1,207.08` | `0.9659` |
| `Stacked Ensemble` | `1,177.04` | `0.9721` |
| `Segmented Model` | `1,734.23` | `0.9092` |
| `Unified Final Model` | `1,188.96` | `0.9636` |


## Visualizations
- Correlation heatmap
- Charges vs Age (`smoker vs non-smoker`)
- Calibration plots for stacked and segmented models
- Residual plots to assess prediction error
- SHAP summary and force plots for model interpretability
## How to Run

#### Clone the repo
git clone https://github.com/nlaprade/insurance-cost-prediction.git \
cd insurance-cost-prediction

#### Install dependencies
pip install -r requirements.txt

#### Run the modeling pipeline 
Open and execute the script located at: \
src/insurance_modeling.py
## Model Interpretability
SHAP is used to explain the contribution of each base model (`Neural Netowrk and XGBoost Network`) to the final stacked prediction. This helps visualize how predictions are formed and which model dominates in different cost tiers (`standard-cost and high-cost`).
## Future Improvements
- Model deployment via Flask/FastAPI
- Integration with real-time instuacen quoting systems (`Need datasets`)
- UI dashboard for intractive predictions
## Authors and Reference

- Nicholas Laprade [@nlaprade](https://www.github.com/nlaprade)
- LinkedIn [Profile](https://www.linkedin.com/in/nicholas-laprade/)
- [Medical Insurance Cost Dataset](https://www.kaggle.com/datasets/mosapabdelghany/medical-insurance-cost-dataset/data)
- [SHAP Documentation](https://shap.readthedocs.io/en/latest/)
- [XGBoost Documentation]((https://shap.readthedocs.io/en/latest/))
- [Keras Huber Loss](https://www.tensorflow.org/api_docs/python/tf/keras/losses/Huber)

