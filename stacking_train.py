
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import StackingRegressor, RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

# =====================
# Load dataset
# =====================
df = pd.read_csv("insurance.csv")

print(df)


# Target and features
X = df.drop(columns=['charges'])
y = df['charges']

# =====================
# Column split
# =====================
num_features = ['age', 'bmi', 'children']
bin_cat_features = ['sex', 'smoker']
nom_cat_features = ['region']

# =====================
# Preprocessing
# =====================
# Numerical transformer
num_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

bin_transformer = Pipeline(steps=[
    ('encoder', OrdinalEncoder(categories=[['female','male'], ['no','yes']]))
])


nom_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Combine all preprocessors
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, num_features),
        ('bin', bin_transformer, bin_cat_features),
        ('nom',nom_transformer,nom_cat_features)

    ]
)

# Train_test_split
X_train,X_test, y_train, y_test = train_test_split(X,y, test_size = 0.2 , random_state=42)
# Models
dt = DecisionTreeRegressor( random_state=42)
rf = RandomForestRegressor(n_estimators=100, random_state=42)
gbr = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42 )
etc = ExtraTreesRegressor(n_estimators=100, criterion='squared_error',random_state=42)
abr = AdaBoostRegressor(n_estimators=50,random_state=42)


# =====================
# Stacking Model
# =====================
stacking_reg = StackingRegressor(
    estimators=[
        ('dt', dt),
        ('rf', rf),
        ('gbc', gbr),
        ('etc', etc),
        ('abr', abr)
    ],
    final_estimator= Ridge() #the meta learner,
)

# =====================
# Full Pipeline
# =====================
base_learners = [
    ('rf', RandomForestRegressor(random_state=42)),
    ('gb', GradientBoostingRegressor(random_state=42)),
]

stack_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', StackingRegressor(
        estimators=base_learners,
        final_estimator=Ridge(),
        cv=5
    ))
])

stack_param_grid = {
    'model__final_estimator__alpha': [0.1, 1.0, 10.0],   
    'model__cv': [3, 5, 10],                             
    'model__passthrough': [True, False]                  
}

stack_grid = GridSearchCV(
    stack_pipeline,
    param_grid=stack_param_grid,
    cv=5,
    scoring='neg_root_mean_squared_error',
    n_jobs=-1
)
stack_grid.fit(X_train, y_train)


# =====================
# Evaluation
# =====================
# Stacking model performance evaluation
stacking_model = stack_grid.best_estimator_
stacking_y_pred = stacking_model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, stacking_y_pred))
r2 = r2_score(y_test, stacking_y_pred)

print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

# =====================
# Save model (IMPORTANT)
# =====================

with open("stacking_model.pkl", "wb") as file:
    pickle.dump(stacking_model, file)

print("✅ Stacking Regressor model pipeline saved as stacking_model.pkl")