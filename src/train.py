from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error,root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from joblib import dump
import pandas as pd


dataset = pd.read_csv('Insurance Prediction\data\insurance.csv')

# print(dataset.head())
X = dataset.drop(columns=['charges'])
y = dataset['charges']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

categorical_features = list(X.columns[X.dtypes == 'object'])
numeric_features = list(X.columns[X.dtypes != 'object'])

preprocessor = ColumnTransformer(
    transformers= [
        ('categorical',OneHotEncoder(handle_unknown='ignore'),categorical_features)
        ],
    remainder='passthrough'
)

pipe = Pipeline(
    [
  
    ('preprocessor',preprocessor),
    ('model',LinearRegression())]
)

pipe.fit(X_train,y_train)
y_predict = pipe.predict(X_test)

dump(pipe,'Insurance Prediction/models/insurance_pipeline.pkl')

print('Successfully Saved...')