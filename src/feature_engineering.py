from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd

class BMIInteractionTransformer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
       
        return self

    def transform(self, X):
        
        new_X = X.copy()

        smoker_indicator = (new_X['smoker']=='yes').astype(int)

        new_X['bmi_smoker_interaction']=new_X['bmi'] * smoker_indicator
        
        return new_X