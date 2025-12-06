# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

df= pd.read_csv('ola.csv')

df.head()

df['datetime']= pd.to_datetime(df['datetime'])

df['day']= df['datetime'].dt.day
df['month']= df['datetime'].dt.month
df['year']= df['datetime'].dt.year
df['hour']= df['datetime'].dt.hour
df['weekday']=df['datetime'].dt.weekday
df.drop(columns=['datetime'],axis=1,inplace=True)

df.shape

df.head(10)

df.info()

df.describe()

df.isna().sum()

df[df.duplicated()]


df['weekday']= df['weekday'].apply(lambda x: 0 if x>1 else 1)

df['am']= df.hour.apply(lambda x: 0 if x>11 else 1)

"""# VISUALIZATION

"""

import matplotlib.pyplot as plt
import seaborn as sns

"""# MODEL DEVELOPMENT"""

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

x= df.drop(columns=['count','casual','year'],axis=1)
y= df['count']

scale= StandardScaler()
xs= scale.fit_transform(x)


x

x1,x2,y1,y2= train_test_split(x,y,test_size=0.4,random_state=42,shuffle=True)
xs1= StandardScaler().fit_transform(x1)
xs2= StandardScaler().fit_transform(x2)

from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error

models= {'Random Forest': RandomForestRegressor(n_estimators=200,random_state=42,n_jobs=-1),
         'Gradient Boosting': GradientBoostingRegressor(random_state=42),
         'Ridge': Ridge(alpha=0.01,random_state=42)
         }

for name,model in models.items():
  model.fit(xs1,y1)
  y_pred= model.predict(xs2)
  mse= mean_squared_error(y2,y_pred)
  rmse= np.sqrt(mse)
  mae= mean_absolute_error(y2,y_pred)
  r2= r2_score(y2,y_pred)
  print(f"{name}: RMSE: {rmse:.4f},r2:{r2}")

"""Ridge has the lowest RMSE hence it was chosen and the least highest r2 score"""

from sklearn.model_selection import GridSearchCV
model= Ridge(random_state=42)
param= {'alpha': [0.001,0.01,0.1,1,10,100]}

grid= GridSearchCV(model,param,cv=5,scoring='neg_mean_absolute_error')
grid.fit(xs1,y1)
print(grid.best_params_)
print(grid.best_score_)

model= grid.best_estimator_
model.fit(xs1,y1)
ypred= model.predict(xs2)
mae= mean_absolute_error(y2,ypred)
print(f"MAE: {mae:.4f}, r2:{r2}")

import joblib

joblib.dump(model, 'ola_model.joblib')
joblib.dump(scale, 'ola_scaler.joblib')
joblib.dump(list(x.columns), 'model_features.joblib')