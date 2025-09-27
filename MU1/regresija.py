# -*- coding: utf-8 -*-
"""
Created on Sat Sep 18 17:05:09 2025

@author: duca
"""

import numpy as np
import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn import datasets

#%%ucitavanje podataka

df = pd.read_csv('weatherHistory.csv')
df.head()

#%% upoznavanje sa podacima
print(df.shape)
#%%
print(df['Summary'].unique())
#%%
print(df['Daily Summary'].unique())
#%%
print(df['Wind Bearing (degrees)'].unique())
#%%
print(df.describe())
#%% raazdvajanje podataka

X=df.drop(['Visibility (km)'], axis=1)
y=df['Visibility (km)']
print(X.shape)
print(X.columns)
X.head()

#%% priprema podataka
X = pd.get_dummies(X, columns=['Precip Type'])
X.isna().sum()
X.describe()
X['Pressure (millibars)'] = X['Pressure (millibars)'].replace(0.0, method='ffill')
X.describe()
#%%

print(X.dtypes)

X.drop(['Formatted Date', 'Summary', 'Daily Summary'], axis = 1, inplace = True)

#%%
def get_wind_direction(direction):
  if 45 <= direction < 135:
    return 'N'
  elif 135 <= direction < 225:
    return 'W'
  elif 225 <= direction < 315:
    return 'S'
  else:
    return 'E'

#%%
X['Wind bearing cat'] = X['Wind Bearing (degrees)'].apply(get_wind_direction)
X.head()
#%%
X.drop('Wind Bearing (degrees)', axis=1, inplace=True)
X = pd.get_dummies(X, columns=['Wind bearing cat'], drop_first=True)
X.head()
#%%normalizacija

from sklearn.preprocessing import MinMaxScaler

s = MinMaxScaler()
s.fit(y.array.reshape(-1,1))
y_norm = s.transform(y.array.reshape(-1,1))
y_norm = pd.DataFrame(y_norm)
y_norm.describe()
#%% standardizacija

from sklearn.preprocessing import StandardScaler

s = StandardScaler()
s.fit(y.array.reshape(-1,1))
y_std = s.transform(y.array.reshape(-1,1))
y_std = pd.DataFrame(y_std)
y_std.describe()

#%%

def model_evaluation(y_test, y_predicted, N, d):
    mse = np.mean((y_test-y_predicted)**2)
    # mse = mean_squared_error(y_test,y_predicted)
    mae = np.mean(np.abs(y_test-y_predicted))
    # mae = mean_absolute_error(y_test,y_predicted)
    rmse = np.sqrt(mse)
    r2 = 1-np.sum((y_test-y_predicted)**2)/np.sum((y_test-np.mean(y_test))**2)
    # r2 = r2_score(y_test, y_predicted)
    r2_adj = 1-((1-r2)*(N-1))/(N-d-1)

    # printing values
    print('Mean squared error: ', mse)
    print('Mean absolute error: ', mae)
    print('Root mean squared error: ', rmse)
    print('R2 score: ', r2)
    print('R2 adjusted score: ', r2_adj)

    # Uporedni prikaz nekoliko pravih i predvidjenih vrednosti
    res=pd.concat([pd.DataFrame(y_test.values), pd.DataFrame(y_predicted)], axis=1)
    res.columns = ['y', 'y_pred']
    print(res.head(20))
    return mse,mae,rmse,r2,r2_adj


#%% podela na train i test skupove

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

#%% obuka i evaluacija

from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso
from sklearn.linear_model import Ridge

model = LinearRegression(fit_intercept=True)
model.fit(X_train, y_train)

y_predicted = model.predict(X_test)

model_evaluation(y_test, y_predicted, X_train.shape[0], X_train.shape[1])

plt.figure(figsize=(10,5))
plt.bar(model.feature_names_in_,model.coef_)
plt.xticks(rotation=45, ha="right")
print(f'coef: {model.coef_}')
print(f'intercept: {model.intercept_}')
plt.show()
#%% Lasso
model_lasso = Lasso(alpha=0.01)
model_lasso.fit(X_train, y_train)

y_predicted = model_lasso.predict(X_test)

model_evaluation(y_test, y_predicted, X_train.shape[0], X_train.shape[1])
#%%Ridge

model_ridge = Ridge(alpha=5)
model_ridge.fit(X_train, y_train)

y_predicted = model_ridge.predict(X_test)

model_evaluation(y_test, y_predicted, X_train.shape[0], X_train.shape[1])

#%% Hipoteza drugog stepena

poly = PolynomialFeatures(degree=2, interaction_only=False, include_bias=False)
X_train_h2 = poly.fit_transform(X_train)
X_test_h2 = poly.transform(X_test)

model = Ridge(alpha = 3, fit_intercept=True)
model.fit(X_train_h2, y_train)

y_pred = model.predict(X_test_h2)

model_evaluation(y_test, y_pred, X_train_h2.shape[0], X_train_h2.shape[1])