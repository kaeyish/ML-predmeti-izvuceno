# -*- coding: utf-8 -*-
"""
Created on Sat Sep 15 18:58:45 2025

@author: duca
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
#%% Ucitavanje skupa podataka

df_train = pd.read_csv("titanic_data.csv")

print(df_train.shape)
print(df_train.info())

#%% Provera nedostajucih
total = df_train.isnull().sum().sort_values(ascending=False)
percent = (df_train.isnull().sum()/len(df_train)).sort_values(ascending=False)
missing_data = pd.concat([total, percent], axis=1, keys=['Total', 'Percent'])
missing_data.head(20)

#%% Handling nedostajucih
df_train.drop(['PassengerId', 'Name', 'Cabin', 'Ticket'], inplace= True, axis = 1)
df_train.loc[df_train['Embarked'].isnull()].index
df_train.drop([61,829], inplace= True, axis = 0)
df_train['Age'] = df_train['Age'].fillna(df_train['Age'].median())

#%% ponovna provera
total = df_train.isnull().sum().sort_values(ascending=False)
percent = (df_train.isnull().sum()/len(df_train)).sort_values(ascending=False)
missing_data = pd.concat([total, percent], axis=1, keys=['Total', 'Percent'])
missing_data.head(20)

#%% Uporedjivanje prezivelih na osnovu cene karte i uzrasta
fare_survived=df_train.loc[df_train['Survived']==1, 'Fare']
fare_died=df_train.loc[df_train['Survived']==0, 'Fare']
plt.hist(fare_survived, bins=np.arange(0,500,20), alpha=0.5, label='survived', density=True)
plt.hist(fare_died, bins=np.arange(0,500,20), alpha=0.5, label='died', density=True)
plt.legend()

age_survived=df_train.loc[df_train['Survived']==1, 'Age']
age_died=df_train.loc[df_train['Survived']==0, 'Age']
sns.histplot(age_survived, bins=np.arange(0,100,2), label='survived')
sns.histplot(age_died, bins=np.arange(0,100,2), label='died')
plt.legend()
plt.show()

#%% Raspodele po razlicitim kombinacijama obelezja

df_train.plot.scatter(x='Age', y='Fare', c="black")

fig = sns.boxplot(x='Pclass', y="Fare", data=df_train)
fig.axis(ymin=0, ymax=600);

#%% Korelacije

numerical_feats = df_train.dtypes[df_train.dtypes == "float64"].index

corr = df_train[numerical_feats].corr()
f = plt.figure(figsize=(12, 9))
sns.heatmap(corr, annot=True)

sns.set()
plt.figure(figsize=(5,5))
sns.pairplot(df_train, height = 2.5)
plt.show();

#%%

pd.crosstab(df_train['Pclass'],df_train['Sex']).style.background_gradient(cmap='summer_r')
pd.crosstab(df_train['Pclass'],df_train['Survived']).style.background_gradient(cmap='summer_r')