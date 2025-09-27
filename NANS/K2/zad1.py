import matplotlib
import matplotlib.pyplot as plt
import seaborn as sb
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from utils import is_data_stationary

import warnings
warnings.filterwarnings("ignore")

matplotlib.rcParams['figure.figsize'] = (8, 4)
sb.set(font_scale=1.)

df = pd.read_csv('priprema\\12. Priprema za kolokvijum 2\\12. Priprema za kolokvijum 2\data\lowcost-airline-passengers.csv')
df['Month'] = pd.to_datetime(df['Month'])
df = df.set_index('Month')

df = df.sort_index()

#  deal na  #

skup = df[df.isna().values]
idx  = skup.index[0]

train = df.loc[:idx].iloc[:-1]

train['Pass log'] = np.log10(train['Passengers'])
train['stat'] = train['Pass log'].diff()

is_stat, p_val = is_data_stationary(train['stat'].dropna())
if is_stat:
    print ('Stacionarna')

# plot_pacf(train['stat'].dropna(), lags=15, method='ols')
# plt.show()


p, d, q = 11, 1, 0
ar_model = ARIMA(train['Pass log'], order=(p,d,q)).fit()
nan_pred = ar_model.predict(start = skup.index[0], end = skup.index[-1])
nan_pred = np.power(10, nan_pred)

df['Passengers'].loc[skup.index] = nan_pred



#  train  #

idx = int(len(df['Passengers']) * 0.8)
train = df[:idx].copy()
test = df[idx:].copy()


train['Pass log'] = np.log10(train['Passengers'])
train['stat'] = train['Pass log'].diff().diff()

is_stat, p_val = is_data_stationary(train['stat'].dropna())
if is_stat:
    print ('Stacionarna')

# plot_pacf(train['stat'].dropna(), lags=12, method='ols')
# plt.show()

# plot_acf(train['stat'].dropna(), lags=12)
# plt.show()

p, d, q = 11, 2, 1
arima_model = ARIMA(train['Pass log'], order=(p,d,q)).fit()
y_pred = ar_model.predict(start = test.index[0], end = test.index[-1])
y_pred = np.power(10, nan_pred)


actual = test['Passengers']

mse = mean_squared_error(actual, y_pred)
print(mse)

plt.plot(train, c='b')
plt.plot(test, c='mediumblue')
plt.plot(y_pred, c='orange')
plt.show()




