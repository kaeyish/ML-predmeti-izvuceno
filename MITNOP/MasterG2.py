# -*- coding: utf-8 -*-
"""
Created on Thu Apr  4 21:06:32 2024

@author: duca



***

Druga grupa isti dataset, isti 1. zad + ispis neke kolone,
2. za sve stanove koji su stariji od 30 godina ispisati
prosečnu cenu za one koje imaju i nemaju lift i zaokružiti na 1 decimalu
3. Ispiši broj stanova u Vršcu koji imaju veći broj soba od
prosečnog broja sobe u novom sadu
4. dodati novu kolonu u dataset koja će za stanove sa manjom kvadraturom od 30
staviti mali, između 30 i 60 srednji, preko 60 veliki,
ispiši broj stanova svake kategorije po lokaciji i prosečan broj soba po kategoriji
5. dva histograma o broju soba u ns i zrenjaninu, podesiti bins title xlabel ylabel
legend alpha..

"""

import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# %% z1

df = pd.read_csv("apartments_pl_2023_08.csv")

df = df.drop(columns = 'id')

print('Tipovi: \n')
print(df.dtypes)

print('\nDa li ima null vrednosti:')
print(pd.isna(df).values.any())
if (pd.isna(df).values.any()):
    df = df.dropna()
    print("Null vrednosti izbacene")
    
print(df['squareMeters'])
# %% Z2

# za sve stanove koji su stariji od 30 godina ispisati
# prosečnu cenu za one koje imaju i nemaju lift i zaokružiti na 1 decimalu

x = df.loc[df['buildYear'] < 1994]
x = x.sort_values('buildYear')

print(x.loc[:,['price', 'hasElevator']].groupby('hasElevator').agg(np.mean).round(1))

# %% Z3

# 3. Ispiši broj stanova u Vršcu koji imaju veći broj soba od
# prosečnog broja sobe u novom sadu

# print(df['city'].unique())


warszawa_mean = df.loc[df['city']=='warszawa', 'rooms'].mean()

print (warszawa_mean)

krakow = df.loc[df['city']=='krakow']

krakow = krakow.loc[krakow['rooms'] > warszawa_mean]

print ('Boj  stanova u krakovu sa vise soba od prosecnog broja soba u varsavi\n',krakow.shape[0])

# %% Z4

# dodati novu kolonu u dataset koja će za stanove sa manjom kvadraturom od 30
# staviti mali, između 30 i 60 srednji, preko 60 veliki,

df['sizeCategory'] = df['squareMeters'].apply(lambda a: 'mali' if a <=30 else 'srednji' if a <= 60 else 'veliki')

print(df)


# %% Z4.1

# ispiši broj stanova svake kategorije po lokaciji i prosečan broj soba po kategoriji

print ('Broj stanova kategorije po lokaciji: \n', df[['sizeCategory', 'city']].groupby('city').agg(np.count_nonzero))

print ('Prosecan broj soba po kategoriji: \n', df[['sizeCategory', 'rooms']].groupby('sizeCategory').agg(np.mean))

# %% Z5

# dva histograma o broju soba u ns i zrenjaninu
# podesiti bins title xlabel ylabel legend alpha..

x_w = df.loc[df['city'] == 'warszawa', 'rooms']

x_k = df.loc[df['city'] == 'krakow', 'rooms']


plt.figure(figsize=(8,6))

plt.xlim(0, 5)

plt.xlabel('broj soba')
plt.ylabel('broj stanova')

plt.legend('Uwu')

plt.title('Broj stanova sa X soba u Varsavi')
plt.hist(x_w, histtype = 'step', alpha = 0.5, color = 'red')
plt.hist(x_k, histtype = 'step', alpha = 0.5)



# %% Z5.1

# peti za dve lokacije scatter plot sa razlicitim bojama i oblicima,
# podesiti title, labele, legendu i limit za x osu

x_w = df.loc[df['city'] == 'krakow', 'rooms']

y_w = np.array(np.random.rand(x_w.shape[0]))

x_k = df.loc[df['city'] == 'krakow', 'rooms']


y_k = np.array(np.random.rand(x_k.shape[0]))


plt.figure(figsize=(8,6))

plt.scatter(x_w, y_w, alpha = 0.5, color = 'pink')

plt.scatter(x_k, y_k, alpha = 0.3, color = 'green')

# %% 
df = df.rename(columns = {'rooms':'numberOfRooms', 'city':'grad'})

print(df['price'].min())

print(df)


