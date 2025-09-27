import pandas as pd
import matplotlib.pyplot as plt
from utils import *
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

matplotlib.rcParams['figure.figsize'] = (8, 4)
sb.set(font_scale=1.)

df = pd.read_csv('priprema\\12. Priprema za kolokvijum 2 - resenje\\12. Priprema za kolokvijum 2 - resenje\\data\\responses.csv')

df = df.iloc[:,:31]
df =df.dropna()

x = df.drop(columns=['Movies'])
y = df['Movies']

x_train, x_test, y_train, y_test = train_test_split(x,y, train_size=80, random_state=42)

sc = StandardScaler()

x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

# # # ako imamo kategoricke podatke, map(...) ili get_dummies(df, columns='K', drop_first = true).astype(int)

pca_model = PCA(n_components=6, random_state=42)    # K isprobavamo napamet, ubadamo
principal_components = pca_model.fit_transform(x_train)
print (f'varijansa je {sum(pca_model.explained_variance_ratio_)*100:.1f} %')

model = get_fitted_model(principal_components, y_train)

test_p_c = pca_model.transform(x_test)
rsq = get_rsquared_adj(model, test_p_c, y_test)
print (rsq)

print(model.summary())

plot_pc_loading(pca_model,4,x.columns)
plot_pc_loading(pca_model,2,x.columns)
plt.show()
