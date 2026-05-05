import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, accuracy_score
from sklearn.neighbors import KNeighborsClassifier


loan_dataset = pd.read_csv('Bank_Personal_Loan_Modelling.csv')
X = loan_dataset.drop(['Personal Loan', 'ID'], axis = 1)
X = (X-X.min())/(X.max() - X.min())

y = loan_dataset['Personal Loan']



X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, 
                                                    random_state = 5)
print("Training data:", X_train.shape, y_train.shape)
print("Test data", X_test.shape, y_test.shape)

n_neighbors = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30]
models = []

for k in n_neighbors:
    knn_classifier = KNeighborsClassifier(n_neighbors=k, p=2, weights='distance')
    knn_classifier.fit(X_train, y_train)
    models.append(knn_classifier)

acc, pre, re = [], [], []
for model in models:
    y_pred = model.predict(X_test)
    acc.append(accuracy_score(y_test, y_pred))
    pre.append(precision_score(y_test, y_pred))
    re.append(recall_score(y_test, y_pred))

fig, axs = plt.subplots(1, 3, figsize = (20,5))
axs[0].plot(n_neighbors, acc, marker = "v")
axs[0].set_xlabel("n")
axs[0].set_ylabel("acc")
axs[0].set_title("Anh huong cua n lang gieng")

axs[1].plot(n_neighbors, pre, marker = "v")
axs[1].set_xlabel("n")
axs[1].set_ylabel("pre")
axs[1].set_title("Anh huong cua n lang gieng")

axs[2].plot(n_neighbors, re, marker = "v")
axs[2].set_xlabel("n")
axs[2].set_ylabel("re")
axs[2].set_title("Anh huong cua n lang gieng")

plt.show()