import os
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import load_files
from pyvi import ViTokenizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.pipeline import Pipeline

INPUT = 'E:/Hoc Python/ML/ML-hw/news_vnexpress'
os.makedirs("images", exist_ok=True)
print("Cac nhan va so van ban")
n=0
for label in os.listdir(INPUT):
    print(f'{label}: {len(os.listdir(os.path.join(INPUT,label)))}')
    n+=len(os.listdir(os.path.join(INPUT,label)))
print(f"Tong so van ban {n}")

#load data
data_train = load_files(container_path=INPUT, encoding="utf-8")
print("mapping:")
for i in range(len(data_train.target_names)):
    print(f'{data_train.target_names[i]} - {i}')

# load dữ liệu các stopwords
with open("E:/Hoc Python/ML/ML-hw/vietnamese-stopwords.txt", "r", encoding="utf-8") as f:
    stopwords = f.readlines()
stopwords = [x.strip().replace(" ", "_") for x in stopwords]
# print(f'So luong stopwords:{len(stopwords)}')
# print(stopwords[:10])


# Chuyển hoá dữ liệu text về dạng vector TF
# - loại bỏ từ dừng
# - sinh từ điển
module_count_vector = CountVectorizer(stop_words = stopwords)
model_rf_preprocessed = Pipeline([('vect', module_count_vector),
                                  ('tfidf', TfidfTransformer())])

# Hàm thực hiện chuyển đổi dữ liệu text thành dữ liệu số dạng ma trận
# Input: Dữ liệu 2 chiều dạng numpy.array, mảng nhãn id dạng numpy.array
data_preprocessed = model_rf_preprocessed.fit_transform(data_train.data, data_train.target)

X = data_preprocessed
Y = data_train.target
# print(f'So luong tu trong tu dien:{len(module_count_vector.vocabulary_)}')
# print(f'Kich thuoc du lieu sau khi xu ly: {X.shape}')
# print(f'Kich thuoc nhan tuong ung: {Y.shape}')

print(X[100])
