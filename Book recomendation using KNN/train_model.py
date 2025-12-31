# Book Recommendation System using Nearest Neighbors
# Kaggle Dataset: Book Recommendation Dataset

import pandas as pd 
import numpy as np
from scipy.sparse import csr_matrix  
from sklearn.neighbors import NearestNeighbors

b_path = "C:\\Anuj\\Btech\\Projects\\Book recomendation using KNN\\archive\\Books.csv"
r_path = "C:\\Anuj\\Btech\\Projects\\Book recomendation using KNN\\archive\\Ratings.csv"
u_path = "C:\\Anuj\\Btech\\Projects\\Book recomendation using KNN\\archive\\Users.csv"

books = pd.read_csv(b_path , low_memory = False)
ratings = pd.read_csv(r_path , low_memory = False)
users = pd.read_csv(u_path , low_memory = False)

books = books[['ISBN', 'Book-Title', 'Book-Author']]

df = pd.merge(ratings , users , on = 'User-ID')
df = pd.merge(df , books , on = 'ISBN')
# df.head()

# Filter users with ≥ 200 ratings
user_counts = df['User-ID'].value_counts()
active_users = user_counts[user_counts >= 200].index
df = df[df['User-ID'].isin(active_users)]

# Filter books with ≥ 100 ratings
book_counts = df['ISBN'].value_counts()
popular_books = book_counts[book_counts >= 100].index
df = df[df['ISBN'].isin(popular_books)]

pivot_table = df.pivot_table(index = 'Book-Title' , columns = 'User-ID' , values = 'Book-Rating').fillna(0)

sparse_matrix = csr_matrix(pivot_table)

import os

os.makedirs("data", exist_ok=True)
df.to_csv("data/merged_books.csv", index=False)
pivot_table.to_csv("data/pivot_table.csv")


model = NearestNeighbors(
    metric = 'cosine',
    algorithm = 'brute'
)
model.fit(sparse_matrix)
import joblib
joblib.dump(model , "model.pkl")

# def recommended(book):
#     book_index = pivot_table.index.get_loc(book)
#     distance , indexes = model.kneighbors( sparse_matrix[book_index] , n_neighbors = 6)
#     recommended_books = []
#     for i in range(1 , len(indexes[0])): # 0 because of [[]]
#         book = pivot_table.index[indexes[0][i]]
#         dist = distance[0][i]
#         recommended_books.append([book , dist])
#     return recommended_books


# recommended("The Client")

# Output:
# [['The Pelican Brief', 0.5965700533880955],
#  ['A Time to Kill', 0.7205481022835032],
#  ['The Firm', 0.7218930433114039],
#  ['Along Came a Spider (Alex Cross Novels)', 0.7492905508225585],
#  ['The Chamber', 0.7561079889134746]]