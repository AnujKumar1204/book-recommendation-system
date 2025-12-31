import streamlit as st
import pandas as pd
import joblib
from scipy.sparse import csr_matrix  


model = joblib.load("model.pkl")

pivot_table = pd.read_csv(
    r"C:\Anuj\Btech\Projects\Book recomendation using KNN\data\pivot_table.csv",
    index_col=0
)

sparse_matrix = csr_matrix(pivot_table)


st.set_page_config(page_title="Book Recommender", layout="centered")

st.title("📚 Book Recommendation System")
st.write("Recommend similar books using KNN")

book_name = st.selectbox(
    "Select a Book",
    pivot_table.index
)


def recommend(book_name):
    book_index = pivot_table.index.get_loc(book_name)

    distances, indices = model.kneighbors(
        sparse_matrix[book_index],
        n_neighbors=6
    )

    rec_books = []
    for i in range(1, len(indices[0])):
        rec_books.append(pivot_table.index[indices[0][i]])

    return rec_books

if st.button("Get Recommendations"):
    recommendations = recommend(book_name)

    st.subheader("📖 Recommended Books")
    for book in recommendations:
        st.write("👉", book)
