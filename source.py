import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


df = pd.read_csv("IMDb_All_Genres_etf.csv")

print("Dataset Loaded Successfully")
print(df.head())


# =================s========================
# STEP 3: Select Required Columns
# =========================================

df = df[['Movie_Title', 'main_genre', 'side_genre', 'Director', 'Actors']]

# Handle missing values
df.fillna('', inplace=True)

print("\nSelected Columns:")
print(df.head())


# =========================================
# STEP 4: Create NLP Content Column
# =========================================

df['content'] = (
    df['main_genre'] + ' ' +
    df['side_genre'] + ' ' +
    df['Director'] + ' ' +
    df['Actors']
)
print("\nContent Column Created")
print(df[['Movie_Title', 'content']].head())


# =========================================
# STEP 5: TF-IDF Vectorization
# =========================================

tfidf = TfidfVectorizer(stop_words='english')

tfidf_matrix = tfidf.fit_transform(df['content'])

print("\nTF-IDF Matrix Shape:", tfidf_matrix.shape)


# =========================================
# STEP 6: Recommendation Function (Keyword-Based)
# =========================================

def recommend_movies(keyword, top_n=10):
    """
    Recommends movies based on a keyword or genre.
    """
    keyword = keyword.lower()

    # Convert keyword into TF-IDF vector
    keyword_vector = tfidf.transform([keyword])

    # Calculate cosine similarity
    similarity_scores = cosine_similarity(keyword_vector, tfidf_matrix)

    # Enumerate and sort scores
    scores = list(enumerate(similarity_scores[0]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    # Get top N movie titles
    recommendations = []
    for i in scores[:top_n]:
        recommendations.append(df.iloc[i[0]]['Movie_Title'])

    return recommendations


# =========================================
# STEP 7: Test the Recommendation System
# =========================================

print("\nRecommendations for keyword: 'horror'")
print(recommend_movies("horror"))

print("\nRecommendations for keyword: 'love'")
print(recommend_movies("love"))

print("\nRecommendations for keyword: 'action'")
print(recommend_movies("action"))





# =========================================
# MOVIE‑BASED RECOMMENDATION FUNCTION
# =========================================

def recommend_by_movie(movie_name, top_n=10):

    movie_name_lower = movie_name.lower()

    if movie_name_lower not in df['Movie_Title'].str.lower().values:
        return ["Movie not found in dataset"]

    movie_index = df[df['Movie_Title'].str.lower() == movie_name_lower].index[0]

    similarity_scores = cosine_similarity(
        tfidf_matrix[movie_index], tfidf_matrix
    ).flatten()

    scores = list(enumerate(similarity_scores))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    recommendations = []
    for i in scores[1:top_n+1]:  # skip itself
        recommendations.append(df.iloc[i[0]]['Movie_Title'])

    return recommendations

# =========================================
# TESTING
# =========================================

print(recommend_by_movie("Inception"))
print(recommend_by_movie("Titanic"))


















