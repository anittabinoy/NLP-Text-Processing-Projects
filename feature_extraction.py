# ----------------------------------------
# Feature Extraction: BoW and TF-IDF
# Libraries: NLTK, Scikit-learn
# ----------------------------------------

# Install required libraries if not already installed:
# !pip install nltk scikit-learn

import nltk
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Sample Dataset (You can replace this with tweets, movie reviews, etc.)
corpus = [
    "The movie was fantastic! I really loved it.",
    "The film was terrible and a complete waste of time.",
    "I enjoyed the movie, it was very entertaining.",
    "What a boring movie. I would not recommend it.",
    "The movie had great acting but the story was dull."
]

print("Original Dataset (Corpus):")
for i, doc in enumerate(corpus, 1):
    print(f"{i}. {doc}")

# ----------------------------------------
# 1. Bag-of-Words (BoW)
# ----------------------------------------
print("\n--- Bag-of-Words Representation ---")

# Convert text to BoW
vectorizer_bow = CountVectorizer(stop_words='english')  # remove stopwords
X_bow = vectorizer_bow.fit_transform(corpus)

# Get feature names
bow_features = vectorizer_bow.get_feature_names_out()

# Convert to array
bow_array = X_bow.toarray()

print("Vocabulary (Features):")
print(bow_features)

print("\nBoW Matrix:")
print(bow_array)

# ----------------------------------------
# 2. TF-IDF Representation
# ----------------------------------------
print("\n--- TF-IDF Representation ---")

vectorizer_tfidf = TfidfVectorizer(stop_words='english')
X_tfidf = vectorizer_tfidf.fit_transform(corpus)

tfidf_features = vectorizer_tfidf.get_feature_names_out()
tfidf_array = X_tfidf.toarray()

print("Vocabulary (Features):")
print(tfidf_features)

print("\nTF-IDF Matrix:")
print(tfidf_array)


