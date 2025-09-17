# -------------------------------
# Text Preprocessing with NLTK & SpaCy
# Steps: Tokenization, Stemming, Lemmatization, Stopword Removal
# -------------------------------

# Install required libraries if not already installed
# !pip install nltk spacy

import nltk
import spacy
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer, WordNetLemmatizer

# Download required NLTK datasets
nltk.download('punkt')          # Tokenizer
nltk.download('stopwords')      # Stopwords list
nltk.download('wordnet')        # WordNet for Lemmatization
nltk.download('omw-1.4')        # Lemmatization corpus

# Load English model for SpaCy
nlp = spacy.load("en_core_web_sm")

# -------------------------------
# SAMPLE TEXT CORPUS
# -------------------------------
text = """
Artificial Intelligence and Machine Learning are revolutionizing industries. 
They help in automation, decision-making, and improving efficiency. 
However, challenges such as ethics and job replacement also arise.
"""

print("Original Text:\n", text)

# -------------------------------
# 1. TOKENIZATION
# -------------------------------
# Using NLTK
tokens_nltk = word_tokenize(text)
print("\nTokenization (NLTK):")
print(tokens_nltk)

# Using SpaCy
doc = nlp(text)
tokens_spacy = [token.text for token in doc]
print("\nTokenization (SpaCy):")
print(tokens_spacy)

# -------------------------------
# 2. STOP WORD REMOVAL
# -------------------------------
stop_words = set(stopwords.words("english"))
filtered_tokens = [word for word in tokens_nltk if word.lower() not in stop_words and word.isalpha()]
print("\nAfter Stopword Removal:")
print(filtered_tokens)

# -------------------------------
# 3. STEMMING
# -------------------------------
ps = PorterStemmer()
stemmed_tokens = [ps.stem(word) for word in filtered_tokens]
print("\nAfter Stemming (Porter Stemmer):")
print(stemmed_tokens)

# -------------------------------
# 4. LEMMATIZATION
# -------------------------------
lemmatizer = WordNetLemmatizer()
lemmatized_tokens = [lemmatizer.lemmatize(word) for word in filtered_tokens]
print("\nAfter Lemmatization (WordNet Lemmatizer):")
print(lemmatized_tokens)

# Using SpaCy Lemmatizer
lemmatized_spacy = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
print("\nAfter Lemmatization (SpaCy):")
print(lemmatized_spacy)
