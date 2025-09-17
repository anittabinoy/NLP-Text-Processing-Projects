# --------------------------------------------------------
# Named Entity Recognition (NER) with spaCy
# Task: Extract persons and their associated organizations
# --------------------------------------------------------

# Install spaCy if not already installed:
# !pip install spacy pandas

import spacy
import pandas as pd

# Load pre-trained spaCy English NER model
nlp = spacy.load("en_core_web_sm")

# -------------------------------
# Sample Dataset (Unstructured Text)
# -------------------------------
corpus = [
    "Google hired Sundar Pichai as CEO in 2015.",
    "Elon Musk is the founder of SpaceX and CEO of Tesla.",
    "Satya Nadella leads Microsoft as the CEO.",
    "Albert Einstein worked at Princeton University.",
    "Mark Zuckerberg created Facebook while at Harvard University."
]

print("Original Text Corpus:")
for i, doc in enumerate(corpus, 1):
    print(f"{i}. {doc}")

# -------------------------------
# a) Named Entity Recognition
# -------------------------------
entities = []

for text in corpus:
    doc = nlp(text)
    for ent in doc.ents:
        entities.append([ent.text, ent.label_, text])

# Convert results to DataFrame
df_entities = pd.DataFrame(entities, columns=["Entity", "Label", "Sentence"])

print("\nExtracted Named Entities:")
print(df_entities)

# -------------------------------
# b) Extract Structured Information (Persons + Orgs)
# -------------------------------
structured_info = []

for text in corpus:
    doc = nlp(text)
    persons = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
    orgs = [ent.text for ent in doc.ents if ent.label_ == "ORG"]

    # Pair persons with orgs if both exist in the same sentence
    for person in persons:
        for org in orgs:
            structured_info.append([person, org])

df_structured = pd.DataFrame(structured_info, columns=["Person", "Organization"])

print("\nStructured Information (Persons and Organizations):")
print(df_structured)

# Save outputs to CSV (optional for GitHub documentation)
df_entities.to_csv("ner_entities.csv", index=False)
df_structured.to_csv("ner_person_org.csv", index=False)

print("\nResults saved as ner_entities.csv and ner_person_org.csv")
