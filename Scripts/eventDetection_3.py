# This content is included in def eventExtraction_spacy2(text): function
import spacy
import nltk
from nltk import tokenize
from nltk.corpus import wordnet as wn
from nltk.tokenize import word_tokenize
from nltk import pos_tag
# nltk.download('punkt')
# nltk.download('averaged_perceptron_tagger')
# nltk.download('wordnet')

# Load SpaCy model
nlp = spacy.load("en_core_web_sm")

# Sample text
text = """
On March 15, 2023, a major earthquake struck the city of Los Angeles, causing widespread damage and panic among residents. The earthquake, which measured 7.8 on the Richter scale, occurred at 3:15 PM local time and lasted for approximately 45 seconds. Following the quake, emergency services were quickly deployed to assess the damage and assist those in need. Several buildings in downtown Los Angeles collapsed, including the historic Wilshire Grand Center, trapping hundreds of people under the rubble. Rescue teams worked throughout the night to reach survivors, and by the morning of March 16, over 200 people had been rescued.
In the wake of the disaster, the Governor of California, Gavin Newsom, declared a state of emergency, and the National Guard was called in to assist with rescue operations. Hospitals in the area were overwhelmed with the injured, and temporary shelters were set up to accommodate those who had lost their homes.
As aftershocks continued to shake the region, authorities warned residents to stay away from damaged structures and to prepare for possible evacuations. Meanwhile, engineers began assessing the safety of bridges, roads, and other critical infrastructure.
By March 18, the situation had stabilized, and recovery efforts were well underway. Donations poured in from across the country to support the relief efforts, and the federal government pledged additional funding to help rebuild the affected areas.
"""

#text1 = "He kicked the bucket yesterday after a long illness. The company's growth is a result of well-planned strategies."


# 1.Tokenization: Splitting text into sentences and words
sentences = tokenize.sent_tokenize(text)
for sentence in sentences:
    print(f"Sentence: {sentence}")
    words = tokenize.word_tokenize(sentence)
    print(f"Words: {words}")

# Process the text with SpaCy NLP pipeline
doc = nlp(text)

# 2.POS tagging: Assigning parts of speech to each token
for token in doc:
    print(f"Token: {token.text}, POS: {token.pos_}")

# 3.Multiword Expressions (MWEs) Tagging using WordNet
# def is_multiword(token):
#     return len(wn.synsets(token.text)) > 1

# for token in doc:
#     if is_multiword(token):
#         print(f"Multiword Expression Detected: {token.text}")

# 4. Word Sense Disambiguation 

# 5. Named Entity Recognition (NER) and Disambiguation
for ent in doc.ents:
    print(f"Entity: {ent.text}, Type: {ent.label_}")
    # Named Entity Disambiguation (NED) using a knowledge base (e.g., DBpedia) would be custom

# Opinion Mining (Basic sentiment analysis with SpaCy)
for sentence in doc.sents:
    sentiment = sentence.sentiment
    print(f"Sentence: {sentence.text}, Sentiment: {sentiment}")

# Syntactic Parsing
for token in doc:
    print(f"Token: {token.text}, Dependency: {token.dep_}, Head: {token.head.text}")

# Semantic Role Labeling (SRL)
# Note: SRL typically requires a dedicated model or library such as AllenNLP or SRL-specific tools.
# SpaCy does not natively support SRL, so this would require additional work.

# Temporal Expression Recognition
for ent in doc.ents:
    if ent.label_ == "DATE" or ent.label_ == "TIME":
        print(f"Temporal Expression: {ent.text}")

# Event and Entity Coreference Resolution (SpaCy has basic support for coreference)
# For more advanced, consider using neuralcoref or AllenNLP's coreference model.
# This part requires integration with advanced models.

# Factuality Detection (Custom or advanced techniques required)
# SpaCy does not directly support factuality detection; requires further implementation

# Example function to organize events on a timeline
def organize_on_timeline(doc):
    events = []
    for ent in doc.ents:
        if ent.label_ == "DATE" or ent.label_ == "TIME":
            events.append((ent.text, ent.start_char, ent.end_char))
    return sorted(events, key=lambda x: x[1])

timeline = organize_on_timeline(doc)
print("Timeline of events:", timeline)

# Note: Causal relation detection would require additional custom implementation or models
