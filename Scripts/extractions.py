import spacy
from gensim.models import KeyedVectors
from transformers import pipeline,BertForTokenClassification,BertTokenizer
from preProcessText import preprocess_text_word2vec 
import torch
#from allennlp.predictors.predictor import Predictor
#import allennlp_models.coref
from allennlp.predictors.predictor import Predictor
from allennlp.models.archival import load_archive

# Import the allennlp_models package to include all models
import allennlp_models.coref

# Load the coreference resolution model
archive = load_archive("https://storage.googleapis.com/allennlp-public-models/coref-spanbert-large-2021.03.10.tar.gz")
predictor = Predictor.from_archive(archive)

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Load pre-trained Word2Vec model
model_path = 'C:\\Users\\laksh\\gensim-data\\word2vec-google-news-300\\GoogleNews-vectors-negative300.bin'
model = KeyedVectors.load_word2vec_format(model_path, binary=True, limit=1000000)

# Load AllenNLP coreference resolution model
#predictor = Predictor.from_path("https://storage.googleapis.com/allennlp-public-models/coref-spanbert-large-2020.02.27.tar.gz")

# Function to extract entities and relationships from text
def extract_entities_and_relationships(processed_sentences, window_size=5):
    entities = set()
    relationships = []

    for sentence in processed_sentences:
        for i in range(len(sentence)):
            entity = sentence[i]
            entities.add(entity)
            for j in range(i+1, min(i+window_size, len(sentence))):
                relationship = (entity, sentence[j])
                relationships.append(relationship)
    
    return list(entities), relationships

def extract_entities_and_relationships_enhanced(text):
    doc = nlp(text)
    entities = set()
    relationships = []

    # Extract entities using NER
    for ent in doc.ents:
        entities.add(ent.text)

    # Extract relationships using enhanced dependency parsing
    for sent in doc.sents:
        for token in sent:
            if token.dep_ in ["nsubj", "nsubjpass"]:
                subject = token.text
                for child in token.children:
                    if child.dep_ == "aux" and child.pos_ == "VERB":
                        verb = child.text
                        for obj in sent:
                            if obj.dep_ in ["dobj", "pobj"] and obj.head.text == verb:
                                obj_text = obj.text
                                relationships.append((subject, verb, obj_text))
    
    return list(entities), relationships


# This function is used to convert the result of the BERT model to triples
def convert_to_triples(named_entities):
    triples = []
    for entity, entity_type in named_entities:
        if entity_type == "I-PER":  # Example: Person
            triples.append((entity, "is_a", "Person"))
        elif entity_type == "I-LOC":  # Example: Location
            triples.append((entity, "is_a", "Location"))
        elif entity_type == "I-ORG":  # Example: Organization
            triples.append(( entity, "is_a", "Organization"))
        # Add more conditions as needed for other entity types
        
        # You can also include additional properties or relationships based on the context
        # For example, if you have specific relations like "born_in", "works_for", etc.
        # You can add corresponding triples
        
        # Example:
        # if entity_type == "PER" and "born_in" in text:
        #     triples.append(("Person:" + entity, "born_in", location_entity))
    return triples

# Function to split text into sentences
def split_into_sentences(text):
    doc = nlp(text)
    return [sent.text for sent in doc.sents]

# Function to remove duplicate NERs in BERT result
def remove_duplicates(entities):
    unique_entities = []
    seen = set()

    for entity, entity_type in entities:
        if (entity, entity_type) not in seen:
            unique_entities.append((entity, entity_type))
            seen.add((entity, entity_type))
    
    return unique_entities

#Function to capture the semantic relationships in the raw text using word2vec model
def capture_semantic_relationships_text(text):
    # Preprocess the text
    preprocessed_text = preprocess_text_word2vec(text)

    threshold=0.5
    # Capture semantic relationships
    semantic_relationships = []

    for i in range(len(preprocessed_text) - 1):
        word1 = preprocessed_text[i]
        word2 = preprocessed_text[i + 1]
        
        if word1 in model.key_to_index and word2 in model.key_to_index:
            similarity = model.similarity(word1, word2)
            if similarity > threshold:  # Consider only relationships above a certain similarity threshold
                semantic_relationships.append((word1, word2, similarity))

    return semantic_relationships

def informationExtraction(text):
    doc = nlp(text)

    #sentence level information extraction
    for sent in doc.sents:
        triples = extract_triples_final(sent.text) # final one
        event_trig_args = extract_event_triggers_and_arguments(text)# final one
        event_entities = event_extraction_with_entities(text)# final one
        events = eventExtraction_spacy1(sent.text) # final one

        events1 =eventExtraction_spacy2(sent.text) #non?
        subjects_objects_predicates, named_entities=eventExtraction_spacy3(sent.text) 
        Ent, rel = extract_entities_and_relationships(sent.text, window_size=5)
        Entities, relations = extract_entities_and_relationships_enhanced(sent.text)
        Semantic_rel = capture_semantic_relationships_text(sent.text)

def tripleGenSentences(text):
    doc = nlp(text)
    allTriples = []
    for sent in doc.sents:
        event_trig_args = extract_event_triggers_and_arguments(sent.text)# final one
        event_entities = event_extraction_with_entities(sent.text)# final one
        triples = extract_triples_final(sent.text)

def extract_event_details(text, events):
    subjects_objects_predicates, named_entities = eventExtraction_spacy3(text)
    
    event_details = {}
    for event in events:
        # For each event, identify associated subjects, objects, predicates, and named entities
        event_details[event] = {
            "subjects": [],
            "objects": [],
            "predicates": [],
            "named_entities": [ent for ent in named_entities if ent[0] in text]
        }
        
        for subjects, objects, predicates in subjects_objects_predicates:
            if any(subject in text for subject in subjects):
                event_details[event]["subjects"].extend(subjects)
            if any(obj in text for obj in objects):
                event_details[event]["objects"].extend(objects)
            if any(pred in text for pred in predicates):
                event_details[event]["predicates"].extend(predicates)
    
    return event_details

def extract_triples_final(text):
    doc = nlp(text)
    triples = []

    # Create a dictionary to map tokens to named entities
    named_entities = {ent.root: ent.text for ent in doc.ents}

    # Helper function to aggregate multi-word entities or fallback to token subtree
    def get_entity_span(token):
        if token in named_entities:
            return named_entities[token]
        return " ".join([t.text for t in token.subtree]).strip()

    for sent in doc.sents:
        subject = None
        current_verb = None
        objects = []
        prep_objects = []  # Track prepositional objects separately
        relative_clause_subject = None  # Initialize the variable
        role = None  # Initialize the variable

        for token in sent:
            # Identify the subject
            if token.dep_ in ("nsubj", "nsubjpass"):
                new_subject = get_entity_span(token)
                if not subject or (subject and token.text.lower() not in ("that", "which")):
                    subject = new_subject

            # Identify verbs
            if token.pos_ == "VERB":
                if current_verb:
                    # Add triples for the previous verb
                    unique_objects = list(set(objects + prep_objects))
                    for obj in unique_objects:
                        triples.append((subject, current_verb, obj))
                current_verb = token.lemma_
                objects = []
                prep_objects = []

            # Capture role or attributes related to the subject
            if token.dep_ in ("attr", "acomp"):
                role_phrase = get_entity_span(token)
                if role_phrase:
                    role = role_phrase

            # Handle relative clauses like "division that investigates"
            if token.dep_ == "relcl":
                relative_clause_subject = subject
                current_verb = token.lemma_
                objects = []

            # Identify objects (direct objects, prepositional phrases, etc.)
            if token.dep_ in ("dobj", "pobj", "obj"):
                obj_phrase = get_entity_span(token)
                if obj_phrase and obj_phrase not in objects:
                    objects.append(obj_phrase)

            # Handle prepositional objects like "for the Miami-Dade Police Department"
            if token.dep_ == "prep":
                prep_phrase = token.text
                prep_object = " ".join([child.text for child in token.children if child.dep_ in ("pobj", "dobj")])
                if prep_object:
                    prep_objects.append(f"{prep_phrase} {prep_object}")

        # Handle remaining triples for the last verb in the sentence
        if subject and current_verb:
            unique_objects = list(set(objects + prep_objects))
            for obj in unique_objects:
                # Ensure correct subject for relative clauses
                if relative_clause_subject:
                    triples.append((relative_clause_subject, current_verb, obj))
                else:
                    triples.append((subject, current_verb, obj))
        
        # Add the role/attribute as a triple if it exists
        if subject and role:
            triples.append((subject, 'be', role))

    # Deduplicate and clean up triples
    cleaned_triples = []
    seen_triples = set()

    for subj, verb, obj in triples:
        # Clean up object phrases by removing unnecessary words and filtering out partial phrases
        cleaned_obj = obj.strip()
        for prefix in ['for ', 'the ', 'of ', 'by ']:
            if cleaned_obj.startswith(prefix):
                cleaned_obj = cleaned_obj[len(prefix):]

        # Avoid duplicates and add meaningful triples only
        triple = (subj.strip(), verb.strip(), cleaned_obj)
        if triple not in seen_triples and len(cleaned_obj.split()) > 1:
            seen_triples.add(triple)
            cleaned_triples.append(triple)

    return cleaned_triples

def extract_event_triggers_and_arguments(text):
    # Process the text using spaCy
    doc = nlp(text)
    events = []

    # Iterate over each sentence
    for sent in doc.sents:
        current_event = None

        for token in sent:
            # Event trigger: if the token is a verb (considered the event trigger)
            if token.pos_ == "VERB":
                # Start a new event with the verb as the event trigger
                current_event = {"trigger": token.lemma_, "arguments": []}

                # Find the arguments (subjects, objects, etc.)
                for child in token.children:
                    if child.dep_ in ("nsubj", "nsubjpass", "dobj", "pobj", "attr", "acomp", "prep"):
                        # Add the argument (entity) to the event's arguments
                        argument = " ".join([t.text for t in child.subtree])
                        current_event["arguments"].append({"role": child.dep_, "argument": argument})

                # Append the event (trigger + arguments) to the list of events
                if current_event:
                    events.append(current_event)

    # Display the extracted events
    for i, event in enumerate(events):
        print(f"Event {i+1}:")
        print(f"  Trigger: {event['trigger']}")
        for arg in event['arguments']:
            print(f"    Argument (Role: {arg['role']}): {arg['argument']}")

    return events

def extract_entities(token):
    """ Helper function to aggregate multi-word entities. """
    return " ".join([t.text for t in token.subtree]).strip()

def filter_entities(entities):
    """ Helper function to remove duplicates and unnecessary entities. """
    filtered = []
    seen = set()
    for entity in entities:
        # Ignore stop words and short pronouns like 'that'
        if entity.lower() not in nlp.Defaults.stop_words and len(entity.split()) > 1:
            # Ensure entity is not a duplicate
            if entity not in seen:
                seen.add(entity)
                filtered.append(entity)
    return filtered

def event_extraction_with_entities(text):
    doc = nlp(text)
    events = []

    for sent in doc.sents:
        current_event = None

        for token in sent:
            # If the token is a verb, start a new event
            if token.pos_ == "VERB":
                if current_event:
                    current_event['entities'] = filter_entities(current_event['entities'])
                    events.append(current_event)
                
                # Start a new event with the verb as the trigger
                current_event = {"trigger": token.lemma_, "entities": [], "edges": []}

            # Check for subjects, objects, and attributes
            if token.dep_ in ("nsubj", "dobj", "nsubjpass", "pobj", "attr", "acomp") and current_event:
                entity = extract_entities(token)
                if entity and entity not in current_event["entities"]:
                    current_event["entities"].append(entity)
                    current_event["edges"].append(token.dep_)

            # Handle prepositional phrases
            if token.dep_ == "prep" and current_event:
                prep_phrase = f"{token.text} " + " ".join([child.text for child in token.children if child.dep_ in ("pobj", "dobj")])
                prep_phrase = prep_phrase.strip()
                if prep_phrase and prep_phrase not in current_event["entities"]:
                    current_event["entities"].append(prep_phrase)
                    current_event["edges"].append("prep")

        # After processing the sentence, add the current event
        if current_event:
            current_event['entities'] = filter_entities(current_event['entities'])
            events.append(current_event)

    # Extract named entities using NER and integrate them into the events
    for ent in doc.ents:
        for event in events:
            # If a named entity is found within the event, add it to the entities list
            if ent.text not in event["entities"]:
                event["entities"].append(ent.text)

    # Display the extracted events and named entities
    for i, event in enumerate(events):
        print(f"Event {i+1}:")
        print(f"  Trigger: {event['trigger']}")
        print(f"  Entities: {', '.join(event['entities'])}")
        print(f"  Edges: {', '.join(event['edges'])}")

    return events

# Function to extract triples with coreference resolution using spaCy
def extract_triples_with_coref_and_spacy(text):
    
    # Resolve coreferences using AllenNLP
    resolved_text = predictor.coref_resolved(text)
    doc = nlp(resolved_text)
    # Combine numerical phrases with their associated nouns
    #combined_text = combine_numerical_phrases(nlp(resolved_text))
    combined_text = combine_numerical_phrases(doc)

    # Process resolved and combined text with spaCy
    doc = nlp(combined_text)
    triples = []
    attributes = {}

    for sent in doc.sents:
        subjects = []
        objects = []
        verbs = []
        dates = []

        for token in sent:
            if token.dep_ in ["nsubj", "nsubjpass"]:
                subjects.append(extract_compound_nouns(token))
            elif token.dep_ in ["dobj", "pobj"]:
                objects.append(extract_compound_nouns(token))
            elif token.pos_ == "VERB":
                verbs.append(token.lemma_)
            elif token.ent_type_ == "DATE":
                dates.append(handle_dates_and_years(token))

        for subj in subjects:
            for verb in verbs:
                for obj in objects:
                    triple = (subj, verb, obj)
                    triples.append(triple)
                    if dates:
                        if subj not in attributes:
                            attributes[subj] = set()
                        attributes[subj].update(dates)
                        if obj not in attributes:
                            attributes[obj] = set()
                        attributes[obj].update(dates)

    # Convert sets back to lists
    for key in attributes:
        attributes[key] = list(attributes[key])

    return triples, attributes

#event_details = extract_event_details(text, events)
#print("Event Details:", event_details)

# def eventExtraction_spacy1(text):
#     doc = nlp(text)
#     # Extract events by focusing on verbs and their associated entities
#     events = []

#     for sent in doc.sents:
#         event = {"verb": None, "entities": []}
#         for token in sent:
#             # If the token is a verb, consider it as a potential event
#             if token.pos_ == "VERB":
#                 event["verb"] = token.lemma_

#             # If the token is a subject or object, consider it as an entity involved in the event
#             if token.dep_ in ("nsubj", "dobj", "nsubjpass", "pobj"):
#                 event["entities"].append(token.text)

#         if event["verb"]:
#             events.append(event)

#     # Display the extracted events
#     for i, event in enumerate(events):
#         print(f"Event {i+1}:")
#         print(f"  Verb: {event['verb']}")
#         print(f"  Entities: {', '.join(event['entities'])}")

#     return events

def eventExtraction_spacy1(text):
    doc = nlp(text)
    # Extract events by focusing on verbs and their associated entities
    events = []

    for sent in doc.sents:
        current_event = None

        for token in sent:
            # If the token is a verb, start a new event
            if token.pos_ == "VERB":
                # If there's a current event, save it before starting a new one
                if current_event:
                    events.append(current_event)
                
                # Start a new event with the verb
                current_event = {"verb": token.lemma_, "entities": [], "edges": []}

            # If the token is a subject or object, add it to the current event's entities
            if token.dep_ in ("nsubj", "dobj", "nsubjpass", "pobj") and current_event:
                current_event["entities"].append(token.text)
                current_event["edges"].append(token.dep_)

        # After processing the sentence, add the last event if it exists
        if current_event:
            events.append(current_event)

    # Display the extracted events
    for i, event in enumerate(events):
        print(f"Event {i+1}:")
        print(f"  Verb: {event['verb']}")
        print(f"  Entities: {', '.join(event['entities'])}")
        print(f"  Edges: {', '.join(event['edges'])}")

    return events

def extract_named_entities(text):
    # Process the text using spaCy's NLP pipeline
    doc = nlp(text)

    # Extract named entities
    named_entities = [(ent.text, ent.label_) for ent in doc.ents]

    # Display the extracted named entities
    for entity, label in named_entities:
        print(f"Entity: {entity}, Label: {label}")

    return named_entities



def eventExtraction_spacy2(text):
    from nltk import tokenize
    from nltk.corpus import wordnet as wn
    from nltk.tokenize import word_tokenize
    from nltk import pos_tag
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

    # 5. Named Entity Recognition (NER) and Disambiguation
    for ent in doc.ents:
        print(f"Entity: {ent.text}, Type: {ent.label_}")
        # Named Entity Disambiguation (NED) using a knowledge base (e.g., DBpedia) would be custom

    # Syntactic Parsing
    for token in doc:
        print(f"Token: {token.text}, Dependency: {token.dep_}, Head: {token.head.text}")

    # Temporal Expression Recognition
    for ent in doc.ents:
        if ent.label_ == "DATE" or ent.label_ == "TIME":
            print(f"Temporal Expression: {ent.text}")
    
    # Example function to organize events on a timeline
    def organize_on_timeline(doc):
        events = []
        for ent in doc.ents:
            if ent.label_ == "DATE" or ent.label_ == "TIME":
                events.append((ent.text, ent.start_char, ent.end_char))
        return sorted(events, key=lambda x: x[1])
    
    timeline = organize_on_timeline(doc)
    print("Timeline of events:", timeline)

def eventExtraction_spacy3(text):
    doc = nlp(text)
    
    # Extract subjects, objects, and predicates
    sents = []
    for sent in doc.sents:
        subjects = [tok.text for tok in sent if tok.dep_ in ("nsubj", "nsubjpass")]
        objects = [tok.text for tok in sent if tok.dep_ in ("dobj", "attr")]
        predicates = [tok.text for tok in sent if tok.dep_ == "ROOT"]
        sents.append((subjects, objects, predicates))
    
    # Extract named entities
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    
    return sents, entities




def extractEventsUsingBERT(text):
    
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertForTokenClassification.from_pretrained('./event_extraction_model')

    # # Ensure the sentence is a string
    if isinstance(text, str):
        text = [text]

    # # Tokenize the new text
    # inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True)
    
    # # Predict events using the fine-tuned model
    # with torch.no_grad():
    #     outputs = model(**inputs)
    #     predictions = outputs.logits.argmax(dim=-1).squeeze().tolist()
    
    # # Decode tokens and predictions
    # tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'].squeeze().tolist())
    # pred_labels = [model.config.id2label[pred] for pred in predictions]

    # # Print tokens and predictions
    # print("Tokens:", tokens)
    # print("Predictions:", pred_labels)

    # # Extract events
    # events = [token for token, label in zip(tokens, pred_labels) if label == 'event']
    # return events

    tokens = tokenizer(text, return_tensors="pt")
    outputs = model(**tokens)
    predictions = torch.argmax(outputs.logits, dim=2).squeeze().tolist()
    tokens = tokenizer.convert_ids_to_tokens(tokens['input_ids'].squeeze().tolist())
    
    # Decode tokens and extract events
    events = []
    for token, prediction in zip(tokens, predictions):
        if prediction == 1:  # Assuming label 1 corresponds to an event
            events.append(token)
    
    return events


def extract_compound_nouns(token):
    """Helper function to extract compound nouns."""
    compound_tokens = [child.text for child in token.children if child.dep_ == "compound"]
    if compound_tokens:
        return " ".join(compound_tokens) + " " + token.text
    return token.text

def combine_numerical_phrases(doc):
    """Helper function to combine numerical phrases with their associated nouns."""
    combined_phrases = []
    i = 0
    while i < len(doc):
        token = doc[i]
        if token.like_num:
            # Combine with the next token if it's a noun
            if i + 1 < len(doc) and doc[i + 1].pos_ == "NOUN":
                combined_phrases.append(token.text + " " + doc[i + 1].text)
                i += 1  # Skip the next token
            else:
                combined_phrases.append(token.text)
        else:
            combined_phrases.append(token.text)
        i += 1
    return " ".join(combined_phrases)

def handle_dates_and_years(token):
    """Helper function to handle dates and years."""
    if token.ent_type_ in ["DATE"]:
        return token.text
    return ""

# Convert KG into triples

def convert_kg_to_triples(G):
   #return: A list of triples (head, relation, tail) 
    triples = []
    for head, tail, data in G.edges(data=True):
        relation = data.get('relation')
        if relation:
            triples.append((head, relation, tail))
    return triples
