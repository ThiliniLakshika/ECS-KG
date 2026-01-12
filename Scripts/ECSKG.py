import spacy
import networkx as nx
import re
from nltk import pos_tag, word_tokenize
from nltk.chunk import RegexpParser

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

def ECSKGbase(text,title):
    G = nx.DiGraph()
    node_color_map = {}

    doc = nlp(str(text[0]))
    allTriples = []
    
    for sent in doc.sents:
        ### 1. Add event trigger, arguments into triples
        event_trig_args = extract_event_triggers_and_arguments(sent.text)
        # Loop through each event trigger and its arguments
        for event in event_trig_args:
            trigger = event['trigger']
            
            # For each argument of the trigger
            for argument in event['arguments']:
                role = argument['role']
                argument_text = argument['argument']
                
                # Create a triple with trigger as a node, argument as a node, and role as the edge
                triple = (trigger, role, argument_text)
                allTriples.append(triple)

                # Add nodes & edges to the graph
                G.add_edge(trigger, argument_text, relation=role) # add edge
                
                G.nodes[trigger]['type'] = 'event' # add node
                G.nodes[trigger]['label'] = trigger  
                
                G.nodes[argument_text]['type'] = 'argument'  # add node
                G.nodes[argument_text]['label'] = argument_text  

        ###  2. Add event trigger, entities into triples
        event_entities = event_extraction_with_entities(sent.text)
        for event in event_entities:
            trigger = event['trigger']
            
            entities = event.get('entities', [])
            edges = event.get('edges', [])
            
            for i in range(min(len(entities), len(edges))):  # Ensure both lists are the same length
                entity_text = entities[i]
                edge = edges[i]
                triple = (trigger, edge, entity_text)
                allTriples.append(triple)

                # Add nodes & edges to the graph
                G.add_edge(trigger, entity_text, relation=edge) # add edge
                
                G.nodes[trigger]['type'] = 'event' # add node
                G.nodes[trigger]['label'] = trigger  
                
                G.nodes[entity_text]['type'] = 'entity'  # add node
                G.nodes[entity_text]['label'] = entity_text  

        ###  3. Add extracted triples into allTriples
        triples = extract_triples_final(sent.text)
        for subj, verb, obj in triples:
            allTriples.append((subj, verb, obj))

            # Add nodes & edges to the graph
            G.add_edge(subj, obj, relation=verb) # add edge
                
            G.nodes[subj]['type'] = 'subject' # add node
            G.nodes[subj]['label'] = subj  
                
            G.nodes[obj]['type'] = 'object'  # add node
            G.nodes[obj]['label'] = obj  

        ###  4. Add named entities into triples
        namedEnt = extract_named_entities(sent.text)
        for nentity in namedEnt:
            entity = nentity[0]
            relation = 'is-a'
            NER = nentity[1]
            triple = (entity, relation, NER)
            allTriples.append(triple)

            # Add nodes & edges to the graph
            G.add_edge(entity, NER, relation=relation) # add edge
                
            G.nodes[entity]['type'] = 'entity' # add node
            G.nodes[entity]['label'] = entity  
                
            G.nodes[NER]['type'] = 'NER'  # add node
            G.nodes[NER]['label'] = NER  
        #break

    # processing 'title' to map title nodes with content nodes
    title_info = extract_title_information(title)
   
    event_date = f"2024-05-25"  # Dummy date
    md_event_source = "CNN" # meta data attribute
    md_article_author = "Suzanne Presto" # meta data attribute

    # Add event node with attributes
    G.add_node('article 1', label='article 1', type="article", event_date=event_date, md_event_source=md_event_source, md_article_author=md_article_author)
    
    for comp_noun in title_info['compound_nouns']:
        h = comp_noun
        r = 'is-presented-in'
        t = 'article 1'
        triple = (h, r, t)
        allTriples.append(triple)

        # Add nodes & edges to the graph
        G.add_edge(h, t, relation=r) # add edge
                
        G.nodes[h]['type'] = 'title' # add node
        G.nodes[h]['label'] = h  

    for named_ent in title_info['named_entities']:
        h = named_ent[0]
        r = named_ent[1]
        t = 'article 1'
        triple = (h, r, t)
        allTriples.append(triple)

        # Add nodes & edges to the graph
        G.add_edge(h, t, relation=r) # add edge
                
        G.nodes[h]['type'] = 'title' # add node
        G.nodes[h]['label'] = h

    # For each argument of the trigger
    for evt in title_info['events']:
        trigger = evt['trigger']
        role = 'has_trigger'
        argument_text = 'article 1'
                
        # Create a triple with trigger as a node, argument as a node, and role as the edge
        triple = (trigger, role, argument_text)
        allTriples.append(triple)

        # Add nodes & edges to the graph
        G.add_edge(trigger, argument_text, relation=role) # add edge
                
        G.nodes[trigger]['type'] = 'title' # add node
        G.nodes[trigger]['label'] = trigger  

    # Define node colors based on type
    node_colors_dict = {
        "event": "red",
        "argument": "green",
        "entity": "yellow",
        "subject": "blue",
        "object": "pink",
        "NER":"purple",
        "title": "brown",
        "article": "orange"
    }  
    # Assign colors to nodes that have a 'type' attribute
    node_color_map = [node_colors_dict.get(G.nodes[node].get('type', 'Unknown'), 'grey') for node in G.nodes()]

    return allTriples,G, node_color_map

def extract_title_information(text):
    results = {
        'compound_nouns': set(),
        'named_entities': [],
        'events': []
    }

    doc = nlp(str(text))

    # 1. Compound Noun Extraction (using POS tagging, dependency parsing, and chunking)
    for chunk in doc.noun_chunks:
        if len(chunk) > 1:  # Only consider multi-word phrases
            results['compound_nouns'].add(chunk.text)

    for token in doc:
        if token.dep_ == "compound":
            results['compound_nouns'].add(f"{token.text} {token.head.text}")

    tokens = word_tokenize(str(text))
    tagged = pos_tag(tokens)
    grammar = "Compound: {<JJ>*<NN><NN>+}"
    cp = RegexpParser(grammar)
    tree = cp.parse(tagged)
    for subtree in tree.subtrees():
        if subtree.label() == 'Compound':
            results['compound_nouns'].add(" ".join([word for word, tag in subtree.leaves()]))

    pattern = r'\b(\w+)\s+(\w+)\b'
    matches = re.findall(pattern, str(text))
    for match in matches:
        results['compound_nouns'].add(" ".join(match))

    # 2. Named Entity Recognition (NER)
    for ent in doc.ents:
        results['named_entities'].append((ent.text, ent.label_))

    # 3. Event Extraction (Triggers and Arguments)
    for token in doc:
        if token.pos_ == 'VERB':
            event = {
                'trigger': token.lemma_,
                'arguments': []
            }
            # Get arguments (subjects, objects, and modifiers)
            for child in token.children:
                if child.dep_ in ('nsubj', 'dobj', 'prep', 'pobj', 'amod'):
                    event['arguments'].append({
                        'role': child.dep_,
                        'argument': child.text
                    })
            results['events'].append(event)

    # Convert compound nouns set to list
    results['compound_nouns'] = list(results['compound_nouns'])

    return results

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

    print(f"Extracted triples from sentence succesfully.")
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
    # for i, event in enumerate(events):
    #     print(f"Event {i+1}:")
    #     print(f"  Trigger: {event['trigger']}")
    #     for arg in event['arguments']:
    #         print(f"    Argument (Role: {arg['role']}): {arg['argument']}")
    
    print(f"Extracted event triggers & arguments succesfully.")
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
    # for i, event in enumerate(events):
    #     print(f"Event {i+1}:")
    #     print(f"  Trigger: {event['trigger']}")
    #     print(f"  Entities: {', '.join(event['entities'])}")
    #     print(f"  Edges: {', '.join(event['edges'])}")

    print(f"Extracted event triggers & entities succesfully.")
    return events

def extract_named_entities(text):
    # Process the text using spaCy's NLP pipeline
    doc = nlp(text)

    # Extract named entities
    named_entities = [(ent.text, ent.label_) for ent in doc.ents]

    # Display the extracted named entities
    # for entity, label in named_entities:
    #     print(f"Entity: {entity}, Label: {label}")
    
    print(f"Extracted Named Entities succesfully.")
    return named_entities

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

def extract_temporal_info_with_events(text):
    # Load spaCy model
    nlp = spacy.load("en_core_web_sm")
    doc = nlp(text)

    event_temporal_pairs = []
    temporal_entities = []

    # Rule-based date regex for custom date format detection
    date_pattern = r'\b\d{1,2}(?:st|nd|rd|th)?\s(?:January|February|March|April|May|June|July|August|September|October|November|December)\s\d{4}\b|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s\d{1,2},\s\d{4}\b'

    # Extract temporal entities (NER)
    for ent in doc.ents:
        if ent.label_ in ["DATE", "TIME"]:
        #if ent.label_ in ('DATE', 'TIME', 'DURATION', 'SET'):
            temporal_entities.append((ent.text, ent.start_char))  # Store date and its position in the text

    # Extract using regex
    regex_dates = re.findall(date_pattern, text)
    for date in regex_dates:
        start_index = text.find(date)
        temporal_entities.append((date, start_index))  # Store regex dates with positions
    
    # Use spaCy dependency parsing to extract events and relate them to temporal entities
    for sent in doc.sents:  # Process each sentence separately
        events_in_sentence = []
        temporal_in_sentence = []

        for token in sent:
            # Check if token is a verb (event)
            if token.pos_ == "VERB":
                events_in_sentence.append((token.lemma_, token.idx))

            # Check for temporal entities within the sentence
            for ent in temporal_entities:
                if sent.start_char <= ent[1] <= sent.end_char:  # Check if date is in sentence
                    temporal_in_sentence.append(ent)

        # Assign the closest temporal entity to each event
        for event, event_pos in events_in_sentence:
            if temporal_in_sentence:
                # Find the closest temporal entity based on position
                closest_temporal = min(temporal_in_sentence, key=lambda x: abs(event_pos - x[1]))
                event_temporal_pairs.append((event, closest_temporal[0]))
            else:
                event_temporal_pairs.append((event, None))  # No temporal entity in the sentence
    
    return event_temporal_pairs

def applyTemporalRelations(text,G):
    doc = nlp(str(text[0]))
    
    for sent in doc.sents:
        # Extract events and associated temporal relationships
        event_temporal_pairs = extract_temporal_info_with_events(sent.text)
        #print(f"Event-Temporal Pairs: {event_temporal_pairs}")

        # Iterate over each event-temporal pair
        for event, temporal_info in event_temporal_pairs:
            # Check if temporal information is not None
            if temporal_info is not None:
                # Go through all the nodes in the graph
                for node in G.nodes():
                    # Assuming the node's 'label' attribute holds the event-related text
                    if G.nodes[node].get('label', '').lower() == event.lower():
                        # Check if 'temporal_relationship' attribute exists
                        if 'temporal_relationship' in G.nodes[node]:
                            # If it exists, append the new temporal info to the list
                            if isinstance(G.nodes[node]['temporal_relationship'], list):
                                G.nodes[node]['temporal_relationship'].append(temporal_info)
                            else:
                                G.nodes[node]['temporal_relationship'] = [G.nodes[node]['temporal_relationship'], temporal_info]
                        else:
                            # Otherwise, create a list with the new temporal info
                            G.nodes[node]['temporal_relationship'] = [temporal_info]

                        #print(f"Added temporal info '{temporal_info}' to node '{event}'")
    return G

