import spacy
import re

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

# Example usage
text = """
The company launched its new product on 1st January 2022, and the sales campaign is expected to begin in March 2022.
The CEO announced the plans during a meeting last week.
"""

event_temporal_pairs = extract_temporal_info_with_events(text)

print(f"Event-Temporal Pairs: {event_temporal_pairs}")
