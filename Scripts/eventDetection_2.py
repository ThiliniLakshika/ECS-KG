# This content is included in def eventExtraction_spacy1(text): function
import spacy

# Load the English model in SpaCy
nlp = spacy.load("en_core_web_sm")

# Example text document
text = """
On March 15, 2023, a major earthquake struck the city of Los Angeles, causing widespread damage and panic among residents. The earthquake, which measured 7.8 on the Richter scale, occurred at 3:15 PM local time and lasted for approximately 45 seconds. Following the quake, emergency services were quickly deployed to assess the damage and assist those in need. Several buildings in downtown Los Angeles collapsed, including the historic Wilshire Grand Center, trapping hundreds of people under the rubble. Rescue teams worked throughout the night to reach survivors, and by the morning of March 16, over 200 people had been rescued.
In the wake of the disaster, the Governor of California, Gavin Newsom, declared a state of emergency, and the National Guard was called in to assist with rescue operations. Hospitals in the area were overwhelmed with the injured, and temporary shelters were set up to accommodate those who had lost their homes.
As aftershocks continued to shake the region, authorities warned residents to stay away from damaged structures and to prepare for possible evacuations. Meanwhile, engineers began assessing the safety of bridges, roads, and other critical infrastructure.
By March 18, the situation had stabilized, and recovery efforts were well underway. Donations poured in from across the country to support the relief efforts, and the federal government pledged additional funding to help rebuild the affected areas.
"""
# Process the text with SpaCy
doc = nlp(text)

# Extract events by focusing on verbs and their associated entities
events = []

for sent in doc.sents:
    event = {"verb": None, "entities": []}
    for token in sent:
        # If the token is a verb, consider it as a potential event
        if token.pos_ == "VERB":
            event["verb"] = token.lemma_

        # If the token is a subject or object, consider it as an entity involved in the event
        if token.dep_ in ("nsubj", "dobj", "nsubjpass", "pobj"):
            event["entities"].append(token.text)

    if event["verb"]:
        events.append(event)

# Display the extracted events
for i, event in enumerate(events):
    print(f"Event {i+1}:")
    print(f"  Verb: {event['verb']}")
    print(f"  Entities: {', '.join(event['entities'])}")
