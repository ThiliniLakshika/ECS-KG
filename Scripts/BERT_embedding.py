import torch
from transformers import BertTokenizer, BertModel  # complete verison
#from transformers import DistilBertTokenizer, DistilBertModel  #smaller version
import networkx as nx
import numpy as np

# Function to generate BERT embeddings for a given text
def get_bert_embedding(text, model, tokenizer, device):
    inputs = tokenizer(text, return_tensors='pt', max_length=512, truncation=True, padding=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
    return embeddings

# Function to apply BERT embeddings to an existing KG
def apply_bert_embeddings_to_kg(G, model, tokenizer, device):
    for node in G.nodes(data=True):
        node_data = node[1]
        if 'label' in node_data:
            text = node_data['label']
        else:
            text = str(node[0])  # Use the node identifier if no label is available
        embedding = get_bert_embedding(text, model, tokenizer, device)
        G.nodes[node[0]]['embedding'] = embedding
    return G

def mainBERT(G):
    # Load pre-trained BERT model and tokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased') # this is the complete model
    model = BertModel.from_pretrained('bert-base-uncased').to(device)

    # Load model and tokenizer (***temporarly used this due to memory issues)
    #tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    #model = DistilBertModel.from_pretrained('distilbert-base-uncased').to(device)

    # Apply BERT embeddings to the KG
    G_with_embeddings = apply_bert_embeddings_to_kg(G, model, tokenizer, device)

    # Print embeddings for each node
    # for node in G_with_embeddings.nodes(data=True):
    #     print(f"Node: {node[0]}, Embedding: {node[1].get('embedding', 'No embedding')}")
    print(f"BERT embeddings added succesfully.")
    
    return G_with_embeddings
