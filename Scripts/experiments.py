import networkx as nx
import spacy
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from node2vec import Node2Vec
import torch

# Load SpaCy model
nlp = spacy.load("en_core_web_sm")

def analyze_graph_impact(G):
    print(f"Number of nodes: {G.number_of_nodes()}")
    print(f"Number of edges: {G.number_of_edges()}")
    print(f"Average degree: {np.mean([d for n, d in G.degree()])}")
    print(f"Average clustering coefficient: {nx.average_clustering(G)}")
    #print(f"Average shortest path length: {nx.average_shortest_path_length(G)}")

def jaccard_similarity(set1, set2):
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union != 0 else 0.0

# Function to compare structural similarity of two KGs
def compare_kgs(G1, G2):
    # Extract node neighborhoods for all nodes in G1 and G2
    neighborhoods_G1 = {node: set(nx.neighbors(G1, node)) for node in G1.nodes}
    neighborhoods_G2 = {node: set(nx.neighbors(G2, node)) for node in G2.nodes}

    # Calculate Jaccard similarity coefficient for each node's neighborhood
    similarities = []
    for node in G1.nodes:
        if node in neighborhoods_G1 and node in neighborhoods_G2:
            neighbors_G1 = neighborhoods_G1[node]
            neighbors_G2 = neighborhoods_G2[node]
            jaccard_sim = jaccard_similarity(neighbors_G1, neighbors_G2)
            similarities.append(jaccard_sim)

    # Average similarity across all nodes
    average_similarity = sum(similarities) / len(similarities) if similarities else 0.0
    return average_similarity

#how well G (with embeddings) replicates the structure of G_ (without embeddings)
def evaluate_kg(G1, G2):
    nodes = set(G1.nodes()).intersection(set(G2.nodes()))
    y_true = []
    y_pred = []

    for node in nodes:
        neighbors_G1 = set(nx.neighbors(G1, node))
        neighbors_G2 = set(nx.neighbors(G2, node))

        all_neighbors = neighbors_G1.union(neighbors_G2)
        for neighbor in all_neighbors:
            if neighbor in neighbors_G1:
                y_true.append(1)
            else:
                y_true.append(0)
            if neighbor in neighbors_G2:
                y_pred.append(1)
            else:
                y_pred.append(0)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    return accuracy, precision, recall, f1

#Compute cosine similarity or other distance metrics between embeddings of corresponding nodes in G1 and G2.
def node_embedding_similarity(G1, G2):

    # Initialize and train Node2Vec model
    node2vec1 = Node2Vec(G1, dimensions=64, walk_length=30, num_walks=200, workers=4)
    model1 = node2vec1.fit(window=10, min_count=1, batch_words=4)

    # Initialize and train Node2Vec model
    node2vec2 = Node2Vec(G2, dimensions=64, walk_length=30, num_walks=200, workers=4)
    model2 = node2vec2.fit(window=10, min_count=1, batch_words=4)

    embeddings_G1 = np.array([model1.wv[str(node)] for node in G1.nodes()])# Node embeddings for G1
    embeddings_G2 = np.array([model2.wv[str(node)] for node in G2.nodes()])  # Node embeddings for G2

    similarities = cosine_similarity(embeddings_G1, embeddings_G2)
    avg_similarity = np.mean(similarities)
    return avg_similarity

# Function to get embeddings for row text
def get_text_embedding(text, model):
    for idx, text in enumerate(text):
        doc = nlp(text)
        embeddings = [model[word.text] for word in doc if word.text in model]
    return np.mean(embeddings, axis=0) if embeddings else np.zeros(model.vector_size)

def get_text_embedding_bert(text, model, tokenizer):
    # Tokenize the text
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True)
    
    # Get BERT embeddings
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Extract the embeddings from the [CLS] token
    cls_embedding = outputs.last_hidden_state[:, 0, :].detach().numpy().flatten()
    
    return cls_embedding

# def get_kg_node_embeddings(G, default_embedding=None):
#     if default_embedding is None:
#         default_embedding = np.zeros(300)  # Assuming the default embedding size is 300
#     return {node: G.nodes[node].get('embedding', default_embedding) for node in G.nodes()}


def get_kg_node_embeddings(G, model=None, default_embedding=None):
    if default_embedding is None:
        default_embedding = np.zeros(300)  # Assuming the default embedding size is 300

    embeddings = {}
    for node in G.nodes():
        if 'embedding' in G.nodes[node]:
            embeddings[node] = G.nodes[node]['embedding']
        elif model is not None:
            node_str = str(node)
            if node_str in model.wv:
                embeddings[node] = model.wv[node_str]
            else:
                print(f"Warning: Node '{node_str}' not found in the word embedding model. Using default embedding.")
                embeddings[node] = default_embedding
        else:
            print(f"Warning: Node '{node}' does not have an embedding. Using default embedding.")
            embeddings[node] = default_embedding
    return embeddings

def calculate_average_similarity(kg_node_embeddings, text_embedding):
    similarities = []
    for node, embedding in kg_node_embeddings.items():
        similarity = cosine_similarity(text_embedding.reshape(1, -1), embedding.reshape(1, -1))[0][0]
        similarities.append(similarity)
    
    # Calculate average similarity
    average_similarity = np.mean(similarities)
    return average_similarity

#def get_kg_node_embeddings_bert(G, model, default_embedding=None, tokenizer=None):
def get_kg_node_embeddings_bert(G, model, tokenizer,default_embedding):
    if default_embedding is None:
        default_embedding = np.zeros(768)  # BERT base model has 768-dimensional embeddings

    embeddings = {}
    for node in G.nodes():
        if 'embedding' in G.nodes[node]:
            embeddings[node] = G.nodes[node]['embedding']
        elif model is not None and tokenizer is not None:
            # Use the provided model to generate an embedding
            node_str = str(node)
            embedding = get_bert_embedding(node_str, tokenizer, model)
            embeddings[node] = embedding
            G.nodes[node]['embedding'] = embedding  # Optionally store the embedding in the graph
        else:
            print(f"Warning: Node '{node}' does not have an embedding. Using default embedding.")
            embeddings[node] = default_embedding
    return embeddings

def get_bert_embedding(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    cls_embedding = outputs.last_hidden_state[:, 0, :].detach().numpy().flatten()
    return cls_embedding

def calculate_average_similarity_bert(kg_node_embeddings, text_embedding):
    similarities = []

    # Ensure text_embedding is a numpy array
    text_embedding = np.array(text_embedding)

    for node, embedding in kg_node_embeddings.items():
        # Ensure node embedding is a numpy array
        embedding = np.array(embedding)
        
        # Calculate cosine similarity
        similarity = cosine_similarity(text_embedding.reshape(1, -1), embedding.reshape(1, -1))[0][0]
        similarities.append(similarity)
    
    # Calculate average similarity
    average_similarity = np.mean(similarities)
    return average_similarity