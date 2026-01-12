import networkx as nx
import numpy as np

# Function to load GloVe embeddings from a file
def load_glove_embeddings(file_path):
    embeddings_index = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype='float32')
            embeddings_index[word] = vector
    return embeddings_index

# Function to generate GloVe embeddings for a given text
def get_glove_embedding(text, embeddings_index, embedding_dim=50):
    words = text.lower().split()  # Convert all words to lowercase
    
    # Try to find the embedding for the entire text as a compound noun
    if text.lower() in embeddings_index:
        return embeddings_index[text.lower()]
    
    n = len(words)
    valid_embeddings = []
    
    # Check for the longest phrase first
    for i in range(n, 0, -1):
        for j in range(n - i + 1):
            phrase = ' '.join(words[j:j+i])
            if phrase in embeddings_index:
                if i == n:  # Found the longest phrase
                    return embeddings_index[phrase]
                else:
                    valid_embeddings.append(embeddings_index[phrase])
                    words = words[:j] + [''] * i + words[j+i:]

    # If no longest phrase is found, check for second longest phrases
    if not valid_embeddings:
        for i in range(n-1, 0, -1):
            for j in range(n - i + 1):
                phrase = ' '.join(words[j:j+i])
                if phrase in embeddings_index:
                    valid_embeddings.append(embeddings_index[phrase])
                    words = words[:j] + [''] * i + words[j+i:]
            if valid_embeddings:  # If found, break the loop and use these embeddings
                break

    # If no second longest phrases found, check for individual words
    if not valid_embeddings:
        valid_embeddings = [embeddings_index[word] for word in words if word and word in embeddings_index]
    
    # If no valid embeddings are found, return a zero vector
    if not valid_embeddings:
        return np.zeros(embedding_dim)
    
    # Return the average of all valid embeddings
    return np.mean(valid_embeddings, axis=0)

# Function to apply GloVe embeddings to an existing KG
def apply_glove_embeddings(G, embeddings_index, embedding_dim=50):
    for node in G.nodes(data=True):
        node_data = node[1]
        if 'label' in node_data:
            text = node_data['label']
        else:
            text = str(node[0])  # Use the node identifier if no label is available
        embedding = get_glove_embedding(text, embeddings_index, embedding_dim)
        G.nodes[node[0]]['embedding'] = embedding
    return G

# Example usage
def mainGlove(G):
    # Load GloVe embeddings (change the path to your GloVe file)
    glove_file_path = 'D:\\PHD\\Implementations\\Glove\\glove.6B.50d.txt'
    embeddings_index = load_glove_embeddings(glove_file_path)
    embedding_dim = 50  # Dimension of the GloVe embeddings

    # Apply GloVe embeddings to the KG
    G_with_embeddings = apply_glove_embeddings(G, embeddings_index, embedding_dim)

    # Print embeddings for each node
    for node in G_with_embeddings.nodes(data=True):
        print(f"Node: {node[0]}, Embedding: {node[1].get('embedding', 'No embedding')}")

    return G_with_embeddings