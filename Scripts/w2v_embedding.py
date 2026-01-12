import networkx as nx
from gensim.models import KeyedVectors
import numpy as np

model_path = 'C:\\Users\\laksh\\gensim-data\\word2vec-google-news-300\\GoogleNews-vectors-negative300.bin'
#word2vec_model = KeyedVectors.load_word2vec_format(model_path, binary=True,limit=1000000)
word2vec_model = KeyedVectors.load_word2vec_format(model_path, binary=True)

def get_embedding(label, w2v_model):
    words = label.split()
    word_embeddings = []

    for word in words:
        if word in w2v_model:
            word_embeddings.append(w2v_model[word])
        else:
            print(f"Word '{word}' not found in the model, using 'unknown' embedding.")
            return None
    
    if word_embeddings:
        return np.mean(word_embeddings, axis=0)
    else:
        return None
    
# Create a function to add Word2Vec embeddings to the nodes
def add_w2v_embeddings(G, w2v_model):
    unknown_embedding = w2v_model['unknown'] if 'unknown' in w2v_model else np.random.rand(w2v_model.vector_size)

    for node, data in G.nodes(data=True):
        if data.get('type') != 'Event':  # Skip nodes with type 'Event'
            label = data.get('label')
            embedding = get_embedding(label, w2v_model)

            if embedding is not None:
                G.nodes[node]['embedding'] = embedding
            else:
                G.nodes[node]['embedding'] = unknown_embedding
    return G

def mainw2v(G):
    
    # Add Word2Vec embeddings to nodes
    G_embedded = add_w2v_embeddings(G, word2vec_model)
    print(f"Word2vec embeddings added succesfully.")
    # Verify embeddings
    # for node, data in G.nodes(data=True):
    #     if 'embedding' in data:
    #         print(f"Node: {node}, Embedding: {data['embedding'][:5]}...")  # Printing first 5 dimensions for brevity

    return G_embedded