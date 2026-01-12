import numpy as np
import random
from itertools import combinations
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,precision_score, recall_score, f1_score,accuracy_score,classification_report
import networkx as nx
from experiments import analyze_graph_impact

def create_samples(G):
    # Generate positive samples (existing edges)
    positive_samples = [(u, v) for u, v in G.edges()]

    # Generate negative samples (non-existing edges)
    all_nodes = list(G.nodes())
    negative_samples = []
    while len(negative_samples) < len(positive_samples):
        u, v = random.sample(all_nodes, 2)
        if not G.has_edge(u, v):
            negative_samples.append((u, v))

    return positive_samples, negative_samples

def get_node_embedding(G, node):
    if G.nodes[node].get('type') == 'Event':
        raise ValueError(f"Node {node} is of type 'Event' and does not have an embedding.")
    if 'embedding' in G.nodes[node]:
        return G.nodes[node]['embedding']
    else:
        raise KeyError(f"Node {node} does not have an embedding.")

def prepare_dataset(G, positive_samples, negative_samples):
    X = []
    y = []

    for u, v in positive_samples:
        try:
            emb_u = get_node_embedding(G, u)
            emb_v = get_node_embedding(G, v)
            X.append(np.concatenate([emb_u, emb_v]))
            y.append(1)
        except (KeyError, ValueError) as e:
            print(e)

    for u, v in negative_samples:
        try:
            emb_u = get_node_embedding(G, u)
            emb_v = get_node_embedding(G, v)
            X.append(np.concatenate([emb_u, emb_v]))
            y.append(0)
        except (KeyError, ValueError) as e:
            print(e)

    return np.array(X), np.array(y)

def predict_novel_links(G, clf, threshold=0.5):
    all_nodes = list(G.nodes())
    potential_links = combinations(all_nodes, 2)

    novel_links = []
    for u, v in potential_links:
        if not G.has_edge(u, v):
            try:
                embedding_u = get_node_embedding(G, u)
                embedding_v = get_node_embedding(G, v)
                embedding = np.concatenate([embedding_u, embedding_v])
                prob = clf.predict_proba([embedding])[0][1]

                if prob > threshold:
                    novel_links.append((u, v, prob))
            except (KeyError, ValueError) as e:
                print(e)

    return novel_links

def add_novel_links_to_graph(G, novel_links):
    for u, v, prob in novel_links:
        if prob > 0.8: # add the novel link only if prob is greater than 0.5
            G.add_edge(u, v, weight=prob)
    return G

# Main execution
def mainExecutionLinkPrediction(G):
    # Create samples
    positive_samples, negative_samples = create_samples(G)

    # Prepare the dataset
    X, y = prepare_dataset(G, positive_samples, negative_samples)

    # Split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train a logistic regression classifier
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    # Analyze impact before adding novel links
    print("Before adding novel links:")
    analyze_graph_impact(G)

    ############## Evaluate the classifier used for link prediction
    #Objective: Assess how well your KG can predict missing links between entities.
    y_pred = clf.predict(X_test)
    roc_auc = roc_auc_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f'Accuracy: {accuracy:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')
    print(f'F1-Score: {f1:.4f}')
    print(f'ROC AUC: {roc_auc:.4f}')
    print("Classification Report:\n", classification_report(y_test, y_pred))

    # Predict novel links
    novel_links = predict_novel_links(G, clf)

    # Add novel links to the KG
    add_novel_links_to_graph(G, novel_links)

    print("After adding novel links:")
    analyze_graph_impact(G)