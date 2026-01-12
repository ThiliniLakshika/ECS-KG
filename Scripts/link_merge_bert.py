from transformers import BertTokenizer, BertModel
import networkx as nx
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score,roc_auc_score,precision_score, recall_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from experiments import analyze_graph_impact
from mergeSimilarNodes_w2v_glove import evaluate_merging

# Load pre-trained BERT model and tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

def get_bert_embedding(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True)
    outputs = model(**inputs)
    # Use the embeddings from the [CLS] token
    cls_embedding = outputs.last_hidden_state[:, 0, :].detach().numpy().flatten()
    return cls_embedding

def get_node_embeddings(G, tokenizer, model):
    embeddings = []
    for node in G.nodes():
        if 'embedding' in G.nodes[node]:
            embeddings.append(G.nodes[node]['embedding'])
        else:
            node_str = str(node)
            embedding = get_bert_embedding(node_str, tokenizer, model)
            G.nodes[node]['embedding'] = embedding
            embeddings.append(embedding)
    return np.array(embeddings)

def get_node_embeddings_(G, tokenizer, model):
    embeddings = {}
    for node in G.nodes():
        if 'embedding' not in G.nodes[node]:
            node_str = str(node)
            embedding = get_bert_embedding(node_str, tokenizer, model)
            G.nodes[node]['embedding'] = embedding
        embeddings[node] = G.nodes[node]['embedding']
    return embeddings

def generate_samples(G):
    positive_samples = list(G.edges())
    nodes = list(G.nodes())
    negative_samples = []

    while len(negative_samples) < len(positive_samples):
        u, v = np.random.choice(nodes, 2)
        if not G.has_edge(u, v) and u != v:
            negative_samples.append((u, v))
    return positive_samples, negative_samples

def create_feature_vectors(G, samples):
    X = []
    y = []
    for u, v in samples:
        if 'embedding' in G.nodes[u] and 'embedding' in G.nodes[v]:
            feature_vector = np.concatenate([G.nodes[u]['embedding'], G.nodes[v]['embedding']])
            X.append(feature_vector)
            y.append(1 if G.has_edge(u, v) else 0)
    return np.array(X), np.array(y)

def predict_new_links(G, clf, prob_threshold=0.8):
    nodes = list(G.nodes())
    potential_links = list(nx.non_edges(G))
    X_new = []

    for u, v in potential_links:
        if 'embedding' in G.nodes[u] and 'embedding' in G.nodes[v]:
            feature_vector = np.concatenate([G.nodes[u]['embedding'], G.nodes[v]['embedding']])
            X_new.append((u, v, feature_vector))

    X_new_features = np.array([x[2] for x in X_new])
    y_new_pred = clf.predict_proba(X_new_features)[:, 1]

    new_links = [(X_new[i][0], X_new[i][1], y_new_pred[i]) for i in range(len(y_new_pred))]
    new_links = [link for link in new_links if link[2] >= prob_threshold]

    return new_links

def find_similar_nodes(kg_node_embeddings, threshold=0.95):
    similar_pairs = []
    nodes = list(kg_node_embeddings.keys())
    embeddings = np.array([kg_node_embeddings[node] for node in nodes])
    
    similarity_matrix = cosine_similarity(embeddings)
    
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if similarity_matrix[i, j] >= threshold:
                #similar_pairs.append((nodes[i], nodes[j], similarity_matrix[i, j]))
                similar_pairs.append((nodes[i], nodes[j]))
                
    return similar_pairs

def merge_nodes(G, node1, node2):
    if 'embedding' not in G.nodes[node1] or 'embedding' not in G.nodes[node2]:
        raise KeyError(f"One of the nodes {node1} or {node2} does not have an embedding.")
    
    # Combine embeddings
    embedding1 = G.nodes[node1]['embedding']
    embedding2 = G.nodes[node2]['embedding']
    new_embedding = (embedding1 + embedding2) / 2
    
    # # Combine edges (this concatenate two node labels together with _)
    # new_node = f"{node1}_{node2}"
    # G.add_node(new_node, embedding=new_embedding)
    
    # for neighbor in set(G.neighbors(node1)).union(set(G.neighbors(node2))):
    #     if neighbor != node1 and neighbor != node2:
    #         G.add_edge(new_node, neighbor)

    # # Combine edges (this use only one node label to represent merged node)
    new_node = f"{node1}"
    G.add_node(new_node, embedding=new_embedding)
    
    for neighbor in set(G.neighbors(node1)).union(set(G.neighbors(node2))):
        if neighbor != node1 and neighbor != node2:
            G.add_edge(new_node, neighbor)
    
    # Remove original nodes
    G.remove_node(node1)
    G.remove_node(node2)
    
    return new_node

# Main execution
def mainExecutionBERT(G):

    # Analyze impact before adding novel links
    #print("Before adding novel links:")
    #analyze_graph_impact(G)

    # Generate positive and negative samples
    positive_samples, negative_samples = generate_samples(G)
    all_samples = positive_samples + negative_samples

    # Create feature vectors
    X, y = create_feature_vectors(G, all_samples)

    # Step 3: Train the Classifier
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    # Evaluate the classifier
    y_pred = clf.predict(X_test)

    # Predict Missing Links
    y_pred = clf.predict(X_test)


    ############## Evaluate the classifier used for link prediction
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
    
    #Predict new links above prob_threshold=0.8
    new_links = predict_new_links(G, clf, prob_threshold=0.5)
    print("Predicted new links:", new_links)

    # Add the predicted links to the graph
    for u, v, prob in new_links:
        G.add_edge(u, v, weight=prob)
    
    #Analyze impact after adding novel links
    print("After adding novel links:")
    analyze_graph_impact(G)

    
    # Get KG embeddings
    kg_node_embeddings = get_node_embeddings_(G,tokenizer, model)

    # Node merging
    node_embeddings = get_node_embeddings_(G, tokenizer, model)
    similar_nodes = find_similar_nodes(node_embeddings, threshold=0.95)
    print("Similar nodes (potential new entities):", similar_nodes)

    # Merge all similar pairs
    for node1, node2 in similar_nodes:
        try:
            new_node = merge_nodes(G, node1, node2)
            print(f"Merged {node1} and {node2} into {new_node}")
        except KeyError as e:
            print(f"Skipping pair ({node1}, {node2}): {e}")
    
    # Analyze impact before and after adding novel links
    print("After node merging:")
    analyze_graph_impact(G)

    # Get merged embeddings
    merged_embeddings = get_node_embeddings_(G,tokenizer, model)

    # # Evaluate the merging success
    # mrr, hits_at_k, avg_rank_correlation = evaluate_merging(kg_node_embeddings, merged_embeddings)

    # print(f'MRR: {mrr:.4f},{mrr}')
    # print(f'Hits@10: {hits_at_k:.4f},{hits_at_k}')
    # print(f'Average Rank Correlation: {avg_rank_correlation:.4f},{avg_rank_correlation}')

    # Evaluate the merging success
    mrr, mean_rank, hits_at_k, precision_at_k, recall_at_k, avg_rank_correlation = evaluate_merging(kg_node_embeddings, merged_embeddings)

    print(f'MRR: {mrr:.4f}')
    print(f'Mean Rank: {mean_rank:.4f}')
    for k in hits_at_k:
        print(f'Hits@{k}: {hits_at_k[k]:.4f}')
        print(f'Precision@{k}: {precision_at_k[k]:.4f}')
        print(f'Recall@{k}: {recall_at_k[k]:.4f}')
    print(f'Average Rank Correlation: {avg_rank_correlation:.4f}')
    return G