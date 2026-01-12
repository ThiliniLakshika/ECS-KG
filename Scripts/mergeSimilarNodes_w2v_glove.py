import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from sklearn.metrics import pairwise_distances
from scipy.stats import spearmanr
from experiments import analyze_graph_impact

def get_node_embeddings(G, model=None):
    embeddings = {}
    for node in G.nodes():
        if 'embedding' in G.nodes[node]:
            embeddings[node] = G.nodes[node]['embedding']
        elif model is not None:
            node_str = str(node)
            if node_str in model.wv:
                embeddings[node] = model.wv[node_str]
            else:
                print(f"Warning: Node '{node_str}' not found in the word embedding model.")
        else:
            print(f"Warning: Node '{node}' does not have an embedding.")
    return embeddings

def find_similar_nodes(kg_node_embeddings, threshold=0.5):
    similar_pairs = []
    nodes = list(kg_node_embeddings.keys())
    embeddings = np.array([kg_node_embeddings[node] for node in nodes])

    similarity_matrix = cosine_similarity(embeddings)

    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            similarity = similarity_matrix[i, j]
            if similarity >= threshold:
                similar_pairs.append((nodes[i], nodes[j], similarity))
                
    return similar_pairs

def merge_nodes(G, node1, node2):
    if 'embedding' not in G.nodes[node1] or 'embedding' not in G.nodes[node2]:
        raise KeyError(f"One of the nodes {node1} or {node2} does not have an embedding.")
    
    # Combine embeddings
    embedding1 = G.nodes[node1]['embedding']
    embedding2 = G.nodes[node2]['embedding']
    new_embedding = (embedding1 + embedding2) / 2
    
    # Combine edges
    new_node = f"{node1}_{node2}"
    G.add_node(new_node, embedding=new_embedding)
    
    for neighbor in set(G.neighbors(node1)).union(set(G.neighbors(node2))):
        if neighbor != node1 and neighbor != node2:
            G.add_edge(new_node, neighbor)
    
    # Remove original nodes
    G.remove_node(node1)
    G.remove_node(node2)
    
    return new_node

# # Evaluate the success of the results
# def evaluate_merging(original_embeddings, merged_embeddings, threshold=0.9):
#     nodes = list(original_embeddings.keys())
    
#     # Ensure all nodes have embeddings in both original and merged
#     common_nodes = [node for node in nodes if node in merged_embeddings]
#     if len(common_nodes) == 0:
#         print("No common nodes with embeddings found between original and merged.")
#         return 0, 0, 0
    
#     # Create similarity matrices for original and merged embeddings
#     original_embeddings_array = np.array([original_embeddings[node] for node in common_nodes])
#     merged_embeddings_array = np.array([merged_embeddings[node] for node in common_nodes])
    
#     original_similarity = 1 - pairwise_distances(original_embeddings_array, metric='cosine')
#     merged_similarity = 1 - pairwise_distances(merged_embeddings_array, metric='cosine')
    
#     # Calculate MRR and Hits@K
#     mrr = 0
#     hits_at_k = 0
#     k = 10
#     count = 0
    
#     for i, node in enumerate(common_nodes):
#         # Get original and merged ranks for the node
#         original_ranks = np.argsort(-original_similarity[i])
#         merged_ranks = np.argsort(-merged_similarity[i])
        
#         # Find rank of true match in merged
#         true_match = common_nodes.index(node)
#         merged_rank = np.where(merged_ranks == true_match)[0][0] + 1
        
#         mrr += 1 / merged_rank
#         if merged_rank <= k:
#             hits_at_k += 1
#         count += 1
    
#     if count > 0:
#         mrr /= count
#         hits_at_k /= count
#     else:
#         mrr = 0
#         hits_at_k = 0
    
#     # Calculate rank correlation
#     rank_correlation = []
#     for i in range(len(common_nodes)):
#         original_ranks = np.argsort(-original_similarity[i])
#         merged_ranks = np.argsort(-merged_similarity[i])
#         correlation, _ = spearmanr(original_ranks, merged_ranks)
#         rank_correlation.append(correlation)
    
#     avg_rank_correlation = np.mean(rank_correlation) if rank_correlation else 0
    
#     return mrr, hits_at_k, avg_rank_correlation

# Evaluate the success of the results
def evaluate_merging(original_embeddings, merged_embeddings, k_values=[1, 3, 5, 10]):
    nodes = list(original_embeddings.keys())
    
    # Ensure all nodes have embeddings in both original and merged
    common_nodes = [node for node in nodes if node in merged_embeddings]
    if len(common_nodes) == 0:
        print("No common nodes with embeddings found between original and merged.")
        return 0, 0, 0, {}, {}, {}
    
    # Create similarity matrices for original and merged embeddings
    original_embeddings_array = np.array([original_embeddings[node] for node in common_nodes])
    merged_embeddings_array = np.array([merged_embeddings[node] for node in common_nodes])
    
    original_similarity = 1 - pairwise_distances(original_embeddings_array, metric='cosine')
    merged_similarity = 1 - pairwise_distances(merged_embeddings_array, metric='cosine')
    
    # Calculate MRR, Hits@K, Precision@K, and Recall@K
    mrr = 0
    mean_rank = 0
    hits_at_k = {k: 0 for k in k_values}
    precision_at_k = {k: [] for k in k_values}
    recall_at_k = {k: [] for k in k_values}
    count = 0
    
    for i, node in enumerate(common_nodes):
        # Get original and merged ranks for the node
        original_ranks = np.argsort(-original_similarity[i])
        merged_ranks = np.argsort(-merged_similarity[i])
        
        # Find rank of true match in merged
        true_match = common_nodes.index(node)
        merged_rank = np.where(merged_ranks == true_match)[0][0] + 1
        
        mrr += 1 / merged_rank
        mean_rank += merged_rank
        if merged_rank <= k_values[-1]:
            for k in k_values:
                if merged_rank <= k:
                    hits_at_k[k] += 1
                correct_predictions = (merged_ranks[:k] == true_match).sum().item()
                precision = correct_predictions / k
                recall = correct_predictions / 1  # There's only one correct tail
                precision_at_k[k].append(precision)
                recall_at_k[k].append(recall)
        count += 1
    
    if count > 0:
        mrr /= count
        mean_rank /= count
        for k in k_values:
            hits_at_k[k] /= count
            precision_at_k[k] = np.mean(precision_at_k[k]) if precision_at_k[k] else 0
            recall_at_k[k] = np.mean(recall_at_k[k]) if recall_at_k[k] else 0
    else:
        mrr = 0
        mean_rank = 0
        for k in k_values:
            hits_at_k[k] = 0
            precision_at_k[k] = 0
            recall_at_k[k] = 0
    
    # Calculate rank correlation
    rank_correlation = []
    for i in range(len(common_nodes)):
        original_ranks = np.argsort(-original_similarity[i])
        merged_ranks = np.argsort(-merged_similarity[i])
        correlation, _ = spearmanr(original_ranks, merged_ranks)
        rank_correlation.append(correlation)
    
    avg_rank_correlation = np.mean(rank_correlation) if rank_correlation else 0
    
    return mrr, mean_rank, hits_at_k, precision_at_k, recall_at_k, avg_rank_correlation

# Main execution
def mainExecutionMergingNodes(G):
    
    # Analyze impact before adding novel links
    print("Before merging:")
    analyze_graph_impact(G)

    # Assuming kg_node_embeddings is a dictionary with node embeddings
    kg_node_embeddings = get_node_embeddings(G)
    similar_pairs = find_similar_nodes(kg_node_embeddings, threshold=0.9)
    print(f"Similar pairs: {similar_pairs}")

    # Merge all similar pairs
    for node1, node2, similarity in similar_pairs:
        if similarity >= 0.5:
            try:
                new_node = merge_nodes(G, node1, node2)
                print(f"Merged {node1} and {node2} into {new_node} with similarity {similarity:.2f}")
            except KeyError as e:
                print(f"Skipping pair ({node1}, {node2}): {e}")

    # Analyze impact after adding novel links
    print("After merging:")
    analyze_graph_impact(G)

    # Get merged embeddings
    merged_embeddings = get_node_embeddings(G)

    # Evaluate the merging success
    #mrr, hits_at_k, avg_rank_correlation = evaluate_merging(kg_node_embeddings, merged_embeddings)

    #print(f'MRR: {mrr:.4f},{mrr}')
    #print(f'Hits@10: {hits_at_k:.4f},{hits_at_k}')
    #print(f'Average Rank Correlation: {avg_rank_correlation:.4f},{avg_rank_correlation}')
    # Evaluate the merging success
    mrr, mean_rank, hits_at_k, precision_at_k, recall_at_k, avg_rank_correlation = evaluate_merging(kg_node_embeddings, merged_embeddings)

    print(f'MRR: {mrr:.4f}')
    print(f'Mean Rank: {mean_rank:.4f}')
    for k in hits_at_k:
        print(f'Hits@{k}: {hits_at_k[k]:.4f}')
        print(f'Precision@{k}: {precision_at_k[k]:.4f}')
        print(f'Recall@{k}: {recall_at_k[k]:.4f}')
    print(f'Average Rank Correlation: {avg_rank_correlation:.4f}')