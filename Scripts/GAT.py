import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
import numpy as np
from torch_geometric.utils import from_networkx, negative_sampling, train_test_split_edges
from itertools import combinations
import itertools

# Define the GAT-based model for link prediction
class GATLinkPredictor(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GATLinkPredictor, self).__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=8, dropout=0.6)
        self.conv2 = GATConv(hidden_channels * 8, out_channels, heads=1, concat=False, dropout=0.6)
    
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        
        # GAT layers
        x = F.elu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        
        # Return node embeddings to be used for link prediction
        return x
    
    def predict(self, x, edge_index):
        # Compute edge logits for positive and negative edges
        edge_logits = (x[edge_index[0]] * x[edge_index[1]]).sum(dim=-1)
        return torch.sigmoid(edge_logits)

def train_link_predictor(model, data, optimizer):
    model.train()
    optimizer.zero_grad()

    # Get node embeddings
    x = model(data)
    
    # Compute edge logits for positive and negative edges
    pos_edge_logits = model.predict(x, data.train_pos_edge_index)
    neg_edge_logits = model.predict(x, data.train_neg_edge_index)

    # Compute loss
    pos_loss = -torch.log(pos_edge_logits + 1e-15).mean()  # Add a small value to avoid log(0)
    neg_loss = -torch.log(1 - neg_edge_logits + 1e-15).mean()
    loss = pos_loss + neg_loss
    
    loss.backward()
    optimizer.step()
    
    return loss.item()

def test_link_predictor(model, data):
    model.eval()
    
    with torch.no_grad():
        x = model(data)
        pos_edge_logits = model.predict(x, data.test_pos_edge_index)
        neg_edge_logits = model.predict(x, data.test_neg_edge_index)
        
        # Compute accuracy
        pos_pred = pos_edge_logits > 0.5
        neg_pred = neg_edge_logits < 0.5
        accuracy = (pos_pred.sum().item() + neg_pred.sum().item()) / (pos_pred.size(0) + neg_pred.size(0))
    
    return accuracy

def prepare_data_for_link_prediction(G, embedding_dim):
    # Convert KG to PyTorch Geometric data
    data = from_networkx_with_embeddings(G, embedding_dim)

    # Train/test split for link prediction
    data = train_test_split_edges(data)
    
    # Generate negative samples for training and testing
    data.train_neg_edge_index = negative_sampling(
        edge_index=data.train_pos_edge_index,
        num_nodes=data.num_nodes,
        num_neg_samples=data.train_pos_edge_index.size(1)
    )

    data.test_neg_edge_index = negative_sampling(
        edge_index=data.test_pos_edge_index,
        num_nodes=data.num_nodes,
        num_neg_samples=data.test_pos_edge_index.size(1)
    )

    # Set edge_index to train_pos_edge_index during training
    data.edge_index = data.train_pos_edge_index

    return data

def from_networkx_with_embeddings(G, embedding_dim):
    # Filter out nodes where 'type' == 'Event'
    filtered_nodes = [node for node in G.nodes() if G.nodes[node].get('type') != 'Event']
    
    # Create a subgraph with only the filtered nodes
    filtered_subgraph = G.subgraph(filtered_nodes).copy()

    # Ensure all remaining nodes have consistent attributes, including 'embedding'
    for node in filtered_subgraph.nodes():
        if 'embedding' not in filtered_subgraph.nodes[node]:
            filtered_subgraph.nodes[node]['embedding'] = np.zeros(embedding_dim)
        
        if 'label' not in filtered_subgraph.nodes[node]:
            filtered_subgraph.nodes[node]['label'] = 'Unknown'  # or another default value
        if 'type' not in filtered_subgraph.nodes[node]:
            filtered_subgraph.nodes[node]['type'] = 'Unknown'  # or another default value
        if 'attributes' not in filtered_subgraph.nodes[node]:
            filtered_subgraph.nodes[node]['attributes'] = 'Unknown'  # or another default value

    # Ensure all edges have consistent attributes, including 'relation' and 'weight'
    for u, v, attributes in filtered_subgraph.edges(data=True):
        if 'relation' not in attributes:
            filtered_subgraph[u][v]['relation'] = 'Unknown'  # or another default value
        if 'weight' not in attributes:
            filtered_subgraph[u][v]['weight'] = 0.0  # or another default value

    # Check if the subgraph contains any edges
    if len(filtered_subgraph.edges()) == 0:
        print("Warning: The filtered subgraph contains no edges. edge_index will be None.")
    else:
        print(f"Number of edges in the filtered subgraph: {len(filtered_subgraph.edges())}")

    # Convert the filtered subgraph to a PyTorch Geometric Data object
    data = from_networkx(filtered_subgraph)

    # DEBUG: Print edge_index to ensure it's initialized
    if data.edge_index is None or data.edge_index.size(1) == 0:
        print("Warning: edge_index is None after conversion from NetworkX.")
    else:
        print(f"edge_index shape: {data.edge_index.shape}")

    # Convert embeddings to a torch tensor
    node_embeddings = torch.tensor([filtered_subgraph.nodes[node]['embedding'] for node in filtered_subgraph.nodes], dtype=torch.float)
    data.x = node_embeddings

    # Optionally convert 'relation' and 'weight' attributes into PyTorch Geometric compatible formats if needed
    edge_relations = [filtered_subgraph.edges[edge]['relation'] for edge in filtered_subgraph.edges]
    edge_weights = torch.tensor([filtered_subgraph.edges[edge]['weight'] for edge in filtered_subgraph.edges], dtype=torch.float)

    data.edge_relations = edge_relations
    data.edge_weight = edge_weights
    
    return data

def generate_all_possible_edges(num_nodes):
    # Generate all possible pairs of nodes (excluding self-loops)
    return torch.tensor(list(combinations(range(num_nodes), 2)), dtype=torch.long).t()

def predict_all_links(model, data):
    # Generate all possible edges
    all_possible_edges = generate_all_possible_edges(data.num_nodes)

    # Predict the links using the model
    x = model(data)
    predicted_links = model.predict(x, all_possible_edges)

    return all_possible_edges, predicted_links

def train_gnn_on_kg(G):
    # Prepare the data for link prediction
    embedding_dim = 768
    data = prepare_data_for_link_prediction(G, embedding_dim)

    # Initialize GNN model for link prediction
    model = GATLinkPredictor(in_channels=data.x.size(1), hidden_channels=16, out_channels=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    # Train the model
    for epoch in range(200):
        loss = train_link_predictor(model, data, optimizer)
        print(f'Epoch {epoch + 1}, Loss: {loss:.4f}')

    # Test the model
    accuracy = test_link_predictor(model, data)
    print(f'Test Accuracy: {accuracy:.4f}')

    return model

def add_predicted_links_to_kg_(G, novel_links, predicted_links, threshold=0.5):

    # Convert tensors to numpy for easier manipulation
    novel_links = novel_links.cpu().numpy()
    predicted_links = predicted_links.cpu().detach().numpy()

    # Iterate over the predicted links and add those that exceed the threshold
    for i, score in enumerate(predicted_links):
        if score > threshold:
            u, v = novel_links[:, i]
            if not G.has_edge(u, v):
                G.add_edge(u, v, weight=score, relation="predicted")  # Add the edge with a relation and weight

    # # Print the predicted links
    # node_labels = {node: data.get('label', 'Unknown') for node, data in G.nodes(data=True)}
    # predicted_edges_with_weights = [(u, v, data['weight']) for u, v, data in G.edges(data=True) if data.get('relation') == 'predicted']
    # for node1, node2, score in predicted_edges_with_weights:
    #     label1 = node_labels.get(node1, 'Unknown')
    #     label2 = node_labels.get(node2, 'Unknown')
    #     print(f"Predicted link: {label1} ({node1}) -- {label2} ({node2}) with score: {score:.4f}")
    
    return G

def add_predicted_links_to_kg(G, novel_links, predicted_links, threshold=0.5):
    # Convert tensors to numpy for easier manipulation
    novel_links = novel_links.cpu().numpy()
    predicted_links = predicted_links.cpu().detach().numpy()

    # Retrieve node labels from the graph
    node_labels = {node: data.get('label', 'Unknown') for node, data in G.nodes(data=True)}

    # Iterate over the predicted links and add those that exceed the threshold
    for i, score in enumerate(predicted_links):
        if score > threshold:
            u, v = novel_links[:, i]
            
            # Retrieve the labels for u and v
            label_u = node_labels.get(u, 'Unknown')
            label_v = node_labels.get(v, 'Unknown')

            # Print or log the link that is about to be added for clarity
            print(f"Adding link: {label_u} ({u}) -- {label_v} ({v}) with score: {score:.4f}")

            # Check if the edge already exists and add it if not
            if not G.has_edge(u, v):
                G.add_edge(u, v, weight=score, relation="predicted")  # Add the edge with a relation and weight

    return G

def mainGAT(G):
    # Prepare the data for link prediction
    embedding_dim = 768
    data = prepare_data_for_link_prediction(G, embedding_dim)

    # Train the GNN on the knowledge graph
    trained_model = train_gnn_on_kg(G)

    # Predict novel links using the trained model
    novel_links, predicted_links = predict_all_links(trained_model, data)
    print(f"Novel Links: {novel_links}")
    print(f"Predicted Links: {predicted_links}")

    G_updated = add_predicted_links_to_kg(G, novel_links, predicted_links, threshold=0.5)

    return G_updated


