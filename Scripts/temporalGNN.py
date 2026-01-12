from torch_geometric_temporal.signal import StaticGraphTemporalSignal
from torch_geometric.utils import to_dense_adj
from torch_geometric_temporal.nn.recurrent import GConvLSTM
import torch
from transformers import BertTokenizer, BertModel
import numpy as np
from datetime import datetime, timedelta
import re
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, mean_absolute_error, roc_auc_score
from torch.utils.data import DataLoader
from torch_geometric.data import Dataset

# Load pre-trained BERT model and tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

# Define all possible node types in the graph
NODE_TYPES = ['event', 'argument', 'entity', 'subject', 'object', 'NER', 'title', 'article']

from torch.utils.data import Dataset

class TemporalGraphDataset(Dataset):
    def __init__(self, features, edge_index, targets):
        super(TemporalGraphDataset, self).__init__()  # Ensure proper initialization of parent class
        self.features = features
        self.edge_index = edge_index
        self.targets = targets

    def __len__(self):
        # Ensure len is based on the number of time steps (features in your case)
        return len(self.features)

    def __getitem__(self, idx):
        # Retrieve data corresponding to the given index
        x = self.features[idx]  # Features at time step `idx`
        edge_index = self.edge_index  # Shared edge index (constant across time steps)
        y = self.targets[idx]  # Targets at time step `idx`
        return x, edge_index, y

    def download(self):
        # If your dataset requires downloading, implement this method
        pass

    def process(self):
        # If your dataset requires processing, implement this method
        pass

# Custom function for converting edge_index to dense adjacency matrix
def to_dense_adj_custom(edge_index, num_nodes):
    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    row, col = edge_index
    adj[row, col] = 1  # Set edges to 1
    return adj

# Function to encode node labels using BERT model
def get_bert_embedding(text):
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=10)
    with torch.no_grad():
        outputs = model(**inputs)
        embedding = outputs.last_hidden_state.mean(dim=1).squeeze()
    return embedding

# Function to encode node type as one-hot vectors
def get_one_hot_encoding(node_type):
    one_hot_vector = np.zeros(len(NODE_TYPES))
    if node_type in NODE_TYPES:
        index = NODE_TYPES.index(node_type)
        one_hot_vector[index] = 1
    return one_hot_vector

# Function to process temporal relationships
def get_temporal_features(temporal_info):
    if temporal_info is None:
        return np.zeros(3)
    if isinstance(temporal_info, list):
        combined_features = [get_temporal_features(t) for t in temporal_info]
        return np.mean(combined_features, axis=0)
    try:
        date_format_1 = "%d %B %Y"
        date_format_2 = "%B %d, %Y"
        parsed_date = None
        for date_format in [date_format_1, date_format_2]:
            try:
                parsed_date = datetime.strptime(temporal_info, date_format)
                break
            except ValueError:
                continue
        if parsed_date:
            return np.array([parsed_date.year, parsed_date.month, parsed_date.day])
    except Exception as e:
        print(f"Error parsing date: {e}")

    relative_dates = {"yesterday": -1, "today": 0, "tomorrow": 1, "last week": -7, "next week": 7}
    if isinstance(temporal_info, str) and temporal_info.lower() in relative_dates:
        relative_delta = relative_dates[temporal_info.lower()]
        relative_date = datetime.now() + timedelta(days=relative_delta)
        return np.array([relative_date.year, relative_date.month, relative_date.day])

    return np.zeros(3)

# Combining node features
def StaticGraphTemporalSignalConversion(feature_dim, G, num_time_steps):
    node_mapping = {node: idx for idx, node in enumerate(G.nodes())}
    edge_list = [(node_mapping[src], node_mapping[tgt]) for src, tgt in G.edges()]
    edge_index = torch.tensor(edge_list, dtype=torch.long).T

    num_nodes = G.number_of_nodes()
    target_dim = 2

    time_steps = []
    for t in range(num_time_steps):
        print(f"Processing time step {t}...")  # Debug: Track time step processing
        features = torch.zeros((num_nodes, feature_dim), dtype=torch.float32)

        for i, node in enumerate(G.nodes(data=True)):
            #print(f"Processing node {i}...")  # Debug: Track node processing
            bert_embedding = get_bert_embedding(node[1]['label'])
            type_encoding = get_one_hot_encoding(node[1]['type'])
            temporal_features = get_temporal_features(node[1].get('temporal_relationship', None))

            # Ensure these are all tensors before concatenating
            features[i] = torch.cat((
                torch.tensor(bert_embedding, dtype=torch.float32),
                torch.tensor(type_encoding, dtype=torch.float32),
                torch.tensor(temporal_features, dtype=torch.float32)
            ), dim=0)

        print(f"Features for time step {t}: {features.shape}")  # Debug: Feature shape at each time step
        time_steps.append(features)

    targets = torch.zeros((num_nodes, target_dim), dtype=torch.float32)
    edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32)

    dataset = StaticGraphTemporalSignal(
        edge_index=edge_index, 
        features=[features for _ in range(num_time_steps)],  # A list of feature matrices for each time step
        targets=[targets for _ in range(num_time_steps)],    # A list of target vectors for each time step
        edge_weight=edge_weight
    )

    return dataset

# Main temporal GNN function
def temporalGNN(G):
    num_nodes = G.number_of_nodes()
    bert_dim = 768
    type_dim = 8
    temporal_dim = 3
    feature_dim = bert_dim + type_dim + temporal_dim

    model = GConvLSTM(in_channels=feature_dim, out_channels=32, K=2)

    dataset = StaticGraphTemporalSignalConversion(feature_dim, G, num_time_steps=10)

    # Ensure features are a tensor
    if isinstance(dataset.features, list):
        dataset.features = torch.stack(dataset.features)
        print("Features converted to tensor, new shape:", dataset.features.shape)  # Debug: Track tensor conversion

    # Process the dataset
    for time in range(len(dataset.features)):
        print(f"Processing snapshot {time}...")  # Debug: Track snapshot processing

        snapshot_x = dataset.features[time]
        snapshot_edge_index = dataset.edge_index

        # Convert to dense adjacency
        dense_adj = to_dense_adj_custom(snapshot_edge_index, num_nodes)

        if len(snapshot_x.shape) == 1:
            print(f"Warning: snapshot_x has shape {snapshot_x.shape}, expected at least 2 dimensions.")  # Debug
            snapshot_x = snapshot_x.unsqueeze(0)

        try:
            print(f"Edge index shape: {snapshot_edge_index.shape}, Snapshot X shape: {snapshot_x.shape}")  # Debug
            out = model(snapshot_x, snapshot_edge_index)
            output_tensor = out[0]  
            print(f"Model output for snapshot {time}: dtype: {output_tensor.dtype}, shape: {output_tensor.shape}")  # Debug
        except RuntimeError as e:
            print(f"Runtime error during model forward for snapshot {time}: {e}")  # Debug: Catch runtime errors
            print(f"Input shape: {snapshot_x.shape}, Edge Index shape: {snapshot_edge_index.shape}")

    temporal_dataset = TemporalGraphDataset(dataset.features, dataset.edge_index, dataset.targets)
    test_dataloader = DataLoader(temporal_dataset, batch_size=1, shuffle=False)
    metrics = evaluate_temporal_gnn(model, test_dataloader, task='classification')
    print(metrics)  # Debug: Print metrics after evaluation

# Evaluation function
def evaluate_temporal_gnn(gnn_model, dataloader, task='classification'):
    gnn_model.eval()
    all_predictions = []
    all_labels = []

    # Check if the dataloader is yielding batches
    print(f"Dataloader size: {len(dataloader)}")

    with torch.no_grad():
        for i, (features, edge_index, labels) in enumerate(dataloader):
            print(f"Processing batch {i+1}")
            print(f"Features shape: {features.shape}, Edge Index shape: {edge_index.shape}, Labels shape: {labels.shape}")

            if edge_index.dim() == 3 and edge_index.size(0) == 1:
                edge_index = edge_index.squeeze(0)  # Make sure it's [2, num_edges]
            print(f"Edge Index after squeeze: {edge_index.shape}")

            try:
                outputs = gnn_model(features, edge_index)  # Forward pass
            except Exception as e:
                print(f"Error in model forward pass: {e}")
                continue  # Skip to next batch

            print(f"Model output shape: {outputs.shape}")

            # Classification or regression task
            if task == 'classification':
                labels = labels.argmax(dim=-1)  # Convert from one-hot to class indices
                predictions = torch.argmax(outputs, dim=-1)  # Predicted class indices
            elif task == 'regression':
                predictions = outputs.squeeze()  # Adjust for regression output shape

            print(f"Appending predictions and labels for batch {i+1}")
            all_predictions.append(predictions.cpu().numpy())
            all_labels.append(labels.squeeze(0).cpu().numpy())

    # Check if any predictions were collected
    if len(all_predictions) == 0 or len(all_labels) == 0:
        print("No predictions or labels were collected. Exiting evaluation.")
        return {}

    # Concatenate predictions and labels
    all_predictions = np.concatenate(all_predictions)
    all_labels = np.concatenate(all_labels)

    # Calculate metrics
    metrics = {}
    if task == 'classification':
        metrics['accuracy'] = accuracy_score(all_labels, all_predictions)
        metrics['f1_score'] = f1_score(all_labels, all_predictions, average='weighted')
        try:
            metrics['roc_auc'] = roc_auc_score(all_labels, all_predictions, multi_class='ovr')
        except ValueError:
            print("ROC AUC calculation failed: Probably due to single-class predictions.")
    elif task == 'regression':
        metrics['mean_squared_error'] = mean_squared_error(all_labels, all_predictions)
        metrics['mean_absolute_error'] = mean_absolute_error(all_labels, all_predictions)

    return metrics
