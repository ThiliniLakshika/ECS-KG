from torch_geometric_temporal.signal import StaticGraphTemporalSignal
from torch_geometric_temporal.nn.recurrent import TGN

# Example temporal edge list (start_node, end_node, timestamp)
temporal_edges = [(0, 1, 1), (1, 2, 2), (2, 3, 3)]

# Example node features (for each timestamp)
node_features = [x_feature_at_t1, x_feature_at_t2, x_feature_at_t3]

# Example temporal edge features (optional)
edge_features = [edge_feature_at_t1, edge_feature_at_t2, edge_feature_at_t3]

# Create dataset
dataset = StaticGraphTemporalSignal(edge_indices=temporal_edges, features=node_features)

# Model setup and training
model = TGN(in_channels=num_features, out_channels=num_classes)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Example training loop
for batch in dataset:
    optimizer.zero_grad()
    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.time)
    loss = loss_fn(out, labels)
    loss.backward()
    optimizer.step()
