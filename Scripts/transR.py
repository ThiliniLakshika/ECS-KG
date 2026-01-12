import math
import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn.kge import KGEModel
from extractions import convert_kg_to_triples
import torch.optim as optim
import networkx as nx

class TransR(KGEModel):
    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        hidden_channels: int,
        margin: float = 1.0,
        p_norm: float = 1.0,
        sparse: bool = False,
    ):
        super().__init__(num_nodes, num_relations, hidden_channels, sparse)
        self.p_norm = p_norm
        self.margin = margin
        self.rel_proj = torch.nn.Embedding(num_relations, hidden_channels * hidden_channels)
        self.reset_parameters()

    def reset_parameters(self):
        bound = 6. / math.sqrt(self.hidden_channels)
        torch.nn.init.uniform_(self.node_emb.weight, -bound, bound)
        torch.nn.init.uniform_(self.rel_emb.weight, -bound, bound)
        torch.nn.init.uniform_(self.rel_proj.weight, -bound, bound)
        F.normalize(self.rel_emb.weight.data, p=self.p_norm, dim=-1, out=self.rel_emb.weight.data)

    def forward(
        self,
        head_index: Tensor,
        rel_type: Tensor,
        tail_index: Tensor,
    ) -> Tensor:
        head = self.node_emb(head_index)
        rel = self.rel_emb(rel_type)
        tail = self.node_emb(tail_index)
        
        # Project entity embeddings using relation-specific matrices
        proj = self.rel_proj(rel_type).view(-1, self.hidden_channels, self.hidden_channels)
        head_proj = torch.bmm(head.unsqueeze(1), proj).squeeze(1)
        tail_proj = torch.bmm(tail.unsqueeze(1), proj).squeeze(1)

        head_proj = F.normalize(head_proj, p=self.p_norm, dim=-1)
        tail_proj = F.normalize(tail_proj, p=self.p_norm, dim=-1)

        return -((head_proj + rel) - tail_proj).norm(p=self.p_norm, dim=-1)

    def loss(
        self,
        head_index: Tensor,
        rel_type: Tensor,
        tail_index: Tensor,
    ) -> Tensor:
        pos_score = self(head_index, rel_type, tail_index)
        neg_head, neg_rel, neg_tail = self.random_sample(head_index, rel_type, tail_index, head_index.size(0))
        neg_score = self(neg_head, neg_rel, neg_tail)
        return F.margin_ranking_loss(
            pos_score,
            neg_score,
            target=torch.ones_like(pos_score),
            margin=self.margin,
        )

    def random_sample(self, head_index: Tensor, rel_type: Tensor, tail_index: Tensor, num_samples: int = 1):
        num_entities = self.node_emb.weight.size(0)
        neg_head = torch.randint(0, num_entities, (num_samples,), device=head_index.device)
        neg_tail = torch.randint(0, num_entities, (num_samples,), device=head_index.device)
        return neg_head, rel_type, neg_tail

def prepare_kg_data(triples):
    entity_set = set()
    relation_set = set()
    
    for head, relation, tail in triples:
        entity_set.add(head)
        entity_set.add(tail)
        relation_set.add(relation)
    
    entity_list = sorted(list(entity_set))
    relation_list = sorted(list(relation_set))
    
    entity_to_index = {entity: idx for idx, entity in enumerate(entity_list)}
    relation_to_index = {relation: idx for idx, relation in enumerate(relation_list)}
    
    head_indices = torch.tensor([entity_to_index[head] for head, _, _ in triples], dtype=torch.long)
    relation_indices = torch.tensor([relation_to_index[relation] for _, relation, _ in triples], dtype=torch.long)
    tail_indices = torch.tensor([entity_to_index[tail] for _, _, tail in triples], dtype=torch.long)
    
    return entity_list, relation_list, entity_to_index, relation_to_index, head_indices, relation_indices, tail_indices

def evaluate_model(model, head_indices, relation_indices, tail_indices, k_values=[1, 3, 5, 10]):
    model.eval()
    with torch.no_grad():
        num_entities = model.node_emb.weight.size(0)
        ranks = []
        reciprocal_ranks = []
        hits_at_k = {k: 0 for k in k_values}
        precision_at_k = {k: [] for k in k_values}
        recall_at_k = {k: [] for k in k_values}
        
        for i in range(len(head_indices)):
            head = head_indices[i]
            rel = relation_indices[i]
            tail = tail_indices[i]

            # Generate scores for all possible tails
            heads = head.repeat(num_entities)
            rels = rel.repeat(num_entities)
            tails = torch.arange(num_entities, device=head.device)

            scores = model(heads, rels, tails)
            _, indices = torch.sort(scores, descending=True)
            
            # Rank of the correct tail
            rank = (indices == tail).nonzero(as_tuple=False).item() + 1
            ranks.append(rank)
            reciprocal_ranks.append(1.0 / rank)

            for k in k_values:
                if rank <= k:
                    hits_at_k[k] += 1
                correct_predictions = (indices[:k] == tail).sum().item()
                precision = correct_predictions / k
                recall = correct_predictions / 1  # There's only one correct tail
                precision_at_k[k].append(precision)
                recall_at_k[k].append(recall)

        ranks = torch.tensor(ranks, dtype=torch.float)
        mean_rank = torch.mean(ranks).item()
        mean_reciprocal_rank = torch.mean(torch.tensor(reciprocal_ranks, dtype=torch.float)).item()
        
        for k in k_values:
            hits_at_k[k] /= len(head_indices)
            precision_at_k[k] = torch.mean(torch.tensor(precision_at_k[k], dtype=torch.float)).item()
            recall_at_k[k] = torch.mean(torch.tensor(recall_at_k[k], dtype=torch.float)).item()
        
        print(f'Mean Rank: {mean_rank}')
        print(f'MRR: {mean_reciprocal_rank}')
        for k in k_values:
            print(f'Hit@{k}: {hits_at_k[k]}')
            print(f'Precision@{k}: {precision_at_k[k]}')
            print(f'Recall@{k}: {recall_at_k[k]}')

        return mean_rank, mean_reciprocal_rank, hits_at_k, precision_at_k, recall_at_k

def predict_and_add_new_relations(model, triples, entity_to_index, relation_to_index, top_k=5):
    model.eval()
    with torch.no_grad():
        num_entities = model.node_emb.weight.size(0)
        new_triples = set(triples)
        
        for head, relation, tail in triples:
            head_idx = entity_to_index[head]
            rel_idx = relation_to_index[relation]
            
            heads = torch.tensor([head_idx] * num_entities, dtype=torch.long)
            rels = torch.tensor([rel_idx] * num_entities, dtype=torch.long)
            tails = torch.arange(num_entities, dtype=torch.long)

            scores = model(heads, rels, tails)
            _, indices = torch.sort(scores, descending=True)
            
            top_k_indices = indices[:top_k]
            for idx in top_k_indices:
                new_tail = list(entity_to_index.keys())[list(entity_to_index.values()).index(idx.item())]
                new_triple = (head, relation, new_tail)
                if new_triple not in new_triples:
                    new_triples.add(new_triple)
        
        return list(new_triples)

def convert_triples_to_graph(triples):
    G = nx.DiGraph()
    for head, relation, tail in triples:
        G.add_edge(head, tail, relation=relation)
    return G

def mainTransR(G):
    triples = convert_kg_to_triples(G)
    entity_list, relation_list, entity_to_index, relation_to_index, head_indices, relation_indices, tail_indices = prepare_kg_data(triples)
   
    # Initialize the model
    num_nodes = len(entity_list)
    num_relations = len(relation_list)
    hidden_channels = 100

    model = TransR(num_nodes=num_nodes, num_relations=num_relations, hidden_channels=hidden_channels)

    # Define optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    num_epochs = 10  # Number of epochs
    for epoch in range(num_epochs):
        model.train()
        
        optimizer.zero_grad()
        
        # Compute loss
        loss = model.loss(head_indices, relation_indices, tail_indices)
        
        # Backward pass and optimization
        loss.backward()
        optimizer.step()
        
        print(f'Epoch {epoch+1}/{num_epochs}, Loss: {loss.item()}')
    
    # Predict new relations and add them to the KG
    updated_triples = predict_and_add_new_relations(model, triples, entity_to_index, relation_to_index, top_k=5)

    # Convert the updated triples back to a graph
    updated_G = convert_triples_to_graph(updated_triples)
    
    # Evaluate the model
    mean_rank, mean_reciprocal_rank, hits_at_k, precision_at_k, recall_at_k = evaluate_model(model, head_indices, relation_indices, tail_indices)
    
    return updated_G

# Function to convert a networkx graph to triples
def convert_kg_to_triples(G):
    triples = []
    for u, v, data in G.edges(data=True):
        triples.append((u, data['relation'], v))
    return triples

