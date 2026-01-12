import networkx as nx
import matplotlib.pyplot as plt
from ECSKG import ECSKGbase,applyTemporalRelations
from readCSV import read_csv
from temporalGNN import temporalGNN

# Function to draw the KG
def draw_kg_(G, node_colors):
    pos = nx.spring_layout(G, seed=42)
    nx.draw(G, pos, with_labels=False, node_size=800, font_weight="bold", arrows=True, node_color=node_colors)

    # Add node labels with attributes
    node_labels = {}
    for node, data in G.nodes(data=True):
        if data.get('type') == 'Event':
            label = f"{node}\n"
            label += f"ID: {data.get('event_id', '')}\n"
            label += f"Date: {data.get('event_date', '')}\n"
            label += f"Source: {data.get('event_source', '')}"
        else:
            label = node
            if 'attributes' in data:
                attributes_str = ", ".join(data['attributes'])
                label += f"\nAttributes: {attributes_str}"
        
        node_labels[node] = label

    nx.draw_networkx_labels(G, pos, labels=node_labels, font_color='black', font_size=8)

    # Add edge labels
    edge_labels = {(u, v): G[u][v].get('relation', '') for u, v in G.edges()}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)

    plt.title("Event-Centric Knowledge Graph")
    plt.show(block=True)

import matplotlib.pyplot as plt
import networkx as nx

def draw_kg(G, node_color_map):
    # Set figure size
    plt.figure(figsize=(10, 7))
    
    # Set layout for better visualization
    pos = nx.spring_layout(G)
    
    # Draw the graph with node labels and colors
    nx.draw(G, pos, with_labels=True, node_color=node_color_map, 
            node_size=500, font_size=8, font_color='black', 
            font_weight='bold', edge_color='gray')

    # Draw edge labels (relation between nodes)
    edge_labels = nx.get_edge_attributes(G, 'relation')  # Assuming 'label' is the key for edge labels
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='black',font_size=8, rotate=False)

    # Display the plot
    plt.show(block=True)

# Main execution
if __name__ == "__main__":
    #read excel file
    file_path = 'D:\\PHD\\CNNdataset\\cnn_dailymail\\DummyModel\\train.csv'
    text_data,title = read_csv(file_path)
    
    # Extract triples, add those to G and return
    allTriples,G, node_color_map = ECSKGbase(text_data,title)

    # Save the graph to a file
    filename = 'D:\\PHD\\Implementations\\ECS-KG\\ECS-KG.graphml'
    nx.write_graphml(G, filename)
    print(f"Graph saved to {filename}")

    #Apply temporal relationships to the graph
    #G_temp = applyTemporalRelations(text_data,G)
    G_temp_transR = applyTemporalRelations(text_data,G)

    #Train Temporal GNN
    #temporalGNN(G_temp)
    #temporalGNN(G_temp_transR)
    
    # Draw the ECSKG
    draw_kg(G,node_color_map)

    ############### Apply TransE & Variations for KGC (Embedding-Based Models for KGC) ###############
    #from transE import mainTransE
    #updated_G = mainTransE(G)

    #from transH import mainTransH
    #updated_G = mainTransH(G)

    #from transR import mainTransR (best performing one)
    #updated_kg=mainTransR(G)

    #from transD import mainTransD
    #updated_kg=mainTransD(G)

    ############### Apply word2vec embeddings to the KG ###############
    import copy
    #from w2v_embedding import mainw2v
    #from glove_embedding import mainGlove
    #from linkPrediction_w2v_glove import mainExecutionLinkPrediction
    #from mergeSimilarNodes_w2v_glove import mainExecutionMergingNodes

    #from BERT_embedding import mainBERT
    #from glove_embedding import mainGlove
    #G_w2v = copy.deepcopy(G)  # Create an exact deep copy of the graph
    #G_w2v_embd = mainw2v(G_w2v)
    #Apply link prediction using node embeddings
    #print("Link prediction results: w2v")
    #mainExecutionLinkPrediction(G_w2v_embd)
    #Apply Entity resoultion & merging using node embeddings
    #print("Entity resoultion & merging results: w2v")
    #mainExecutionMergingNodes(G_w2v_embd)

    ############### Apply Glove embeddings to the KG ###############
    #from glove_embedding import mainGlove
    #from linkPrediction_w2v_glove import mainExecutionLinkPrediction
    #from mergeSimilarNodes_w2v_glove import mainExecutionMergingNodes
    #G_glove = copy.deepcopy(G)  # Create an exact deep copy of the graph
    #G_glove_embd = mainGlove(G_glove)
    #Apply link prediction using node embeddings
    #print("Link prediction results: Glove")
    #mainExecutionLinkPrediction(G_glove_embd)

    #Apply Entity resoultion & merging using node embeddings
    #print("Entity resoultion & merging results: Glove")
    #mainExecutionMergingNodes(G_glove_embd)

    ############### Apply BERT embeddings to the KG ###############
    from BERT_embedding import mainBERT
    from link_merge_bert import mainExecutionBERT
    G_bert = copy.deepcopy(G)  # Create an exact deep copy of the graph
    G_bert_embd = mainBERT(G_bert)

    #Apply link prediction and ntity resoultion & merging using node embeddings
    print("Link prediction & merging results: BERT")
    G_bert_embd_final = mainExecutionBERT(G_bert_embd) #using a reduced version of BERT model