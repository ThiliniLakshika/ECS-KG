import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import copy
from transformers import pipeline,BertTokenizer, BertModel
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from preProcessText import preprocess_text,preprocess_text_forEmbedding
from extractions import tripleGenSentences,informationExtraction,extract_triples_final,extract_triples_with_coref_and_spacy
#from plainKG import build_kg_plain
from experiments import compare_kgs,evaluate_kg,node_embedding_similarity,get_text_embedding,get_kg_node_embeddings,calculate_average_similarity,get_kg_node_embeddings_bert,calculate_average_similarity_bert,get_text_embedding_bert
from readCSV import read_csv
from gensim.models import KeyedVectors
from linkPrediction_w2v_glove import mainExecutionLinkPrediction
from mergeSimilarNodes_w2v_glove import mainExecutionMergingNodes
#from kgCompletion_w2v import mainExecutionKGC
from link_merge_bert import mainExecutionBERT
from w2v_embedding import mainw2v
from BERT_embedding import mainBERT
from glove_embedding import mainGlove
#from wiki2v_embedding import mainWiki2vec
#from complEx import mainComplEx
from transE import mainTransE
from transH import mainTransH
from transR import mainTransR
from transD import mainTransD
from GAT import mainGAT


# Function to build the KG
def build_kg_new_edition(text_data):
    G = nx.DiGraph()
    node_color_map = {}

    for idx, text in enumerate(text_data):
        event_id = f"event{idx+1}"
        event_name = f"Event {idx+1}"
        event_date = f"2024-05-{20+idx}"  # Dummy date
        event_source = "CNN"  # Dummy source

        tripleGenSentences(text)
        informationExtraction(text)

        # Add event node with attributes
        G.add_node(event_id, label=event_name, type="Event", event_id=event_id, event_date=event_date, event_source=event_source)
    
        # Add date and source nodes
        #date_node = f"{event_name}_date"
        #source_node = f"{event_name}_source"
        #G.add_node(date_node, label=f"Date: {event_date}", type="Date")
        #G.add_node(source_node, label=f"Source: {event_source}", type="Source")
        
        # Add edges
        #G.add_edge(event_id, date_node, relation="hasDate")
        #G.add_edge(event_id, source_node, relation="hasSource")

        triples, attributes = extract_triples_with_coref_and_spacy(text)

        for subj, verb, obj in triples:
            G.add_edge(subj, obj, relation=verb)

            # Add type='entity' to nodes if not already set
            if 'type' not in G.nodes[subj]:
                G.nodes[subj]['type'] = 'Subj entity'
                G.nodes[subj]['label'] = subj  # Adding label as subject text
            if 'type' not in G.nodes[obj]:
                G.nodes[obj]['type'] = 'Obj entity' 
                G.nodes[obj]['label'] = obj  # Adding label as object text
            
            # Add attributes to nodes
            if subj in attributes:
                G.nodes[subj]['attributes'] = list(set(attributes[subj]))  # Ensuring unique attributes
            if obj in attributes:
                G.nodes[obj]['attributes'] = list(set(attributes[obj]))  # Ensuring unique attributes
        
    # Define node colors based on type
    node_colors_dict = {
        "Subj entity": "yellow",
        "Obj entity": "pink",
        "Event": "red",
        "Date": "blue",
        "Source": "green"
    }

    # Assign colors to nodes that have a 'type' attribute
    node_color_map = [node_colors_dict.get(G.nodes[node].get('type', 'Unknown'), 'grey') for node in G.nodes()]

        # Extract triples from text
        #triples_ = extract_triples(text)
        # Add extracted triples to the graph
        # for subj, verb, obj in triples:
        #     if subj in word2vec_model:
        #         G.add_node(subj, type="Entity", embedding=word2vec_model[subj])
        #     else:
        #         print(f"Entity '{subj}' not found in Word2Vec model vocabulary.")
        #         G.add_node(subj, embedding=default_embedding)

        #     if obj in word2vec_model:
        #         G.add_node(obj, type="Entity", embedding=word2vec_model[obj])
        #     else:
        #         print(f"Entity '{obj}' not found in Word2Vec model vocabulary.")
        #         G.add_node(obj, embedding=default_embedding)

        #     G.add_edge(subj, obj, relationship=verb)
        #     node_colors[obj] = 'green'
        #     node_colors[subj] = 'purple'

        # processed_sentences=preprocess_text_forEmbedding(text)
        # entities_, relationships_ = extract_entities_and_relationships(processed_sentences)
        # Add nodes (entities)
        # for entity in entities_:
        #     #G.add_node(entity, embedding=word2vec_model.wv[entity])
        #     #G.add_node(entity, embedding=model[entity])
        #     if entity in word2vec_model:
        #         G.add_node(entity, embedding=word2vec_model[entity])
        #     else:
        #         print(f"Entity '{entity}' not found in Word2Vec model vocabulary.")
        #         G.add_node(entity, embedding=default_embedding)

        # # Add edges (relationships)
        # G.add_edges_from(relationships_)
        
    return G, node_color_map

# Function to draw the KG
def draw_kg(G, node_colors):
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

### Below functions are related to entity resolution
# Function to save the graph to a file
def save_graph(G, filename):
    nx.write_graphml(G, filename)
    print(f"Graph saved to {filename}")

#### END

# Main execution
if __name__ == "__main__":
    file_path = 'D:\\PHD\\CNNdataset\\cnn_dailymail\\DummyModel\\train.csv'

    text_data = read_csv(file_path)
    G, node_colors = build_kg_new_edition(text_data)
    draw_kg(G,node_colors)

    #Apply TransE for KGC (Embedding-Based Models for KGC)
    #updated_G = mainTransE(G)

    #Apply TransH for KGC (Embedding-Based Models for KGC)
    #updated_G = mainTransH(G)

    #Apply TransR for KGC (Embedding-Based Models for KGC)
    #updated_kg=mainTransR(G)
    #draw_kg(updated_kg,node_colors)

    #Apply TransR for KGC (Embedding-Based Models for KGC)
    #updated_kg=mainTransD(G)
    #draw_kg(updated_kg,node_colors)

    ############### Apply word2vec embeddings to the KG ###############
    G_w2v = copy.deepcopy(G)  # Create an exact deep copy of the graph
    G_w2v_embd = mainw2v(G_w2v)

    #Apply link prediction using node embeddings
    #print("Link prediction results: w2v")
    #mainExecutionLinkPrediction(G_w2v_embd)
    
    #Apply Entity resoultion & merging using node embeddings
    #print("Entity resoultion & merging results: w2v")
    #mainExecutionMergingNodes(G_w2v_embd)

    ############### Apply BERT embeddings to the KG ###############
    G_bert = copy.deepcopy(G)  # Create an exact deep copy of the graph
    G_bert_embd = mainBERT(G_bert)

    #Apply link prediction and ntity resoultion & merging using node embeddings
    print("Link prediction & merging results: BERT")
    G_bert_embd_final = mainExecutionBERT(G_bert_embd) #using a reduced version of BERT model

    #GNN(GAT) on BERT model
    #mainGAT(G_bert_embd_final)

    ############### Apply Glove embeddings to the KG ###############
    G_glove = copy.deepcopy(G)  # Create an exact deep copy of the graph
    G_glove_embd = mainGlove(G_glove)

    #Apply link prediction using node embeddings
    #print("Link prediction results: Glove")
    #mainExecutionLinkPrediction(G_glove_embd)

    #Apply Entity resoultion & merging using node embeddings
    #print("Entity resoultion & merging results: Glove")
    #mainExecutionMergingNodes(G_glove_embd)

    ############### Apply Wikipedia2vec embeddings to the KG ###############
    #G_wiki2vec = copy.deepcopy(G)  # Create an exact deep copy of the graph
    #G_wiki2vec_embd = mainWiki2vec(G_wiki2vec)

    ############### Experiment 1 Structural Similarity
    #similarity_score = compare_kgs(G, G_)
    #print(f"Structural similarity score (Jaccard): {similarity_score}")

    #Experiment 2
    # accuracy, precision, recall, f1 = evaluate_kg(G, G_)
    # print(f"Accuracy: {accuracy}")
    # print(f"Precision: {precision}")
    # print(f"Recall: {recall}")
    # print(f"F1 Score: {f1}")
    
    #Experiment 3- Embedding-Based Evaluation
    #avg_similarity = node_embedding_similarity(G, G_)
    #print(f"Average Embedding Similarity (KG vs Plain KG): {avg_similarity}")
   
   #Experiment 4 (Using w2v)
   # Calculate Average Embedding Similarity Percentage (row text vs KG)
    # text_embedding = get_text_embedding(text_data, word2vec_model)
    # # Assuming G is your graph with node embeddings
    # kg_node_embeddings = get_kg_node_embeddings(G)
    # # Calculate average similarity
    # average_similarity = calculate_average_similarity(kg_node_embeddings, text_embedding)
    # average_similarity_percentage = average_similarity * 100
    # print(f"Average Embedding Similarity Percentage (KG vs Row text): {average_similarity_percentage:.2f}%")

    #Experiment 4 (Using BERT)
   # Calculate Average Embedding Similarity Percentage (row text vs KG)
    # text_embedding = get_text_embedding_bert(text_data, BERT_model,tokenizer)
    # # Assuming G is your graph with node embeddings
    # kg_node_embeddings = get_kg_node_embeddings_bert(G, model=BERT_model, tokenizer=tokenizer, default_embedding=np.zeros(768))

    # # Calculate average similarity
    # average_similarity = calculate_average_similarity_bert(kg_node_embeddings, text_embedding)
    # average_similarity_percentage = average_similarity * 100
    # print(f"Average Embedding Similarity Percentage (KG vs Row text): {average_similarity_percentage:.2f}%")

    #Functional Evaluation
    #Visualization


    # # Extract entities and relationships from KG
    # entities = list(G.nodes)
    # relationships = list(G.edges)

    # from test_GNN import main as main_GNN
    # e,r=main_GNN(entities,relationships,node_colors,model_path,word2vec_model)

    # from test_GAT import main as main_GAT
    # main_GAT(e,r,node_colors,model_path,word2vec_model)

    