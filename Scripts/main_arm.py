import networkx as nx

def load_graphml_model(graphml_path):
    # Load the graph from the specified GraphML file
    G = nx.read_graphml(graphml_path)
    
    print(f"Graph loaded from {graphml_path}")
    return G

# Main execution
if __name__ == "__main__":
    # Example usage
    graphml_path = 'D:\\PHD\\Implementations\\ECS-KG\\ECS-KG.graphml'
    G = load_graphml_model(graphml_path)

    # Print information about the loaded graph (optional)
    print(nx.info(G))
