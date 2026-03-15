# src/network.py
from src.layer import ReversibleLayer

class ReversibleDeepNetwork:
    """
    A Deep Neural Network made of stacked Reversible Layers.
    Manages the forward propagation and strict reverse-order uncomputation.
    """
    def __init__(self, layer_sizes: list):
        # layer_sizes is a list of how many neurons are in each layer (e.g., [4, 2])
        self.layers = [ReversibleLayer(size) for size in layer_sizes]

    def execute(self, input_vector: list, network_weights: list) -> tuple:
        """
        Pushes data through multiple layers. 
        network_weights contains a weight matrix for each layer.
        """
        current_input = input_vector
        network_state = []
        
        # Forward Pass: Layer 1 -> Layer 2 -> Layer N
        for i, layer in enumerate(self.layers):
            layer_weights = network_weights[i]
            
            # Execute the layer
            layer_results = layer.execute(current_input, layer_weights)
            network_state.append(layer_results)
            
            # The output of this layer becomes the input for the next layer
            # We extract just the 'Sum' bit (index 2 of the math state) to pass forward
            current_input = [res[1][2] for res in layer_results]
            
        # Returns the final network output, and the massive accumulated garbage state
        return current_input, network_state

    def uncompute(self, network_state: list) -> list:
        """
        Walks backward through the entire network (Layer N -> Layer 1)
        to restore absolute zero-heat equilibrium.
        """
        uncomputed_network = []
        
        # We MUST uncompute in reverse order
        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]
            layer_state = network_state[i]
            
            clean_state = layer.uncompute(layer_state)
            # Insert at the beginning so the final list matches the original layer order
            uncomputed_network.insert(0, clean_state)
            
        return uncomputed_network