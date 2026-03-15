# src/layer.py
from src.neuron import ReversibleNeuron

class ReversibleLayer:
    """
    A layer consisting of multiple Reversible Neurons.
    It routes an input vector and a weight matrix to the individual neurons.
    """
    def __init__(self, num_neurons: int):
        self.num_neurons = num_neurons

    def execute(self, inputs: list, weights: list) -> list:
        layer_results = []
        for i in range(self.num_neurons):
            # We pack the specific inputs and weights for each individual neuron
            # Assuming 2 inputs and 2 weights per neuron for this PoC
            neuron_data = (inputs[0], weights[i][0], inputs[1], weights[i][1])
            
            # Execute the Reversible Neuron
            result = ReversibleNeuron.execute(*neuron_data)
            layer_results.append(result)
        
        return layer_results

    def uncompute(self, layer_results: list) -> list:
        """
        Walks backward through every neuron in the layer to restore thermodynamics.
        """
        uncomputed_layer = []
        for result in layer_results:
            inputs, math_state = result
            # Uncompute the individual neuron
            clean_state = ReversibleNeuron.uncompute(inputs, math_state)
            uncomputed_layer.append(clean_state)
        
        return uncomputed_layer