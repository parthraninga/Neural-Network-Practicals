import random
import math


class NeuralNetwork:
    """
    A neural network implementation from scratch without external libraries.
    Supports configurable architecture, activation functions, and weight management.
    """
    
    def __init__(self, input_size, hidden_layers, output_size, activation='sigmoid'): #If i call this without providing the activation function, it will default to 'sigmoid'. This allows for flexibility while still providing a sensible default behavior.
        """
        Initialize the neural network.
        
        Args:
            input_size (int): Number of input neurons
            hidden_layers (list): List of integers, each representing neurons in that hidden layer
            output_size (int): Number of output neurons
            activation (str): Activation function ('sigmoid', 'tanh', 'relu')
        """
        self.input_size = input_size #I will need to so self.input_size = input_size to store the input size as an instance variable. This allows me to reference it later when performing forward propagation or when validating input dimensions.
        self.hidden_layers = hidden_layers
        self.output_size = output_size
        self.activation_name = activation
        
        # Build network architecture
        self.layers = [input_size] + hidden_layers + [output_size]
        
        # Initialize weights and biases randomly
        self.weights = []
        self.biases = []
        
        for i in range(len(self.layers) - 1):
            # Xavier/He initialization for better gradient flow
            limit = math.sqrt(6 / (self.layers[i] + self.layers[i + 1])) 
            
            # Create weight matrix: rows = current layer, cols = next layer
            layer_weights = []
            for j in range(self.layers[i]):
                neuron_weights = [random.uniform(-limit, limit) for _ in range(self.layers[i + 1])]
                layer_weights.append(neuron_weights)
            
            self.weights.append(layer_weights)
            
            # Initialize biases for next layer
            layer_biases = [random.uniform(-limit, limit) for _ in range(self.layers[i + 1])]
            self.biases.append(layer_biases)
    
    def set_weights(self, layer_idx, weights):
        """
        Manually set weights for a specific layer.
        
        Args:
            layer_idx (int): Index of the layer (0 = input to first hidden layer)
            weights (list): 2D list of weights [neuron_from][neuron_to]
        """
        if layer_idx < 0 or layer_idx >= len(self.weights):
            raise ValueError(f"Layer index {layer_idx} out of range. Valid range: 0-{len(self.weights)-1}")
        
        expected_shape = (self.layers[layer_idx], self.layers[layer_idx + 1])
        if len(weights) != expected_shape[0]:
            raise ValueError(f"Expected {expected_shape[0]} neurons in source layer, got {len(weights)}")
        
        for i, neuron_weights in enumerate(weights):
            if len(neuron_weights) != expected_shape[1]:
                raise ValueError(f"Expected {expected_shape[1]} weights for neuron {i}, got {len(neuron_weights)}")
        
        self.weights[layer_idx] = [list(w) for w in weights]
    
    def set_biases(self, layer_idx, biases):
        """
        Manually set biases for a specific layer.
        
        Args:
            layer_idx (int): Index of the layer
            biases (list): List of bias values
        """
        if layer_idx < 0 or layer_idx >= len(self.biases):
            raise ValueError(f"Layer index {layer_idx} out of range. Valid range: 0-{len(self.biases)-1}")
        
        if len(biases) != self.layers[layer_idx + 1]:
            raise ValueError(f"Expected {self.layers[layer_idx + 1]} biases, got {len(biases)}")
        
        self.biases[layer_idx] = list(biases)
    
    def get_weights(self, layer_idx):
        """Get weights for a specific layer."""
        return self.weights[layer_idx]
    
    def get_biases(self, layer_idx):
        """Get biases for a specific layer."""
        return self.biases[layer_idx]
    
    def sigmoid(self, x):
        """Sigmoid activation function."""
        return 1 / (1 + math.exp(-max(min(x, 500), -500)))  # Clamp to avoid overflow For example , math.exp(-1000) is effectively 0, and math.exp(1000) is effectively infinity, which can cause overflow errors. By clamping x to a reasonable range, we can prevent these issues while still maintaining the behavior of the sigmoid function."""
    
    def tanh(self, x):
        """Hyperbolic tangent activation function."""
        return math.tanh(x) 
    
    def relu(self, x):
        """ReLU activation function."""
        return max(0, x)
    
    def activate(self, x):
        """Apply the configured activation function."""
        if self.activation_name == 'sigmoid':
            return self.sigmoid(x)
        elif self.activation_name == 'tanh':
            return self.tanh(x)
        elif self.activation_name == 'relu':
            return self.relu(x)
        else:
            raise ValueError(f"Unknown activation function: {self.activation_name}")
    
    def forward(self, inputs):
        """
        Perform forward propagation through the network.
        
        Args:
            inputs (list): Input values (must match input_size)
            
        Returns:
            list: Output values from the network
        """
        if len(inputs) != self.input_size:
            raise ValueError(f"Expected {self.input_size} inputs, got {len(inputs)}")
        
        # Current layer activations
        activations = list(inputs)
        
        # Store activations for each layer (useful for debugging)
        self.layer_outputs = [activations]
        
        # Forward pass through each layer
        for layer_idx in range(len(self.weights)):
            next_activations = []
            
            # Compute activation for each neuron in next layer
            for neuron_idx in range(len(self.biases[layer_idx])):
                # Weighted sum
                weighted_sum = self.biases[layer_idx][neuron_idx]
                
                for prev_neuron_idx in range(len(activations)):
                    weighted_sum += activations[prev_neuron_idx] * self.weights[layer_idx][prev_neuron_idx][neuron_idx]
                
                # Apply activation function
                activation = self.activate(weighted_sum)
                next_activations.append(activation)
            
            activations = next_activations
            self.layer_outputs.append(activations)
        
        return activations
    
    def print_network_info(self):
        """Print network architecture information."""
        print("=" * 60)
        print("NEURAL NETWORK ARCHITECTURE")
        print("=" * 60)
        print(f"Input Layer: {self.input_size} neurons")
        
        for i, size in enumerate(self.hidden_layers):
            print(f"Hidden Layer {i+1}: {size} neurons")
        
        print(f"Output Layer: {self.output_size} neurons")
        print(f"Activation Function: {self.activation_name}")
        print(f"Total Layers: {len(self.layers)}")
        print("=" * 60)
    
    def print_weights(self):
        """Print all weights and biases."""
        print("\n" + "=" * 60)
        print("NETWORK WEIGHTS AND BIASES")
        print("=" * 60)
        
        for i in range(len(self.weights)):
            print(f"\nLayer {i} -> Layer {i+1}:")
            print(f"  Shape: {self.layers[i]} x {self.layers[i+1]}")
            print(f"  Weights:")
            
            for j, neuron_weights in enumerate(self.weights[i]):
                print(f"    Neuron {j}: {[round(w, 4) for w in neuron_weights]}")
            
            print(f"  Biases: {[round(b, 4) for b in self.biases[i]]}")
        
        print("=" * 60)


def main():
    """Example usage of the neural network."""
    
    # Example 1: Simple XOR-like network
    print("\n### EXAMPLE 1: XOR Network ###")
    nn1 = NeuralNetwork(
        input_size=2,
        hidden_layers=[4],
        output_size=1,
        activation='sigmoid'
    )
    
    nn1.print_network_info()
    
    # Test forward pass
    test_inputs = [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ]
    
    print("\nForward Pass Results:")
    for inputs in test_inputs:
        output = nn1.forward(inputs)
        print(f"  Input: {inputs} -> Output: {[round(o, 4) for o in output]}")
    
    # Example 2: Multi-layer network with custom weights
    print("\n\n### EXAMPLE 2: Custom Weights Network ###")
    nn2 = NeuralNetwork(
        input_size=3,
        hidden_layers=[4, 3],
        output_size=2,
        activation='relu'
    )
    
    nn2.print_network_info()
    
    # Set custom weights for first layer (3 input neurons -> 4 hidden neurons)
    custom_weights_layer0 = [
        [0.5, -0.3, 0.2, 0.1],   # Weights from input neuron 0
        [0.4, 0.2, -0.1, 0.3],   # Weights from input neuron 1
        [-0.2, 0.5, 0.3, -0.4]   # Weights from input neuron 2
    ]
    nn2.set_weights(0, custom_weights_layer0)
    
    # Set custom biases for first hidden layer
    custom_biases_layer0 = [0.1, -0.1, 0.0, 0.2]
    nn2.set_biases(0, custom_biases_layer0)
    
    print("\nWeights after customization (first layer only):")
    print(f"Layer 0 weights: {nn2.get_weights(0)}")
    print(f"Layer 0 biases: {nn2.get_biases(0)}")
    
    # Forward pass
    test_input = [1.0, 0.5, -0.3]
    output = nn2.forward(test_input)
    print(f"\nForward Pass:")
    print(f"  Input: {test_input}")
    print(f"  Output: {[round(o, 4) for o in output]}")
    
    # Example 3: Deep network
    print("\n\n### EXAMPLE 3: Deep Network ###")
    nn3 = NeuralNetwork(
        input_size=5,
        hidden_layers=[8, 6, 4],
        output_size=3,
        activation='tanh'
    )
    
    nn3.print_network_info()
    
    test_input = [0.1, 0.2, 0.3, 0.4, 0.5]
    output = nn3.forward(test_input)
    print(f"\nForward Pass:")
    print(f"  Input: {test_input}")
    print(f"  Output: {[round(o, 4) for o in output]}")
    print(f"\nLayer-by-layer activations:")
    for i, layer_output in enumerate(nn3.layer_outputs):
        print(f"  Layer {i}: {[round(o, 4) for o in layer_output]}")


if __name__ == "__main__":
    main()
