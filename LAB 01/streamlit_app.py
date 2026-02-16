import streamlit as st
import pandas as pd
import sys
import os

# Add parent directory to path to import neural_network
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neural_network import NeuralNetwork


def generate_network_svg(nn, layer_outputs=None):
    """
    Generate an SVG visualization of the neural network.
    
    Args:
        nn: NeuralNetwork instance
        layer_outputs: List of layer outputs to display (optional)
    """
    # SVG dimensions
    width = 800
    height = 600
    margin = 50
    
    # Calculate layer positions
    num_layers = len(nn.layers)
    layer_spacing = (width - 2 * margin) / (num_layers - 1) if num_layers > 1 else 0
    
    # Find max neurons in any layer for vertical spacing
    max_neurons = max(nn.layers)
    
    svg_parts = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">']
    
    # Add background
    svg_parts.append(f'<rect width="{width}" height="{height}" fill="#f0f2f6"/>')
    
    # Store neuron positions for drawing connections
    neuron_positions = []
    
    # Draw connections first (so they appear behind neurons)
    for layer_idx in range(num_layers - 1):
        current_layer_size = nn.layers[layer_idx]
        next_layer_size = nn.layers[layer_idx + 1]
        
        x1 = margin + layer_idx * layer_spacing
        x2 = margin + (layer_idx + 1) * layer_spacing
        
        for i in range(current_layer_size):
            y1 = margin + (height - 2 * margin) * (i + 0.5) / current_layer_size
            
            for j in range(next_layer_size):
                y2 = margin + (height - 2 * margin) * (j + 0.5) / next_layer_size
                
                # Get weight value for color coding
                weight = nn.weights[layer_idx][i][j]
                
                # Color based on weight (positive = blue, negative = red)
                if weight > 0:
                    color = f'rgba(0, 100, 255, {min(abs(weight), 1) * 0.3})'
                else:
                    color = f'rgba(255, 0, 0, {min(abs(weight), 1) * 0.3})'
                
                stroke_width = min(abs(weight) * 2, 3)
                
                svg_parts.append(
                    f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                    f'stroke="{color}" stroke-width="{stroke_width}"/>'
                )
    
    # Draw neurons
    for layer_idx, layer_size in enumerate(nn.layers):
        x = margin + layer_idx * layer_spacing
        layer_positions = []
        
        for neuron_idx in range(layer_size):
            y = margin + (height - 2 * margin) * (neuron_idx + 0.5) / layer_size
            layer_positions.append((x, y))
            
            # Determine neuron color based on activation
            if layer_outputs and layer_idx < len(layer_outputs):
                activation = layer_outputs[layer_idx][neuron_idx]
                # Color based on activation value
                if activation > 0:
                    intensity = min(abs(activation) * 255, 255)
                    fill_color = f'rgb(100, {int(200 - intensity * 0.5)}, 100)'
                else:
                    fill_color = 'rgb(200, 200, 200)'
            else:
                fill_color = 'rgb(200, 200, 200)'
            
            # Draw neuron circle
            svg_parts.append(
                f'<circle cx="{x}" cy="{y}" r="15" '
                f'fill="{fill_color}" stroke="#333" stroke-width="2"/>'
            )
            
            # Add activation value text if available
            if layer_outputs and layer_idx < len(layer_outputs):
                value = layer_outputs[layer_idx][neuron_idx]
                svg_parts.append(
                    f'<text x="{x}" y="{y + 5}" text-anchor="middle" '
                    f'font-size="10" fill="#000" font-weight="bold">'
                    f'{value:.2f}</text>'
                )
        
        neuron_positions.append(layer_positions)
        
        # Add layer labels
        label_y = height - margin + 30
        if layer_idx == 0:
            label = "Input"
        elif layer_idx == num_layers - 1:
            label = "Output"
        else:
            label = f"Hidden {layer_idx}"
        
        svg_parts.append(
            f'<text x="{x}" y="{label_y}" text-anchor="middle" '
            f'font-size="14" fill="#333" font-weight="bold">{label}</text>'
        )
        svg_parts.append(
            f'<text x="{x}" y="{label_y + 18}" text-anchor="middle" '
            f'font-size="12" fill="#666">({layer_size})</text>'
        )
    
    svg_parts.append('</svg>')
    return ''.join(svg_parts)


def create_svg_icon(icon_type, size=20):
    """Generate SVG icons to replace emojis."""
    icons = {
        'brain': f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M12 2C8.5 2 6 4.5 6 8c0 1.5.5 2.5 1 3.5-.5.5-1 1.5-1 2.5 0 2 1.5 3.5 3.5 3.5.5 0 1-.1 1.5-.3.5 1.2 1.7 2.3 3 2.3s2.5-1.1 3-2.3c.5.2 1 .3 1.5.3 2 0 3.5-1.5 3.5-3.5 0-1-.5-2-1-2.5.5-1 1-2 1-3.5 0-3.5-2.5-6-6-6z" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        'settings': f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><circle cx="12" cy="12" r="3" stroke="currentColor" stroke-width="2"/><path d="M12 2v4m0 12v4M4.22 4.22l2.83 2.83m9.9 9.9l2.83 2.83M2 12h4m12 0h4M4.22 19.78l2.83-2.83m9.9-9.9l2.83-2.83" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
        'play': f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M5 3l14 9-14 9V3z" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" fill="currentColor"/></svg>',
        'chart': f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M3 3v18h18" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><path d="M7 16l4-4 3 3 5-7" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        'palette': f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M12 2C6.5 2 2 6.5 2 12s4.5 10 10 10c.9 0 2-.8 2-2 0-.5-.2-1-.5-1.3-.3-.4-.5-.8-.5-1.2 0-.8.7-1.5 1.5-1.5H16c3.3 0 6-2.7 6-6 0-4.9-4.5-8-10-8z" stroke="currentColor" stroke-width="2"/><circle cx="7" cy="9" r="1.5" fill="currentColor"/><circle cx="11" cy="7" r="1.5" fill="currentColor"/><circle cx="15" cy="9" r="1.5" fill="currentColor"/></svg>',
        'edit': f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        'target': f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><circle cx="12" cy="12" r="10" stroke="currentColor" stroke-width="2"/><circle cx="12" cy="12" r="6" stroke="currentColor" stroke-width="2"/><circle cx="12" cy="12" r="2" fill="currentColor"/></svg>',
        'arrow': f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M5 12h14M12 5l7 7-7 7" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    }
    return icons.get(icon_type, '')


def main():
    st.set_page_config(page_title="Neural Network Designer", layout="wide")
    
    # Title
    st.markdown("""
        <h1>Neural Network Designer</h1>
    """, unsafe_allow_html=True)
    st.markdown("Design and test your own neural network from scratch!")
    
    # Sidebar for network configuration
    st.sidebar.header("Network Configuration")
    
    # Initialize session state
    if 'nn' not in st.session_state:
        st.session_state.nn = None
    if 'network_created' not in st.session_state:
        st.session_state.network_created = False
    
    # Network architecture inputs
    input_size = st.sidebar.number_input(
        "Input Neurons",
        min_value=1,
        max_value=20,
        value=3,
        help="Number of input neurons"
    )
    
    num_hidden_layers = st.sidebar.number_input(
        "Number of Hidden Layers",
        min_value=0,
        max_value=10,
        value=2,
        help="Number of hidden layers"
    )
    
    hidden_layers = []
    for i in range(num_hidden_layers):
        neurons = st.sidebar.number_input(
            f"Hidden Layer {i+1} Neurons",
            min_value=1,
            max_value=20,
            value=4,
            key=f"hidden_{i}"
        )
        hidden_layers.append(neurons)
    
    output_size = st.sidebar.number_input(
        "Output Neurons",
        min_value=1,
        max_value=20,
        value=2,
        help="Number of output neurons"
    )
    
    activation = st.sidebar.selectbox(
        "Activation Function",
        options=['sigmoid', 'tanh', 'relu'],
        help="Activation function for all layers"
    )
    
    # Create/Recreate network button
    if st.sidebar.button("Create Network", type="primary"):
        st.session_state.nn = NeuralNetwork(
            input_size=input_size,
            hidden_layers=hidden_layers,
            output_size=output_size,
            activation=activation
        )
        st.session_state.network_created = True
        st.success("Network created successfully!")
    
    # Main content area
    if st.session_state.network_created and st.session_state.nn:
        nn = st.session_state.nn
        
        # Tabs for different functionalities
        tab1, tab2, tab3, tab4 = st.tabs([
            "Network Info",
            "Edit Weights",
            "Forward Pass",
            "Visualization"
        ])
        
        # Tab 1: Network Information
        with tab1:
            st.header("Network Architecture")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Input Neurons", nn.input_size)
            with col2:
                st.metric("Hidden Layers", len(nn.hidden_layers))
            with col3:
                st.metric("Output Neurons", nn.output_size)
            with col4:
                st.metric("Activation", nn.activation_name)
            
            st.subheader("Layer Structure")
            for i, size in enumerate(nn.layers):
                if i == 0:
                    st.write(f"**Layer {i} (Input):** {size} neurons")
                elif i == len(nn.layers) - 1:
                    st.write(f"**Layer {i} (Output):** {size} neurons")
                else:
                    st.write(f"**Layer {i} (Hidden):** {size} neurons")
            
            st.subheader("Weights and Biases Summary")
            for i in range(len(nn.weights)):
                with st.expander(f"Layer {i} → Layer {i+1} Weights"):
                    st.write(f"**Shape:** {nn.layers[i]} × {nn.layers[i+1]}")
                    
                    # Display weights in a structured format
                    for j in range(nn.layers[i]):
                        weights_str = ", ".join([f"{w:.4f}" for w in nn.weights[i][j]])
                        st.write(f"Neuron {j}: [{weights_str}]")
                    
                    st.write(f"**Biases:** {[round(b, 4) for b in nn.biases[i]]}")
        
        # Tab 2: Edit Weights
        with tab2:
            st.header("Edit Weights and Biases")
            
            layer_to_edit = st.selectbox(
                "Select Layer to Edit",
                options=[f"Layer {i} → Layer {i+1}" for i in range(len(nn.weights))],
                key="layer_select"
            )
            
            layer_idx = int(layer_to_edit.split()[1])
            
            st.subheader(f"Editing {layer_to_edit}")
            st.write(f"Shape: {nn.layers[layer_idx]} × {nn.layers[layer_idx + 1]}")
            
            # Edit weights
            st.write("**Weights:**")
            new_weights = []
            
            for i in range(nn.layers[layer_idx]):
                st.write(f"*From Neuron {i}:*")
                neuron_weights = []
                cols = st.columns(min(nn.layers[layer_idx + 1], 5))
                
                for j in range(nn.layers[layer_idx + 1]):
                    col_idx = j % 5
                    with cols[col_idx]:
                        weight = st.number_input(
                            f"→ N{j}",
                            value=float(nn.weights[layer_idx][i][j]),
                            format="%.4f",
                            key=f"w_{layer_idx}_{i}_{j}",
                            step=0.1
                        )
                        neuron_weights.append(weight)
                
                new_weights.append(neuron_weights)
            
            # Edit biases
            st.write("**Biases:**")
            new_biases = []
            cols = st.columns(min(nn.layers[layer_idx + 1], 5))
            
            for j in range(nn.layers[layer_idx + 1]):
                col_idx = j % 5
                with cols[col_idx]:
                    bias = st.number_input(
                        f"Bias {j}",
                        value=float(nn.biases[layer_idx][j]),
                        format="%.4f",
                        key=f"b_{layer_idx}_{j}",
                        step=0.1
                    )
                    new_biases.append(bias)
            
            # Update button
            col1, col2 = st.columns([1, 4])
            with col1:
                if st.button("Update Weights", type="primary"):
                    nn.set_weights(layer_idx, new_weights)
                    nn.set_biases(layer_idx, new_biases)
                    st.success("Weights and biases updated!")
            
            with col2:
                if st.button("Randomize Layer"):
                    import random
                    import math
                    limit = math.sqrt(6 / (nn.layers[layer_idx] + nn.layers[layer_idx + 1]))
                    
                    random_weights = [
                        [random.uniform(-limit, limit) for _ in range(nn.layers[layer_idx + 1])]
                        for _ in range(nn.layers[layer_idx])
                    ]
                    random_biases = [random.uniform(-limit, limit) for _ in range(nn.layers[layer_idx + 1])]
                    
                    nn.set_weights(layer_idx, random_weights)
                    nn.set_biases(layer_idx, random_biases)
                    st.rerun()
        
        # Tab 3: Forward Pass
        with tab3:
            st.header("Forward Pass")
            
            st.write(f"Enter {nn.input_size} input values:")
            
            # Input fields
            cols = st.columns(min(nn.input_size, 5))
            inputs = []
            
            for i in range(nn.input_size):
                col_idx = i % 5
                with cols[col_idx]:
                    val = st.number_input(
                        f"Input {i}",
                        value=0.0,
                        format="%.4f",
                        key=f"input_{i}",
                        step=0.1
                    )
                    inputs.append(val)
            
            if st.button("Run Forward Pass", type="primary"):
                try:
                    output = nn.forward(inputs)
                    
                    st.success("Forward pass completed!")
                    
                    # Display results
                    st.subheader("Results")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Input:**")
                        st.code([round(x, 4) for x in inputs])
                    
                    with col2:
                        st.write("**Output:**")
                        st.code([round(x, 4) for x in output])
                    
                    # Show layer-by-layer activations
                    st.subheader("Layer-by-Layer Activations")
                    
                    for i, layer_output in enumerate(nn.layer_outputs):
                        if i == 0:
                            layer_name = "Input Layer"
                        elif i == len(nn.layer_outputs) - 1:
                            layer_name = "Output Layer"
                        else:
                            layer_name = f"Hidden Layer {i}"
                        
                        with st.expander(f"{layer_name} - {len(layer_output)} neurons"):
                            formatted_output = [round(x, 4) for x in layer_output]
                            st.write(formatted_output)
                            
                            # Visualization of activations
                            svg_bars = ['<svg width="400" height="30" xmlns="http://www.w3.org/2000/svg">']
                            bar_width = 400 / len(layer_output)
                            
                            for idx, val in enumerate(layer_output):
                                # Normalize value for visualization (0-1 range for sigmoid/tanh scaled)
                                if nn.activation_name == 'sigmoid':
                                    normalized = val  # Already 0-1
                                elif nn.activation_name == 'tanh':
                                    normalized = (val + 1) / 2  # Scale -1,1 to 0,1
                                else:  # relu
                                    normalized = min(val / 2, 1)  # Cap at 1
                                
                                color_intensity = int(normalized * 255)
                                color = f'rgb({255 - color_intensity}, {color_intensity}, 100)'
                                
                                svg_bars.append(
                                    f'<rect x="{idx * bar_width}" y="0" width="{bar_width - 2}" '
                                    f'height="30" fill="{color}" stroke="#333" stroke-width="1"/>'
                                )
                            
                            svg_bars.append('</svg>')
                            st.markdown(''.join(svg_bars), unsafe_allow_html=True)
                    
                    # Store outputs in session state for visualization
                    st.session_state.last_outputs = nn.layer_outputs
                    
                except Exception as e:
                    st.error(f"Error during forward pass: {str(e)}")
        
        # Tab 4: Visualization
        with tab4:
            st.header("Network Visualization")
            
            # Generate and display SVG
            if hasattr(st.session_state, 'last_outputs'):
                svg_code = generate_network_svg(nn, st.session_state.last_outputs)
                st.markdown("**Network with last forward pass results:**")
            else:
                svg_code = generate_network_svg(nn)
                st.markdown("**Network structure (run forward pass to see activations):**")
            
            st.markdown(svg_code, unsafe_allow_html=True)
            
            st.markdown("---")
            st.markdown("""
            **Legend:**
            - <span style="color: #0064ff;">●</span> Blue connections: Positive weights
            - <span style="color: #ff0000;">●</span> Red connections: Negative weights
            - Line thickness represents weight magnitude
            - Circle color intensity shows activation value (after forward pass)
            - Numbers inside circles show activation values
            """, unsafe_allow_html=True)
            
            # Display weights outside the visualization
            st.markdown("---")
            st.subheader("Network Weights and Biases")
            
            for i in range(len(nn.weights)):
                st.markdown(f"**Layer {i} → Layer {i+1}**")
                st.write(f"Shape: {nn.layers[i]} × {nn.layers[i+1]}")
                
                # Create a dataframe for better weight visualization
                # Transpose weights so each column represents a neuron in the next layer
                weights_data = {}
                for j in range(nn.layers[i+1]):
                    col_name = f"→ Neuron {j}"
                    weights_data[col_name] = [nn.weights[i][k][j] for k in range(nn.layers[i])]
                
                df = pd.DataFrame(weights_data, index=[f"From N{k}" for k in range(nn.layers[i])])
                
                # Display as a styled dataframe
                st.dataframe(
                    df.style.format("{:.4f}").background_gradient(cmap='RdBu', axis=None, vmin=-1, vmax=1),
                    use_container_width=True
                )
                
                # Display biases
                st.write(f"**Biases:** {[round(b, 4) for b in nn.biases[i]]}")
                st.markdown("")  # Add spacing
    
    else:
        st.markdown(f"""
        <div style="padding: 20px; background-color: #e7f3ff; border-left: 5px solid #2196F3; border-radius: 5px; margin-bottom: 20px;">
            <p style="display: flex; align-items: center; gap: 10px; margin: 0;">
                {create_svg_icon('arrow', 24)}
                <strong>Configure your network in the sidebar and click 'Create Network' to get started!</strong>
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        ## Features:
        
        <div style="display: flex; align-items: start; gap: 10px; margin: 10px 0;">
            {create_svg_icon('settings', 20)}
            <div><strong>Configurable Architecture:</strong> Set input neurons, hidden layers, and output neurons</div>
        </div>
        
        <div style="display: flex; align-items: start; gap: 10px; margin: 10px 0;">
            {create_svg_icon('target', 20)}
            <div><strong>Activation Functions:</strong> Choose from Sigmoid, Tanh, or ReLU</div>
        </div>
        
        <div style="display: flex; align-items: start; gap: 10px; margin: 10px 0;">
            {create_svg_icon('edit', 20)}
            <div><strong>Edit Weights:</strong> Manually adjust weights and biases for any layer</div>
        </div>
        
        <div style="display: flex; align-items: start; gap: 10px; margin: 10px 0;">
            {create_svg_icon('play', 20)}
            <div><strong>Forward Pass:</strong> Test your network with custom inputs</div>
        </div>
        
        <div style="display: flex; align-items: start; gap: 10px; margin: 10px 0;">
            {create_svg_icon('chart', 20)}
            <div><strong>Visualization:</strong> See your network structure and activations in real-time</div>
        </div>
        
        <div style="display: flex; align-items: start; gap: 10px; margin: 10px 0;">
            {create_svg_icon('palette', 20)}
            <div><strong>SVG Graphics:</strong> All visualizations rendered as scalable vector graphics</div>
        </div>
        
        ### Getting Started:
        1. Configure the network architecture in the sidebar
        2. Select an activation function
        3. Click "Create Network"
        4. Explore the different tabs to view, edit, and test your network
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
