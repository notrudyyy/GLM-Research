from typing import Dict, List, Any, Optional
import uuid
import networkx as nx
import torch
from torch_geometric.data import Data
from dataclasses import dataclass, field

# Define simple dataclasses for specs
@dataclass
class NodeSpec:
    id: str
    name: str
    architecture: str
    cleanliness: str
    disabled_access: bool
    has_rail: bool
    music: str
    size: str
    x: float
    y: float
    # Allow extra fields if needed during generation
    properties: Dict[str, Any] = field(default_factory=dict)

    # Make hashable based on ID for use in sets/dicts
    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        if isinstance(other, NodeSpec):
            return self.id == other.id
        return False

    # Helper to access properties easily
    def __getitem__(self, key):
         # Check standard fields first, then properties dict
        if hasattr(self, key):
            return getattr(self, key)
        elif key in self.properties:
             return self.properties[key]
        else:
             raise KeyError(f"Key '{key}' not found in NodeSpec")

@dataclass
class EdgeSpec:
    station1: str # Node ID
    station2: str # Node ID
    line_id: str
    line_name: str
    line_color: str
    line_stroke: str
    properties: Dict[str, Any] = field(default_factory=dict) # For any extra original properties

    def __getitem__(self, key):
        if hasattr(self, key):
            return getattr(self, key)
        elif key in self.properties:
             return self.properties[key]
        else:
             raise KeyError(f"Key '{key}' not found in EdgeSpec")

@dataclass
class LineSpec:
    id: str
    name: str
    color: str
    stroke: str
    built: str
    has_aircon: bool
    properties: Dict[str, Any] = field(default_factory=dict) # For any extra original properties

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        if isinstance(other, LineSpec):
            return self.id == other.id
        return False

    def __getitem__(self, key):
        if hasattr(self, key):
            return getattr(self, key)
        elif key in self.properties:
             return self.properties[key]
        else:
             raise KeyError(f"Key '{key}' not found in LineSpec")


@dataclass
class QuestionSpec:
    english: str
    functional: Dict[str, Any] # Keep the stripped functional representation
    type_id: int
    type_string: str
    group: Optional[str]

    def __repr__(self):
        return self.english


class GraphSpec:
    """Holds the graph data and provides conversion to PyG format."""
    def __init__(self, nodes: Dict[str, NodeSpec], edges: List[EdgeSpec], lines: Dict[str, LineSpec]):
        self.id: str = str(uuid.uuid4())
        self.nodes: Dict[str, NodeSpec] = nodes # Map node_id -> NodeSpec
        self.edges: List[EdgeSpec] = edges
        self.lines: Dict[str, LineSpec] = lines # Map line_id -> LineSpec
        self._gnx: Optional[nx.Graph] = None # Lazy generation of networkx graph

    @property
    def gnx(self) -> nx.Graph:
        """Lazy generator for the NetworkX graph instance."""
        if self._gnx is None:
            self._gnx = nx.Graph()
            for node_id, node_spec in self.nodes.items():
                # Store the full NodeSpec object as attribute
                self._gnx.add_node(node_id, data=node_spec)
            for edge_spec in self.edges:
                 # Store the full EdgeSpec object as attribute
                self._gnx.add_edge(edge_spec.station1, edge_spec.station2, data=edge_spec)
        return self._gnx

    def get_feature_mappers(self) -> Dict[str, Dict[str, int]]:
        """Creates mappings from categorical features to integers."""
        mappers = {
            "node": {},
            "edge": {},
            "line": {}, # Although line props are on edges, useful to map globally
        }
        # Collect all unique values for each categorical feature
        node_cats = {"architecture": set(), "cleanliness": set(), "music": set(), "size": set()}
        edge_cats = {"line_color": set(), "line_stroke": set()} # Edge attributes directly from EdgeSpec
        line_cats = {"color": set(), "stroke": set(), "built": set()} # Attributes from LineSpec

        for node in self.nodes.values():
            for key in node_cats:
                node_cats[key].add(node[key])

        for edge in self.edges:
             for key in edge_cats:
                 edge_cats[key].add(edge[key])

        for line in self.lines.values():
             for key in line_cats:
                 if key in ["color", "stroke"]: # Handle potential overlap with edge_cats if needed
                     edge_cats[f"line_{key}"].add(line[key])
                 line_cats[key].add(line[key])


        # Create integer mappings
        for key, values in node_cats.items():
            mappers["node"][key] = {val: i for i, val in enumerate(sorted(list(values)))}
        for key, values in edge_cats.items():
             # Use prefix to avoid clashes if needed, e.g. edge_line_color
            mappers["edge"][key] = {val: i for i, val in enumerate(sorted(list(values)))}
        for key, values in line_cats.items():
            mappers["line"][key] = {val: i for i, val in enumerate(sorted(list(values)))}

        return mappers

    def to_pyg_data(self, feature_mappers: Dict[str, Dict[str, Dict[str, int]]]) -> Data:
        """
        Converts the GraphSpec to a torch_geometric.data.Data object.

        Args:
            feature_mappers: Precomputed mappings for categorical features.
                             Structure: {'node': {'prop': {val: idx, ...}},
                                         'edge': {'prop': {val: idx, ...}},
                                         'line': {'prop': {val: idx, ...}}}

        Returns:
            A PyG Data object.
        """
        if not self.nodes:
            return Data() # Return empty data if graph has no nodes

        node_list = list(self.nodes.values())
        node_id_to_idx = {node.id: i for i, node in enumerate(node_list)}
        num_nodes = len(node_list)

        # --- Node Features (x) ---
        node_features = []
        # Define the order of features consistently
        node_feature_order = [
            'x', 'y', 'disabled_access', 'has_rail', # Numerical/Boolean first
            'architecture', 'cleanliness', 'music', 'size' # Categorical
        ]
        for node in node_list:
            features = []
            # Numerical / Boolean
            features.append(node.x)
            features.append(node.y)
            features.append(float(node.disabled_access)) # Convert bool to float
            features.append(float(node.has_rail))       # Convert bool to float
            # Categorical (using mappers) - Use one-hot encoding
            for key in ['architecture', 'cleanliness', 'music', 'size']:
                mapping = feature_mappers['node'][key]
                one_hot = torch.zeros(len(mapping), dtype=torch.float)
                if node[key] in mapping:
                    one_hot[mapping[node[key]]] = 1.0
                features.extend(one_hot.tolist()) # Flatten one-hot vector
            node_features.append(features)

        x = torch.tensor(node_features, dtype=torch.float)

        # --- Edge Index (edge_index) ---
        source_nodes = []
        target_nodes = []
        edge_attrs = []
         # Define the order of edge features consistently
        edge_feature_order = [
             'line_color', 'line_stroke', # From EdgeSpec
             # Add features from the corresponding LineSpec
             'has_aircon', 'built'
         ]

        for edge in self.edges:
            u_idx = node_id_to_idx.get(edge.station1)
            v_idx = node_id_to_idx.get(edge.station2)

            if u_idx is not None and v_idx is not None:
                # Add edge in both directions for undirected graph
                source_nodes.extend([u_idx, v_idx])
                target_nodes.extend([v_idx, u_idx])

                # --- Edge Features (edge_attr) ---
                line = self.lines.get(edge.line_id)
                features = []
                # Categorical from EdgeSpec (one-hot)
                for key in ['line_color', 'line_stroke']:
                    mapping = feature_mappers['edge'][key]
                    one_hot = torch.zeros(len(mapping), dtype=torch.float)
                    if edge[key] in mapping:
                        one_hot[mapping[edge[key]]] = 1.0
                    features.extend(one_hot.tolist())

                # Features from LineSpec (if line exists)
                if line:
                    # Boolean
                    features.append(float(line.has_aircon))
                     # Categorical (one-hot)
                    key = 'built'
                    mapping = feature_mappers['line'][key]
                    one_hot = torch.zeros(len(mapping), dtype=torch.float)
                    if line[key] in mapping:
                         one_hot[mapping[line[key]]] = 1.0
                    features.extend(one_hot.tolist())
                else:
                    # Handle case where line is missing (append zeros for consistency)
                    features.append(0.0) # has_aircon
                    key = 'built'
                    mapping = feature_mappers['line'][key]
                    features.extend([0.0] * len(mapping)) # built one-hot

                # Add features for both edge directions
                edge_attrs.append(features)
                edge_attrs.append(features) # Same features for reverse edge

        edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long)
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float) if edge_attrs else torch.empty((0, 0), dtype=torch.float) # Handle no edges case

        # Ensure edge_attr shape matches number of edges
        if edge_attr.nelement() > 0 and edge_attr.shape[0] != edge_index.shape[1]:
             raise ValueError(f"Shape mismatch: edge_attr ({edge_attr.shape}) vs edge_index ({edge_index.shape})")
        elif edge_attr.nelement() == 0 and edge_index.shape[1] != 0 :
             raise ValueError(f"Shape mismatch: edge_attr ({edge_attr.shape}) vs edge_index ({edge_index.shape})")

        # Store original IDs and potentially other metadata
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        data.graph_id = self.id
        data.node_ids = list(node_id_to_idx.keys()) # Store original node IDs
        # Add mappers or feature names for interpretability?
        # data.node_feature_names = node_feature_order
        # data.edge_feature_names = edge_feature_order

        # Placeholders for questions and answers to be added later
        # data.questions = []
        # data.answers = []
        # data.question_types = []
        # data.question_funcs = [] # Store functional program string if needed

        return data

# We don't need DocumentSpec anymore, as data is combined in generate.py
# class DocumentSpec(Strippable): ... (REMOVE)