from torch_geometric.data import Batch

class NodeDataLoaderCollator:
    def __call__(self, data_list):
        # Get the first item's full graph data
        x = data_list[0].x
        edge_index = data_list[0].edge_index
        y = data_list[0].y
        
        # Standard batch collation
        batch = Batch.from_data_list(data_list)
        
        # Add the full graph data just once
        batch.x = x
        batch.edge_index = edge_index
        batch.y = y
        
        return batch