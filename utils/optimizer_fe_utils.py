import numpy as np


def iter_element_node_indices(fe):
    elem_nodes = getattr(fe, 'elemNodes')
    elem_counts = getattr(fe, 'elemNodeCounts', None)
    if elem_counts is not None:
        for elem_idx, nodes in enumerate(elem_nodes):
            count = int(elem_counts[elem_idx])
            yield np.asarray(nodes, dtype=int).reshape(-1)[:count]
        return

    for nodes in elem_nodes:
        yield np.asarray(nodes, dtype=int).reshape(-1)


def build_node_to_elem_adjacency(fe):
    num_nodes = fe.nodeXY.shape[0]
    adjacency = [[] for _ in range(num_nodes)]
    for elem_idx, nodes in enumerate(iter_element_node_indices(fe)):
        for node_idx in nodes:
            if 0 <= node_idx < num_nodes:
                adjacency[node_idx].append(elem_idx)
    return adjacency
