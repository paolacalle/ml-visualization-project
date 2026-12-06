from collections import defaultdict


class ArgumentGraph:
    """A class representing an argument graph extracted from a text."""

    def __init__(self, extraction: dict):

        self.nodes = extraction["nodes"]

        self.edges = extraction["edges"]

        self.node_lookup = {
            node["local_id"]: node
            for node in self.nodes
        }
        
    def find_nodes(
        self,
        source: str,
        role: str,
    ) -> list[str]:

        return sorted(
            node["local_id"]
            for node in self.nodes
            if (
                node["source"] == source
                and role in node["roles"]
            )
        )
        
    def count_nodes(
        self,
        source: str,
        role: str,
    ) -> int:

        return len(
            self.find_nodes(
                source=source,
                role=role,
            )
        )
        
    def find_edges(
        self,
        source: str,
        target: str,
        relationships: list[str],
        target_role: str | None = None,
    ) -> list[dict]:

        allowed_relationships = set(relationships)

        matches = []

        for edge in self.edges:

            source_node = self.node_lookup[
                edge["source"]
            ]

            target_node = self.node_lookup[
                edge["target"]
            ]

            if source_node["source"] != source:
                continue

            if target_node["source"] != target:
                continue

            if edge["type"] not in allowed_relationships:
                continue

            if (
                target_role is not None
                and target_role not in target_node["roles"]
            ):
                continue

            matches.append(edge.copy())

        return matches
        
    def edge_exists(
        self,
        source: str,
        target: str,
        relationships: list[str],
        target_role: str | None = None,
    ) -> int:

        matches = self.find_edges(
            source=source,
            target=target,
            relationships=relationships,
            target_role=target_role,
        )

        return int(bool(matches))
    
    def find_support_chain(
        self,
        source: str = "reply",
        relationships: list[str] | None = None,
        minimum_edges: int = 2,
    ) -> list[dict]:

        if minimum_edges < 1:
            raise ValueError(
                "minimum_edges must be positive."
            )

        if relationships is None:
            relationships = ["supports"]

        allowed_relationships = set(relationships)

        adjacency = defaultdict(list)

        for edge in self.edges:

            source_id = edge["source"]
            target_id = edge["target"]

            source_node = self.node_lookup[source_id]
            target_node = self.node_lookup[target_id]

            if source_node["source"] != source:
                continue

            if target_node["source"] != source:
                continue

            if edge["type"] not in allowed_relationships:
                continue

            adjacency[source_id].append(edge)

        # Ensure reproducible traversal order
        for edges in adjacency.values():

            edges.sort(
                key=lambda edge: (
                    edge["target"],
                    edge["type"],
                )
            )

        def dfs(
            current: str,
            visited: set[str],
            path: list[dict],
        ) -> list[dict] | None:

            if len(path) >= minimum_edges:
                return path

            for edge in adjacency.get(current, []):

                neighbor = edge["target"]

                if neighbor in visited:
                    continue

                result = dfs(
                    current=neighbor,
                    visited=visited | {neighbor},
                    path=path + [edge],
                )

                if result is not None:
                    return result

            return None

        for node_id in sorted(adjacency):

            result = dfs(
                current=node_id,
                visited={node_id},
                path=[],
            )

            if result is not None:

                return [
                    edge.copy()
                    for edge in result
                ]

        return []
    
    def support_chain_exists(
        self,
        source: str = "reply",
        relationships: list[str] | None = None,
        minimum_edges: int = 2,
    ) -> int:

        chain = self.find_support_chain(
            source=source,
            relationships=relationships,
            minimum_edges=minimum_edges,
        )

        return int(bool(chain))
    
    def compute_with_evidence(
        self,
        computation: dict,
    ) -> dict:

        operation = computation["operation"]

        node_ids = []
        edges = []

        if operation == "count_nodes":

            node_ids = self.find_nodes(
                source=computation["source"],
                role=computation["role"],
            )

            value = len(node_ids)

        elif operation == "edge_exists":

            edges = self.find_edges(
                source=computation["source"],
                target=computation["target"],
                relationships=computation["relationships"],
                target_role=computation.get("target_role"),
            )

            value = int(bool(edges))

        elif operation == "support_chain_exists":

            if computation["simple_path"] is not True:

                raise ValueError(
                    "Only simple support paths are supported."
                )

            edges = self.find_support_chain(
                source=computation["node_source"],
                relationships=computation["relationships"],
                minimum_edges=computation["minimum_edges"],
            )

            value = int(bool(edges))

        else:

            raise ValueError(
                f"Unsupported graph operation: {operation}"
            )

        if edges:

            node_ids = list(
                dict.fromkeys(
                    node_id
                    for edge in edges
                    for node_id in (
                        edge["source"],
                        edge["target"],
                    )
                )
            )

        return {
            "value": value,
            "status": "valid",
            "evidence": {
                "node_ids": node_ids,
                "edges": edges,
            },
        }
    
    def compute(
        self,
        computation: dict,
    ) -> int:

        return self.compute_with_evidence(
            computation
        )["value"]
        
def compute_graph_features(
    extraction: dict,
    configs: dict,
) -> dict[str, int]:

    results = compute_graph_features_with_evidence(
        extraction=extraction,
        configs=configs,
    )

    return {
        name: result["value"]
        for name, result in results.items()
    }


def compute_graph_features_with_evidence(
    extraction: dict,
    configs: dict,
) -> dict[str, dict]:

    graph = ArgumentGraph(extraction)

    feature_definitions = (
        configs["features"]["features"]
    )

    return {
        feature_name: graph.compute_with_evidence(
            definition["computation"]
        )
        for feature_name, definition
        in feature_definitions.items()
        if definition["extraction"] == "graph"
    }