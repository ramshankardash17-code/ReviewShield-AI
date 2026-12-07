"""NetworkX relationship graph construction and structural metrics."""

from typing import Any, Dict, List

import networkx as nx
from networkx.algorithms import community as nx_community


def build_review_network(
    reviews: List[Dict[str, Any]],
    similarity_edges: List[Dict[str, Any]],
    max_reviews: int = 120,
) -> Dict[str, Any]:
    """
    Build a NetworkX graph connecting Reviewers -> Reviews -> Products,
    plus stored similarity edges between Reviews.
    Every edge corresponds strictly to stored records or stored similarity pairs.
    """
    G = nx.Graph()
    subset = reviews[:max_reviews]
    included_review_ids = {r["id"] for r in subset}

    for r in subset:
        rev_node = f"review:{r['id']}"
        prod_node = f"product:{r['product_id']}"
        G.add_node(
            rev_node,
            node_type="review",
            label=r.get("external_review_id") or f"REV-{r['id']}",
            risk_score=float(r.get("risk_score", 0.0)),
            prediction=r.get("prediction", "Likely Genuine"),
            rating=float(r.get("rating", 0.0)),
            snippet=(r.get("review_text") or "")[:90],
        )
        G.add_node(
            prod_node,
            node_type="product",
            label=r.get("product_name") or f"Product #{r['product_id']}",
            category=r.get("category", "General"),
        )
        G.add_edge(rev_node, prod_node, relationship="BELONGS_TO", weight=1.0)

        if r.get("reviewer_id") is not None:
            rv_node = f"reviewer:{r['reviewer_id']}"
            G.add_node(
                rv_node,
                node_type="reviewer",
                label=r.get("external_reviewer_id") or f"Reviewer #{r['reviewer_id']}",
            )
            G.add_edge(rv_node, rev_node, relationship="POSTED", weight=1.0)

    for edge in similarity_edges:
        src_id = edge["review_id"]
        tgt_id = edge["similar_review_id"]
        if src_id in included_review_ids and tgt_id in included_review_ids:
            G.add_edge(
                f"review:{src_id}",
                f"review:{tgt_id}",
                relationship="SIMILAR_TO",
                weight=float(edge["similarity_score"]),
                method=edge.get("method", "tfidf_cosine"),
            )

    if G.number_of_nodes() == 0:
        return {
            "nodes": [],
            "edges": [],
            "metrics": {
                "node_count": 0,
                "edge_count": 0,
                "connected_components": 0,
                "community_count": 0,
                "similarity_edge_count": 0,
                "top_central_nodes": [],
            },
        }

    centrality = nx.degree_centrality(G)
    components = list(nx.connected_components(G))

    community_map: Dict[str, int] = {}
    community_count = 0
    if G.number_of_edges() > 0 and G.number_of_nodes() >= 3:
        try:
            comms = list(nx_community.greedy_modularity_communities(G))
            community_count = len(comms)
            for idx, comm in enumerate(comms):
                for node_id in comm:
                    community_map[node_id] = idx + 1
        except Exception:
            community_count = len(components)
    else:
        community_count = len(components)

    nodes_out = []
    for node_id, attrs in G.nodes(data=True):
        nodes_out.append(
            {
                "id": node_id,
                "node_type": attrs.get("node_type", "unknown"),
                "label": attrs.get("label", node_id),
                "degree": G.degree(node_id),
                "degree_centrality": round(float(centrality.get(node_id, 0.0)), 4),
                "community_id": community_map.get(node_id, 1),
                "risk_score": attrs.get("risk_score"),
                "prediction": attrs.get("prediction"),
                "snippet": attrs.get("snippet"),
                "category": attrs.get("category"),
            }
        )

    edges_out = []
    sim_edge_count = 0
    for u, v, attrs in G.edges(data=True):
        rel = attrs.get("relationship", "CONNECTED")
        if rel == "SIMILAR_TO":
            sim_edge_count += 1
        edges_out.append(
            {
                "source": u,
                "target": v,
                "relationship": rel,
                "weight": round(float(attrs.get("weight", 1.0)), 4),
                "method": attrs.get("method"),
            }
        )

    top_central = sorted(nodes_out, key=lambda n: n["degree_centrality"], reverse=True)[:8]

    return {
        "nodes": nodes_out,
        "edges": edges_out,
        "metrics": {
            "node_count": G.number_of_nodes(),
            "edge_count": G.number_of_edges(),
            "connected_components": len(components),
            "community_count": community_count,
            "similarity_edge_count": sim_edge_count,
            "top_central_nodes": [
                {
                    "id": n["id"],
                    "label": n["label"],
                    "node_type": n["node_type"],
                    "degree": n["degree"],
                    "degree_centrality": n["degree_centrality"],
                }
                for n in top_central
            ],
        },
    }
