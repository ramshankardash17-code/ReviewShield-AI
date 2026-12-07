"""NetworkX relationship graph construction and structural metrics."""

from typing import Any, Dict, List

import networkx as nx
from networkx.algorithms import community as nx_community


def build_review_network(
    reviews: List[Dict[str, Any]],
    similarity_edges: List[Dict[str, Any]],
    max_reviews: int = 120,
    graph_mode: str = "full_entity",
) -> Dict[str, Any]:
    """
    Build a NetworkX graph from stored records only:
    - 'full_entity': Reviewers -> Reviews -> Products + SIMILAR_TO edges
    - 'category_similarity': Categories <- Reviews + SIMILAR_TO edges (never fabricates reviewer_id/product_id)
    """
    G = nx.Graph()
    subset = reviews[:max_reviews]
    included_review_ids = {r["id"] for r in subset}

    for r in subset:
        rev_node = f"review:{r['id']}"
        G.add_node(
            rev_node,
            node_type="review",
            label=r.get("external_review_id") or f"REV-{r['id']}",
            risk_score=float(r.get("risk_score", 0.0)),
            prediction=r.get("prediction", "Likely Genuine"),
            original_label=r.get("original_label"),
            rating=float(r.get("rating", 0.0)),
            category=r.get("category", "General"),
            snippet=(r.get("review_text") or "")[:110],
        )

        if graph_mode == "full_entity" and r.get("product_id") is not None:
            prod_node = f"product:{r['product_id']}"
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
        else:
            cat_name = str(r.get("category") or "General")
            cat_node = f"category:{cat_name}"
            G.add_node(
                cat_node,
                node_type="category",
                label=cat_name,
                category=cat_name,
            )
            G.add_edge(rev_node, cat_node, relationship="IN_CATEGORY", weight=1.0)

    for edge in similarity_edges:
        src_id = edge["review_id"]
        tgt_id = edge["similar_review_id"]
        if src_id in included_review_ids and tgt_id in included_review_ids and src_id != tgt_id:
            G.add_edge(
                f"review:{src_id}",
                f"review:{tgt_id}",
                relationship="SIMILAR_TO",
                weight=float(edge["similarity_score"]),
                method=edge.get("method", "tfidf_cosine"),
            )

    if G.number_of_nodes() == 0:
        return {
            "graph_mode": graph_mode,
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
                "original_label": attrs.get("original_label"),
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
        "graph_mode": graph_mode,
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
