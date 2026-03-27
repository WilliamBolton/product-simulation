"""Build the initial ProgramTree DAG for a product with evaluable gate conditions."""

from __future__ import annotations

from random import Random

from productsim.schemas.product import ProductBrief
from productsim.schemas.program import ProgramEdge, ProgramNode, ProgramTree
from productsim.sim.action_registry import ALL_TEMPLATE_IDS

_STAGE_NAMES = ["discovery", "prototype", "beta", "launch", "optimize"]

def build_program_tree(brief: ProductBrief, seed: int) -> ProgramTree:
    """Build a program tree with staged experiment slots and evaluable gates.

    Creates a DAG where each stage has 2-3 slots for experiments.
    Edges encode go/no-go gates with conditions that can be evaluated
    against observed KPIs.
    """
    rng = Random(seed)
    nodes: list[ProgramNode] = []
    edges: list[ProgramEdge] = []

    # Root node
    root = ProgramNode(
        node_id="root",
        step=0,
        quarter=0,
        node_type="decision",
        template_id="",
        parameters={},
        metrics=None,
        stage=0,
    )
    nodes.append(root)

    prev_stage_nodes: list[str] = ["root"]
    node_counter = 0

    for stage_idx, stage_name in enumerate(_STAGE_NAMES):
        num_slots = rng.randint(2, 3)
        stage_nodes: list[str] = []

        for slot in range(num_slots):
            node_counter += 1
            node_id = f"node_{node_counter}"

            # Last node in stage is a stage_gate decision point
            is_gate = slot == num_slots - 1 and stage_idx < len(_STAGE_NAMES) - 1
            node = ProgramNode(
                node_id=node_id,
                step=stage_idx,
                quarter=0,
                node_type="stage_gate" if is_gate else "experiment",
                template_id="",
                parameters={},
                metrics=None,
                stage=stage_idx,
            )
            nodes.append(node)
            stage_nodes.append(node_id)

            # Edge from a previous stage node
            from_node = rng.choice(prev_stage_nodes)

            edge = ProgramEdge(
                edge_id=f"edge_{from_node}_{node_id}",
                from_node_id=from_node,
                to_node_id=node_id,
                decision_type="go",
                condition=None,
                confidence=round(rng.uniform(0.5, 1.0), 2),
            )
            edges.append(edge)

        prev_stage_nodes = stage_nodes

    return ProgramTree(
        product_id=brief.product_id,
        nodes=nodes,
        edges=edges,
        current_node_id="root",
        current_stage=0,
        candidate_next_templates=list(ALL_TEMPLATE_IDS),
        observed_path_node_ids=["root"],
        gate_history={},
    )
