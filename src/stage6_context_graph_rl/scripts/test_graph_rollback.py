import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graph_memory import CandidateConnection, GraphMemory


def make_candidate(candidate_id, piece_a, piece_b, score):
    return CandidateConnection(
        candidate_id=candidate_id,
        piece_a=piece_a,
        piece_b=piece_b,
        segment_a=-1,
        segment_b=-1,
        rotation=0.0,
        dx=0.0,
        dy=0.0,
        boundary_score=score,
        colour_score=score,
        texture_score=score,
        context_score=score,
        geometry_score=score,
        final_score=score,
        uncertainty=1.0 - score,
    )


graph = GraphMemory(num_pieces=4)

first = make_candidate(0, 0, 1, 0.90)
second = make_candidate(1, 1, 2, 0.80)

graph.add_tentative_edge(first)

snapshot = graph.snapshot()

graph.add_tentative_edge(second)

assert len(graph.active_edges()) == 2
assert graph.same_component(0, 2)
assert graph.degree(1) == 2

graph.restore(snapshot)

assert len(graph.active_edges()) == 1
assert graph.same_component(0, 1)
assert not graph.same_component(0, 2)
assert graph.degree(1) == 1
assert graph.degree(2) == 0
assert graph.nodes[2].placed is False

print("Graph snapshot and rollback test passed.")
