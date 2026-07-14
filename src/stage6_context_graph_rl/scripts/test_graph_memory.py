import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.graph_memory import GraphMemory, CandidateConnection


graph = GraphMemory(num_pieces=5)

candidate = CandidateConnection(
    candidate_id=0,
    piece_a=0,
    piece_b=1,
    segment_a=2,
    segment_b=5,
    rotation=90.0,
    dx=12.0,
    dy=-4.0,
    boundary_score=0.85,
    colour_score=0.75,
    texture_score=0.70,
    context_score=0.60,
    geometry_score=0.90,
    final_score=0.80,
    uncertainty=0.10
)

print("Is valid?", graph.is_physically_valid(candidate))

graph.add_tentative_edge(candidate)
graph.confirm_high_confidence_edges(threshold=0.75)
graph.summary()

print("Graph features:", graph.graph_features())

print("Duplicate valid?", graph.is_physically_valid(candidate))