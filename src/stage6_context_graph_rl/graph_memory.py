from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional


@dataclass
class PieceNode:
    piece_id: int
    placed: bool = False
    confidence: float = 0.0
    region_context: Optional[str] = None


@dataclass
class CandidateConnection:
    candidate_id: int
    piece_a: int
    piece_b: int
    segment_a: int
    segment_b: int
    rotation: float
    dx: float
    dy: float

    boundary_score: float
    colour_score: float
    texture_score: float
    context_score: float
    geometry_score: float

    final_score: float = 0.0
    uncertainty: float = 0.0


@dataclass
class GraphEdge:
    piece_a: int
    piece_b: int
    segment_a: int
    segment_b: int
    rotation: float
    dx: float
    dy: float
    confidence: float
    status: str = "tentative"   # tentative / confirmed / rejected


class GraphMemory:
    def __init__(self, num_pieces: int):
        self.num_pieces = num_pieces
        self.nodes: Dict[int, PieceNode] = {
            i: PieceNode(piece_id=i) for i in range(num_pieces)
        }
        self.edges: List[GraphEdge] = []
        self.rejected_candidates: set = set()

    def reset(self):
        for node in self.nodes.values():
            node.placed = False
            node.confidence = 0.0
            node.region_context = None

        self.edges = []
        self.rejected_candidates = set()

    def is_duplicate_edge(self, candidate: CandidateConnection) -> bool:
        for edge in self.edges:
            same_forward = (
                edge.piece_a == candidate.piece_a and
                edge.piece_b == candidate.piece_b
            )
            same_backward = (
                edge.piece_a == candidate.piece_b and
                edge.piece_b == candidate.piece_a
            )
            if same_forward or same_backward:
                return True
        return False

    def boundary_already_used(self, piece_id: int, segment_id: int) -> bool:
        """
        For explicit boundary segments, prevent reusing the same segment.

        For simulated irregular cut pieces, segment_id=-1 means:
        no explicit segment tracking is being used yet.
        In that case, do not block additional edges for the same piece.
        """
        if segment_id < 0:
            return False

        for edge in self.edges:
            if edge.status == "rejected":
                continue
            if edge.piece_a == piece_id and edge.segment_a == segment_id:
                return True
            if edge.piece_b == piece_id and edge.segment_b == segment_id:
                return True
        return False

    def is_physically_valid(self, candidate: CandidateConnection) -> bool:
        if candidate.piece_a == candidate.piece_b:
            return False

        if candidate.candidate_id in self.rejected_candidates:
            return False

        if self.is_duplicate_edge(candidate):
            return False

        if self.boundary_already_used(candidate.piece_a, candidate.segment_a):
            return False

        if self.boundary_already_used(candidate.piece_b, candidate.segment_b):
            return False

        return True

    def add_tentative_edge(self, candidate: CandidateConnection):
        edge = GraphEdge(
            piece_a=candidate.piece_a,
            piece_b=candidate.piece_b,
            segment_a=candidate.segment_a,
            segment_b=candidate.segment_b,
            rotation=candidate.rotation,
            dx=candidate.dx,
            dy=candidate.dy,
            confidence=candidate.final_score,
            status="tentative"
        )

        self.edges.append(edge)

        self.nodes[candidate.piece_a].placed = True
        self.nodes[candidate.piece_b].placed = True

        self.nodes[candidate.piece_a].confidence = max(
            self.nodes[candidate.piece_a].confidence,
            candidate.final_score
        )
        self.nodes[candidate.piece_b].confidence = max(
            self.nodes[candidate.piece_b].confidence,
            candidate.final_score
        )

    def reject_candidate(self, candidate: CandidateConnection):
        self.rejected_candidates.add(candidate.candidate_id)

    def confirm_high_confidence_edges(self, threshold: float = 0.80):
        for edge in self.edges:
            if edge.status == "tentative" and edge.confidence >= threshold:
                edge.status = "confirmed"

    def graph_features(self) -> List[float]:
        num_edges = len([e for e in self.edges if e.status != "rejected"])
        num_confirmed = len([e for e in self.edges if e.status == "confirmed"])
        num_tentative = len([e for e in self.edges if e.status == "tentative"])
        num_placed = len([n for n in self.nodes.values() if n.placed])

        if num_edges > 0:
            avg_conf = sum(e.confidence for e in self.edges if e.status != "rejected") / num_edges
        else:
            avg_conf = 0.0

        return [
            num_placed / max(self.num_pieces, 1),
            num_edges / max(self.num_pieces - 1, 1),
            num_confirmed / max(num_edges, 1),
            num_tentative / max(num_edges, 1),
            avg_conf
        ]
    def degree(self, piece_id: int) -> int:
        count = 0

        for edge in self.edges:
            if edge.status == "rejected":
                continue

            if edge.piece_a == piece_id or edge.piece_b == piece_id:
                count += 1

        return count


    def connected_components(self):
        parent = {pid: pid for pid in self.nodes.keys()}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra = find(a)
            rb = find(b)

            if ra != rb:
                parent[rb] = ra

        for edge in self.edges:
            if edge.status == "rejected":
                continue

            union(edge.piece_a, edge.piece_b)

        components = {}

        for pid in self.nodes.keys():
            root = find(pid)
            components.setdefault(root, []).append(pid)

        return list(components.values())


    def same_component(self, piece_a: int, piece_b: int) -> bool:
        components = self.connected_components()

        for comp in components:
            if piece_a in comp and piece_b in comp:
                return True

        return False
    def summary(self):
        print("Graph summary")
        print(f"Pieces: {self.num_pieces}")
        print(f"Placed: {sum(n.placed for n in self.nodes.values())}")
        print(f"Edges: {len(self.edges)}")
        for edge in self.edges:
            print(
                f"  {edge.piece_a} -- {edge.piece_b} "
                f"seg({edge.segment_a},{edge.segment_b}) "
                f"conf={edge.confidence:.2f} "
                f"status={edge.status}"
            )

