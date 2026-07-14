"""
classify_pieces.py - Stage 2: Classify pieces as corner/edge/interior.
Analyses piece mask boundary for straight edges.
No OpenCV needed - pure numpy.
"""
import numpy as np

GRID_SIZE = 8

def detect_straight_edges(mask, threshold=0.80):
    if mask.ndim == 3: mask = mask.mean(axis=2)
    h, w = mask.shape
    binary = (mask > 127).astype(np.float32)
    bw = max(h // 10, 3)
    straight = []
    if binary[:bw, :].mean() > threshold: straight.append(0)   # top
    if binary[:, -bw:].mean() > threshold: straight.append(1)  # right
    if binary[-bw:, :].mean() > threshold: straight.append(2)  # bottom
    if binary[:, :bw].mean() > threshold: straight.append(3)   # left
    return straight

def classify_piece(mask):
    straight = detect_straight_edges(mask)
    if len(straight) >= 2:
        for i in range(len(straight)):
            for j in range(i+1, len(straight)):
                diff = abs(straight[i]-straight[j])
                if diff==1 or diff==3:
                    return "corner", straight
        return "edge", straight
    elif len(straight)==1:
        return "edge", straight
    else:
        return "interior", straight

def get_valid_positions(piece_type, straight_edges, grid_size=GRID_SIZE):
    G = grid_size - 1
    if piece_type == "corner":
        s = set(straight_edges)
        positions = []
        if {0,3} <= s: positions.append((0,0))
        if {0,1} <= s: positions.append((G,0))
        if {2,3} <= s: positions.append((0,G))
        if {2,1} <= s: positions.append((G,G))
        if not positions: positions = [(0,0),(G,0),(0,G),(G,G)]
        return positions
    elif piece_type == "edge":
        positions = []
        if 0 in straight_edges:
            positions += [(x,0) for x in range(grid_size)]
        if 2 in straight_edges:
            positions += [(x,G) for x in range(grid_size)]
        if 3 in straight_edges:
            positions += [(0,y) for y in range(grid_size)]
        if 1 in straight_edges:
            positions += [(G,y) for y in range(grid_size)]
        if not positions:
            for x in range(grid_size):
                positions += [(x,0),(x,G)]
            for y in range(1,G):
                positions += [(0,y),(G,y)]
        return list(set(positions))
    else:
        return [(x,y) for x in range(1,G) for y in range(1,G)]

def classify_all(pieces):
    for p in pieces:
        ptype, edges = classify_piece(p["mask"])
        p["type"] = ptype
        p["straight_edges"] = edges
        p["valid_positions"] = get_valid_positions(ptype, edges)
    corners = [p for p in pieces if p["type"]=="corner"]
    edges = [p for p in pieces if p["type"]=="edge"]
    interior = [p for p in pieces if p["type"]=="interior"]
    print(f"  Classification: {len(corners)} corners, {len(edges)} edges, {len(interior)} interior")
    return pieces

if __name__=="__main__":
    print("Testing classification...")
    m1 = np.ones((64,64),dtype=np.uint8)*255
    m2 = np.ones((64,64),dtype=np.uint8)*255; m2[-10:,:]=0
    m3 = np.zeros((64,64),dtype=np.uint8); m3[8:56,8:56]=255
    for name,m in [("Full square",m1),("Cut bottom",m2),("Blob",m3)]:
        t,e = classify_piece(m)
        vp = get_valid_positions(t,e)
        print(f"  {name}: type={t} edges={e} valid_positions={len(vp)}")
