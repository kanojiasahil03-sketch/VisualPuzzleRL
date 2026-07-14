"""
puzzle_env_v2.py - New environment with sharp reward system.
Key changes from v1:
  - Sharp position reward (exact match = 2.0, not gradual)
  - Assembly strategy reward (corners first)
  - Geometric consistency reward
  - Neighbour consistency scaled by count
  - Piece type classification integrated
"""
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
from PIL import Image
import random, sys, os, glob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

PIECE_SIZE = 64
REF_SIZE   = 256
GRID_SIZE  = 8
N_ROT_BINS = 8
N_PLACEMENTS = GRID_SIZE * GRID_SIZE * N_ROT_BINS
MAX_PIECES = 100
EMBED_DIM  = 256

def colour_gradient(img):
    img_f = img.astype(np.float32)/255.0
    h = max(img_f.shape[0]//2,1)
    top = img_f[:h].mean(axis=(0,1))
    bot = img_f[h:].mean(axis=(0,1))
    mean = img_f.mean(axis=(0,1))
    return np.concatenate([mean, top-bot]).astype(np.float32)

def edge_strip(img, side, width=4):
    if side==0: return img[:width,:].astype(np.float32)/255.0
    if side==1: return img[:,-width:].astype(np.float32)/255.0
    if side==2: return img[-width:,:].astype(np.float32)/255.0
    if side==3: return img[:,:width].astype(np.float32)/255.0
    return np.zeros((width,width,3),dtype=np.float32)

def edge_similarity(piece_a, piece_b, side_a, side_b):
    sa = edge_strip(piece_a, side_a)
    sb = edge_strip(piece_b, side_b)
    size = min(sa.shape[0],sb.shape[0],sa.shape[1],sb.shape[1],8)
    if size<1: return 0.0
    sa = np.array(Image.fromarray((sa*255).astype(np.uint8)).resize((size,size))).astype(np.float32)/255.0
    sb = np.array(Image.fromarray((sb*255).astype(np.uint8)).resize((size,size))).astype(np.float32)/255.0
    return float(np.exp(-np.mean((sa-sb)**2)*8.0))

def rotate_image(img, angle):
    return np.array(Image.fromarray(img.astype(np.uint8)).rotate(float(angle), resample=Image.BILINEAR))

def classify_piece_from_mask(mask, threshold=0.80):
    if mask.ndim==3: mask=mask.mean(axis=2)
    h,w = mask.shape
    binary = (mask>127).astype(np.float32)
    bw = max(h//10,3)
    straight = []
    if binary[:bw,:].mean()>threshold: straight.append(0)
    if binary[:,-bw:].mean()>threshold: straight.append(1)
    if binary[-bw:,:].mean()>threshold: straight.append(2)
    if binary[:,:bw].mean()>threshold: straight.append(3)
    if len(straight)>=2:
        for i in range(len(straight)):
            for j in range(i+1,len(straight)):
                d = abs(straight[i]-straight[j])
                if d==1 or d==3: return "corner",straight
        return "edge",straight
    elif len(straight)==1: return "edge",straight
    else: return "interior",straight

class GraphState:
    def __init__(self, n_pieces, grid_size=GRID_SIZE):
        self.n_pieces = n_pieces
        self.grid_size = grid_size
        self.reset()
    def reset(self):
        self.placed = {}
        self.occupancy = np.zeros((self.grid_size,self.grid_size),dtype=np.float32)
        self.n_placed = 0
    def place(self, pid, gx, gy, rot, img):
        self.placed[pid] = {"gx":gx,"gy":gy,"rot":rot,"image":img}
        self.occupancy[gy,gx] = 1.0
        self.n_placed += 1
    def get_neighbours(self, gx, gy):
        nbs = []
        for pid,info in self.placed.items():
            dx = info["gx"]-gx; dy = info["gy"]-gy
            if abs(dx)+abs(dy)==1:
                if dx==1: side=3
                elif dx==-1: side=1
                elif dy==1: side=2
                else: side=0
                nbs.append((pid,side,info["image"]))
        return nbs
    def to_vector(self, max_pieces=MAX_PIECES):
        pf = np.zeros((max_pieces,4),dtype=np.float32)
        for pid,info in self.placed.items():
            if pid<max_pieces:
                pf[pid] = [1.0,info["gx"]/self.grid_size,info["gy"]/self.grid_size,info["rot"]/N_ROT_BINS]
        return np.concatenate([pf.flatten(),self.occupancy.flatten()])

class PuzzleEnvV2(gym.Env):
    metadata = {"render_modes":[]}
    def __init__(self, image_dir, context_model, n_pieces=4, device="cpu", use_context=True):
        super().__init__()
        self.image_dir = image_dir
        self.context_model = context_model
        self.n_pieces = n_pieces
        self.device = device
        self.use_context = use_context
        exts = ["*.jpg","*.jpeg","*.png","*.JPG","*.JPEG","*.PNG"]
        self.image_paths = []
        for ext in exts:
            self.image_paths += glob.glob(os.path.join(image_dir,ext))
        assert len(self.image_paths)>0, f"No images in {image_dir}"
        graph_dim = MAX_PIECES*4+GRID_SIZE*GRID_SIZE
        colour_dim = n_pieces*6
        type_dim = n_pieces*3
        obs_dim = EMBED_DIM + graph_dim + n_pieces*EMBED_DIM + colour_dim + type_dim + 1
        self.observation_space = spaces.Box(0.0,1.0,(obs_dim,),np.float32)
        self.action_space = spaces.MultiDiscrete([n_pieces, N_PLACEMENTS])
        self.reference = None
        self.pieces = None
        self.graph = None
        self.Z_global = None
        self.piece_ctx = None
        self.piece_colours = None
        self.piece_types = None
        self.placed_ids = set()
        self.steps = 0

    def _cut_pieces(self, reference, path):
        sys.path.insert(0,"/home/sahil/puzzle_rl/src/stage4_context_rl")
        from simple_cutter import cut_image_simple
        try:
            pieces = cut_image_simple(path, self.n_pieces)
            for i,p in enumerate(pieces): p["id"]=i
            return pieces
        except:
            return self._grid_cut(reference)

    def _grid_cut(self, reference):
        H,W = reference.shape[:2]
        cols = int(np.ceil(np.sqrt(self.n_pieces)))
        rows = int(np.ceil(self.n_pieces/cols))
        cw,ch = W//cols, H//rows
        pieces = []
        for r in range(rows):
            for c in range(cols):
                if len(pieces)>=self.n_pieces: break
                x1,y1 = c*cw,r*ch; x2,y2 = min(x1+cw,W),min(y1+ch,H)
                crop = reference[y1:y2,x1:x2]
                img = np.array(Image.fromarray(crop).resize((PIECE_SIZE,PIECE_SIZE),Image.BILINEAR))
                gx = c*GRID_SIZE//cols; gy = r*GRID_SIZE//rows
                pieces.append({"id":len(pieces),"image":img,
                    "gx":gx,"gy":gy,"true_rot":0,"placed":False,
                    "mask":np.ones((PIECE_SIZE,PIECE_SIZE),dtype=np.uint8)*255})
        random.shuffle(pieces)
        return pieces

    def _classify_pieces(self):
        types = np.zeros((self.n_pieces,3),dtype=np.float32)
        for i,p in enumerate(self.pieces):
            mask = p.get("mask",np.ones((PIECE_SIZE,PIECE_SIZE),dtype=np.uint8)*255)
            ptype,edges = classify_piece_from_mask(mask)
            p["type"] = ptype
            p["straight_edges"] = edges
            if ptype=="corner": types[i] = [1,0,0]
            elif ptype=="edge": types[i] = [0,1,0]
            else: types[i] = [0,0,1]
        self.piece_types = types

    def _extract_context(self):
        piece_tensors = []
        for p in self.pieces:
            angle = random.choice([0,45,90,135,180,225,270,315])
            img = rotate_image(p["image"],angle)
            t = torch.from_numpy(np.array(Image.fromarray(img).resize(
                (PIECE_SIZE,PIECE_SIZE),Image.BILINEAR)).astype(np.float32)/255.0).permute(2,0,1)
            piece_tensors.append(t)
        batch = torch.stack(piece_tensors).unsqueeze(0).to(self.device)
        with torch.no_grad():
            Z,ctx,emb = self.context_model(batch)
        self.Z_global = Z.squeeze(0).cpu().numpy()
        if not self.use_context:
            self.Z_global = np.zeros_like(self.Z_global)
        self.piece_ctx = ctx.squeeze(0).cpu().numpy()
        self.piece_colours = np.array([colour_gradient(p["image"]) for p in self.pieces])

    def _build_obs(self, sel=0):
        gv = self.graph.to_vector(MAX_PIECES)
        n = len(self.pieces)
        ctx = np.zeros((n,EMBED_DIM),dtype=np.float32); ctx[:n]=self.piece_ctx
        col = np.zeros((n,6),dtype=np.float32); col[:n]=self.piece_colours
        typ = self.piece_types
        obs = np.concatenate([self.Z_global,gv,ctx.flatten(),col.flatten(),typ.flatten(),
            np.array([sel/max(n,1)],dtype=np.float32)])
        return np.clip(obs,0.0,1.0).astype(np.float32)

    def get_action_masks(self):
        piece_mask = np.array([i not in self.placed_ids for i in range(self.n_pieces)],dtype=bool)
        place_mask = np.ones(N_PLACEMENTS,dtype=bool)
        if self.graph is not None:
            for gy in range(GRID_SIZE):
                for gx in range(GRID_SIZE):
                    if self.graph.occupancy[gy,gx]>0.5:
                        for rot in range(N_ROT_BINS):
                            idx = rot*GRID_SIZE*GRID_SIZE+gy*GRID_SIZE+gx
                            place_mask[idx] = False
        return np.concatenate([piece_mask,place_mask])

    def _compute_reward(self, piece_idx, gx, gy, rot_bin, rot_img):
        piece = self.pieces[piece_idx]
        # Component 1: Sharp position reward
        true_gx = piece.get("gx",-1); true_gy = piece.get("gy",-1)
        if true_gx>=0:
            dist = abs(gx-true_gx)+abs(gy-true_gy)
            if dist==0: pos_reward = 2.0
            elif dist==1: pos_reward = 0.5
            elif dist==2: pos_reward = 0.1
            else: pos_reward = 0.0
        else:
            pos_reward = 0.0
        # Component 2: Strategy reward
        ptype = piece.get("type","interior")
        step = len(self.placed_ids)
        n_corners = min(4, self.n_pieces)
        if step < n_corners:
            if ptype=="corner": strat_reward = 0.5
            elif ptype=="edge": strat_reward = 0.0
            else: strat_reward = -0.2
        elif step < n_corners + 2*(GRID_SIZE-2)*2:
            if ptype=="edge": strat_reward = 0.3
            elif ptype=="corner": strat_reward = 0.1
            else: strat_reward = -0.1
        else:
            strat_reward = 0.1
        # Component 3: Neighbour consistency
        nbs = self.graph.get_neighbours(gx,gy)
        if len(nbs)==0:
            nb_reward = 0.1
        else:
            scores = []
            for nb_id,nb_side,nb_img in nbs:
                new_side = {3:1,1:3,2:0,0:2}[nb_side]
                s = edge_similarity(rot_img,nb_img,new_side,nb_side)
                scores.append(s)
            avg = np.mean(scores)
            mult = 1.0+0.5*len(nbs)
            nb_reward = avg*mult
        # Component 4: Geometric consistency
        G = GRID_SIZE-1
        is_corner = (gx in [0,G]) and (gy in [0,G])
        is_border = (gx==0 or gx==G or gy==0 or gy==G)
        if ptype=="corner" and is_corner: geo_reward = 0.5
        elif ptype=="corner" and not is_corner: geo_reward = -0.3
        elif ptype=="edge" and is_border: geo_reward = 0.3
        elif ptype=="edge" and not is_border: geo_reward = -0.2
        elif ptype=="interior" and not is_border: geo_reward = 0.1
        else: geo_reward = -0.1
        # Rotation reward
        true_rot = piece.get("true_rot",0)
        rot_dist = min(abs(rot_bin-true_rot),N_ROT_BINS-abs(rot_bin-true_rot))
        rot_reward = float(np.clip(1.0-(rot_dist/(N_ROT_BINS/2)),0.0,1.0))
        return pos_reward + strat_reward + nb_reward + geo_reward + 0.1*rot_reward

    def _final_reward(self):
        H,W = self.reference.shape[:2]
        recon = np.zeros_like(self.reference)
        cw,ch = W//GRID_SIZE,H//GRID_SIZE
        for pid,info in self.graph.placed.items():
            x1,y1 = info["gx"]*cw,info["gy"]*ch
            x2,y2 = min(x1+cw,W),min(y1+ch,H)
            patch = np.array(Image.fromarray(info["image"]).resize((x2-x1,y2-y1),Image.BILINEAR))
            recon[y1:y2,x1:x2] = patch
        ref_f = self.reference.astype(np.float32)/255.0
        rec_f = recon.astype(np.float32)/255.0
        pixel_sim = float(np.exp(-np.mean((ref_f-rec_f)**2)*8.0))
        # Count correct placements
        correct = 0
        for pid,info in self.graph.placed.items():
            p = self.pieces[pid]
            if p.get("gx",-1)==info["gx"] and p.get("gy",-1)==info["gy"]:
                correct += 1
        accuracy = correct/max(len(self.pieces),1)
        bonus = pixel_sim*3.0
        if accuracy>0.8: bonus += 3.0
        elif accuracy>0.5: bonus += 1.0
        return bonus

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        path = random.choice(self.image_paths)
        self.reference = np.array(Image.open(path).convert("RGB").resize(
            (REF_SIZE,REF_SIZE),Image.BILINEAR),dtype=np.uint8)
        self.pieces = self._cut_pieces(self.reference, path)
        self.graph = GraphState(len(self.pieces),GRID_SIZE)
        self.placed_ids = set()
        self.steps = 0
        self._classify_pieces()
        self._extract_context()
        return self._build_obs(0), {}

    def step(self, action):
        self.steps += 1
        pi = int(action[0])%len(self.pieces)
        pa = int(action[1])
        rb = pa%N_ROT_BINS; ci = pa//N_ROT_BINS
        gx = ci%GRID_SIZE; gy = ci//GRID_SIZE
        angle = rb*(360//N_ROT_BINS)
        if pi in self.placed_ids:
            return self._build_obs(pi),-0.1,False,True,{"error":"already_placed"}
        piece = self.pieces[pi]
        rot_img = np.array(Image.fromarray(rotate_image(piece["image"],angle)).resize(
            (PIECE_SIZE,PIECE_SIZE),Image.BILINEAR))
        reward = self._compute_reward(pi,gx,gy,rb,rot_img)
        self.graph.place(pi,gx,gy,rb,rot_img)
        self.placed_ids.add(pi)
        terminated = len(self.placed_ids)>=len(self.pieces)
        truncated = self.steps>=len(self.pieces)*3
        info = {"piece_id":pi,"pred_gx":gx,"pred_gy":gy,"pred_rot":rb,
            "true_gx":piece.get("gx",-1),"true_gy":piece.get("gy",-1),
            "true_rot":piece.get("true_rot",0),"piece_type":piece.get("type","interior"),
            "placed":len(self.placed_ids),"total":len(self.pieces),"step_reward":reward}
        if terminated:
            final = self._final_reward()
            reward += final
            info["final_reward"] = final
        return self._build_obs(pi),float(reward),terminated,truncated,info
