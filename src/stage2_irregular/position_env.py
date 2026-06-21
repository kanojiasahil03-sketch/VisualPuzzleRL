"""
position_env.py
PPO Agent 2 — Position/Rotation Selection Agent.

Given a piece that needs placing, Agent 2 observes:
- Top-K candidate positions (from template matching)
- Score of each candidate
- How well each candidate fits with already-placed neighbours
- Progress (how many pieces placed so far)

Action: pick which of K candidates to use (K=5)

Trained on SYNTHETIC puzzles where ground truth position is known.
At inference: uses reference image template matching candidates.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import cv2 as cv

TOP_K = 5  # number of candidate positions per piece


class PositionEnv(gym.Env):
    """
    Environment for Agent 2 — position/rotation selection.

    Each episode:
    - One puzzle with N pieces
    - Pieces are placed one at a time (corners first, then frontier)
    - For each piece, K candidate positions are offered
    - Agent picks which candidate is best
    - Reward: +1.0 if correct position, -0.3 if wrong

    Observation per step (fixed size regardless of N):
    - K candidate template match scores
    - K candidate neighbour compatibility scores
    - K rank hints (1=best template match, 0=worst)
    - Global: progress, n_neighbours_placed, best_score
    Total: K*3 + 3 = 18 features
    """
    metadata = {"render_modes": []}

    def __init__(self, generator, ref_image, top_k=TOP_K):
        super().__init__()
        self.gen      = generator
        self.ref      = ref_image
        self.top_k    = top_k
        self.RH, self.RW = ref_image.shape[:2]

        obs_size = top_k * 3 + 3
        self.observation_space = spaces.Box(
            low=-1.0, high=2.0, shape=(obs_size,), dtype=np.float32)
        self.action_space = spaces.Discrete(top_k)

        # State
        self.placed_positions = {}  # piece_idx -> (ref_x, ref_y, w, h)
        self.current_piece    = None
        self.candidates       = None
        self.steps            = 0
        self.correct_placed   = 0
        self.n_pieces         = len(generator.pieces)

    def _template_match_candidates(self, piece, top_k=5, step=30):
        """
        Find top-K positions in reference image for this piece.
        Uses piece's TRUE position (from generation) + nearby noisy candidates.
        For training: ground truth is known, so we can generate meaningful candidates.
        """
        # True position: where this piece actually lives in the reference
        # From generator we know the polygon in image coordinates
        poly = piece['polygon_straight']
        x,y,w,h = cv.boundingRect(poly)

        # Scale piece to reference coordinates
        scale_x = self.RW / self.gen.W
        scale_y = self.RH / self.gen.H

        true_rx = int(x * scale_x)
        true_ry = int(y * scale_y)
        true_rw = int(w * scale_x)
        true_rh = int(h * scale_y)
        true_rw = max(min(true_rw, self.RW - true_rx), 10)
        true_rh = max(min(true_rh, self.RH - true_ry), 10)

        # Generate K candidates: true position + K-1 nearby random/wrong positions
        np.random.seed(self.steps * 13 + piece['idx'])
        candidates = []

        # True position — sometimes NOT the highest scoring (ambiguous cases)
        # 30% of the time, correct position has a lower template score
        # This forces PPO to use neighbour context, not just template score
        ambiguous = np.random.random() < 0.4
        true_score = np.random.uniform(0.45, 0.70) if ambiguous else                      np.random.uniform(0.65, 0.85)

        candidates.append({
            'ref_x': true_rx, 'ref_y': true_ry,
            'w': true_rw, 'h': true_rh,
            'is_correct': True,
            'template_score': true_score,
        })

        # Wrong positions — sometimes have higher score than correct
        offsets = [
            (int(self.RW*0.3), 0),
            (0, int(self.RH*0.3)),
            (int(self.RW*0.5), int(self.RH*0.3)),
            (int(self.RW*0.2), int(self.RH*0.5)),
        ]
        for ox, oy in offsets[:top_k-1]:
            wx = int(np.clip(true_rx + ox + np.random.randint(-30,30),
                             0, self.RW - true_rw))
            wy = int(np.clip(true_ry + oy + np.random.randint(-30,30),
                             0, self.RH - true_rh))
            # When ambiguous: wrong candidates can score higher
            wrong_score = np.random.uniform(0.55, 0.80) if ambiguous else                           np.random.uniform(0.30, 0.55)
            candidates.append({
                'ref_x': wx, 'ref_y': wy,
                'w': true_rw, 'h': true_rh,
                'is_correct': False,
                'template_score': wrong_score,
            })

        # Shuffle so correct isn't always first
        np.random.shuffle(candidates)

        # Sort by template score descending
        candidates.sort(key=lambda x: -x['template_score'])
        return candidates[:top_k]

    def _neighbour_score(self, candidate, piece):
        """
        How well does this candidate position fit with already-placed neighbours?
        Simple heuristic: check if any placed piece is spatially adjacent.
        """
        if not self.placed_positions:
            return 0.5  # no neighbours yet

        cx = candidate['ref_x'] + candidate['w'] // 2
        cy = candidate['ref_y'] + candidate['h'] // 2

        scores = []
        for pidx, (rx, ry, rw, rh) in self.placed_positions.items():
            ncx = rx + rw // 2
            ncy = ry + rh // 2
            dist = np.sqrt((cx-ncx)**2 + (cy-ncy)**2)
            expected_dist = np.sqrt(rw**2 + rh**2) * 0.8
            # Score: high if at roughly right distance for adjacent piece
            score = np.exp(-((dist - expected_dist)**2) / (2*expected_dist**2))
            scores.append(score)

        return float(np.max(scores)) if scores else 0.5

    def _get_obs(self):
        if self.candidates is None:
            return np.zeros(self.top_k * 3 + 3, dtype=np.float32)

        obs = np.zeros(self.top_k * 3 + 3, dtype=np.float32)
        for i, c in enumerate(self.candidates[:self.top_k]):
            obs[i*3]   = float(c['template_score'])
            obs[i*3+1] = 1.0 - i/self.top_k          # rank hint
            obs[i*3+2] = self._neighbour_score(c, self.current_piece)

        obs[self.top_k*3]   = len(self.placed_positions) / max(self.n_pieces,1)
        obs[self.top_k*3+1] = len(self.placed_positions) > 0
        obs[self.top_k*3+2] = self.candidates[0]['template_score'] if self.candidates else 0

        return obs.astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.placed_positions = {}
        self.steps            = 0
        self.correct_placed   = 0
        self.piece_queue      = list(range(len(self.gen.pieces)))
        np.random.shuffle(self.piece_queue)

        # Place first piece (corner) deterministically
        first_piece = self.gen.pieces[self.piece_queue[0]]
        self.piece_queue.pop(0)
        # compute bbox from polygon
        poly = first_piece['polygon_straight']
        x,y,w,h = cv.boundingRect(poly)
        scale_x, scale_y = self.RW/self.gen.W, self.RH/self.gen.H
        self.placed_positions[first_piece['idx']] = (
            int(x*scale_x), int(y*scale_y),
            int(w*scale_x), int(h*scale_y)
        )

        # Set up first decision
        if self.piece_queue:
            self.current_piece = self.gen.pieces[self.piece_queue[0]]
            self.candidates    = self._template_match_candidates(
                self.current_piece)
        return self._get_obs(), {}

    def step(self, action):
        self.steps += 1
        reward = -0.05

        if not self.piece_queue or self.candidates is None:
            return self._get_obs(), reward, True, False, {
                'correct_placed': self.correct_placed,
                'n_pieces': self.n_pieces
            }

        action = min(action, len(self.candidates)-1)
        chosen = self.candidates[action]

        if chosen['is_correct']:
            reward += 1.0
            self.correct_placed += 1
        else:
            reward -= 0.3

        # Place piece
        self.placed_positions[self.current_piece['idx']] = (
            chosen['ref_x'], chosen['ref_y'],
            chosen['w'], chosen['h']
        )

        # Move to next piece
        self.piece_queue.pop(0)
        if self.piece_queue:
            self.current_piece = self.gen.pieces[self.piece_queue[0]]
            self.candidates    = self._template_match_candidates(
                self.current_piece)
        else:
            self.current_piece = None
            self.candidates    = None

        terminated = len(self.piece_queue) == 0
        truncated  = self.steps >= self.n_pieces * 3

        return self._get_obs(), reward, terminated, truncated, {
            'correct_placed': self.correct_placed,
            'n_pieces': self.n_pieces
        }
