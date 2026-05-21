"""
puzzle_generator.py
Generates a synthetic puzzle from any image.
Cuts it into a grid with irregular/wavy edges.
Saves scattered pieces and solved reference.

Stage 1 — Grid cuts with irregular edges.
"""

import numpy as np
import cv2 as cv
import os
import json
import random
from scipy.interpolate import splprep, splev


def make_wavy_line(p1, p2, n_points=20, amplitude=15, seed=None):
    """
    Generate a wavy line between two points.
    p1, p2 = (x, y) endpoints
    amplitude = how wavy the cut is (pixels)
    Returns array of (x, y) points.
    """
    if seed is not None:
        np.random.seed(seed)

    # Direction vector
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = np.sqrt(dx**2 + dy**2)

    # Perpendicular direction
    perp_x = -dy / length
    perp_y = dx / length

    # Sample points along the line with perpendicular offsets
    t_values = np.linspace(0, 1, n_points)
    
    # Random offsets — zero at endpoints, wavy in middle
    offsets = np.random.randn(n_points) * amplitude
    offsets[0] = 0   # must start exactly at p1
    offsets[-1] = 0  # must end exactly at p2

    # Smooth the offsets
    from scipy.ndimage import gaussian_filter1d
    offsets = gaussian_filter1d(offsets, sigma=2)

    # Generate points
    points = []
    for i, t in enumerate(t_values):
        x = p1[0] + t * dx + offsets[i] * perp_x
        y = p1[1] + t * dy + offsets[i] * perp_y
        points.append([x, y])

    return np.array(points, dtype=np.float32)


class PuzzleGenerator:
    """
    Generates a grid puzzle from an image with wavy cuts.
    
    Usage:
        gen = PuzzleGenerator('photo.jpg', grid_rows=3, grid_cols=3)
        pieces, metadata = gen.generate()
        gen.save('data/synthetic/')
    """

    def __init__(self, image_path, grid_rows=3, grid_cols=3,
                 amplitude=20, seed=42):
        self.image_path = image_path
        self.grid_rows  = grid_rows
        self.grid_cols  = grid_cols
        self.amplitude  = amplitude
        self.seed       = seed
        self.n_pieces   = grid_rows * grid_cols

        # Load image
        self.image = cv.imread(image_path)
        if self.image is None:
            raise ValueError(f"Could not load image: {image_path}")

        self.H, self.W = self.image.shape[:2]
        print(f"Image loaded: {self.W}x{self.H}")
        print(f"Grid: {grid_rows}x{grid_cols} = {self.n_pieces} pieces")

        # Will be filled by generate()
        self.h_cuts = []   # horizontal cut lines (row boundaries)
        self.v_cuts = []   # vertical cut lines (col boundaries)
        self.pieces = []   # list of piece dicts
        self.metadata = {}

    def _generate_cuts(self):
        """Generate all wavy cut lines for the grid."""
        np.random.seed(self.seed)

        # Cell size
        cell_h = self.H / self.grid_rows
        cell_w = self.W / self.grid_cols

        # Horizontal cuts (between rows)
        self.h_cuts = []
        for row in range(1, self.grid_rows):
            y_base = int(row * cell_h)
            cuts_for_row = []
            for col in range(self.grid_cols):
                x1 = int(col * cell_w)
                x2 = int((col + 1) * cell_w)
                p1 = (x1, y_base)
                p2 = (x2, y_base)
                seed = self.seed + row * 100 + col
                cut = make_wavy_line(p1, p2, amplitude=self.amplitude,
                                     seed=seed)
                cuts_for_row.append(cut)
            self.h_cuts.append(cuts_for_row)

        # Vertical cuts (between cols)
        self.v_cuts = []
        for col in range(1, self.grid_cols):
            x_base = int(col * cell_w)
            cuts_for_col = []
            for row in range(self.grid_rows):
                y1 = int(row * cell_h)
                y2 = int((row + 1) * cell_h)
                p1 = (x_base, y1)
                p2 = (x_base, y2)
                seed = self.seed + col * 1000 + row
                cut = make_wavy_line(p1, p2, amplitude=self.amplitude,
                                     seed=seed)
                cuts_for_col.append(cut)
            self.v_cuts.append(cuts_for_col)

    def _get_piece_mask(self, row, col):
        """
        Create a binary mask for piece at (row, col).
        Mask = 1 inside the piece, 0 outside.
        """
        mask = np.zeros((self.H, self.W), dtype=np.uint8)

        cell_h = self.H / self.grid_rows
        cell_w = self.W / self.grid_cols

        # Build piece boundary polygon
        # Top edge
        if row == 0:
            top = np.array([[int(col*cell_w), 0],
                            [int((col+1)*cell_w), 0]], dtype=np.float32)
        else:
            top = self.h_cuts[row-1][col]

        # Bottom edge
        if row == self.grid_rows - 1:
            bottom = np.array([[int(col*cell_w), self.H-1],
                               [int((col+1)*cell_w), self.H-1]],
                              dtype=np.float32)
        else:
            bottom = self.h_cuts[row][col]

        # Left edge
        if col == 0:
            left = np.array([[0, int(row*cell_h)],
                             [0, int((row+1)*cell_h)]], dtype=np.float32)
        else:
            left = self.v_cuts[col-1][row]

        # Right edge
        if col == self.grid_cols - 1:
            right = np.array([[self.W-1, int(row*cell_h)],
                              [self.W-1, int((row+1)*cell_h)]],
                             dtype=np.float32)
        else:
            right = self.v_cuts[col][row]

        # Build polygon: top (left→right) + right (top→bottom)
        #              + bottom reversed (right→left) + left reversed (bottom→top)
        polygon = np.vstack([
            top,
            right,
            bottom[::-1],
            left[::-1]
        ]).astype(np.int32)

        cv.fillPoly(mask, [polygon], 255)
        return mask

    def generate(self):
        """Generate all puzzle pieces."""
        self._generate_cuts()

        self.pieces = []
        piece_idx = 0

        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                # Get mask for this piece
                mask = self._get_piece_mask(row, col)

                # Extract piece image (black outside piece)
                piece_img = cv.bitwise_and(self.image,
                                           self.image,
                                           mask=mask)

                # Crop to bounding box
                x, y, w, h = cv.boundingRect(
                    cv.findNonZero(mask))
                piece_cropped = piece_img[y:y+h, x:x+w]
                mask_cropped  = mask[y:y+h, x:x+w]

                self.pieces.append({
                    'idx': piece_idx,
                    'row': row,
                    'col': col,
                    'image': piece_cropped,
                    'mask': mask_cropped,
                    'bbox': (x, y, w, h),
                    'correct_position': row * self.grid_cols + col,
                })

                piece_idx += 1

        print(f"Generated {len(self.pieces)} pieces")
        return self.pieces

    def save(self, output_dir):
        """Save pieces and metadata to disk."""
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'pieces'), exist_ok=True)

        # Save solved image
        cv.imwrite(os.path.join(output_dir, 'solved.png'), self.image)

        # Save scattered image
        scattered = self._make_scattered()
        cv.imwrite(os.path.join(output_dir, 'scattered.png'), scattered)

        # Save visualisation of cuts
        cuts_vis = self._visualise_cuts()
        cv.imwrite(os.path.join(output_dir, 'cuts_visualised.png'), cuts_vis)

        # Save each piece
        metadata = {'pieces': [], 'grid_rows': self.grid_rows,
                    'grid_cols': self.grid_cols, 'n_pieces': self.n_pieces}

        for piece in self.pieces:
            fname = f"piece_{piece['idx']:02d}.png"
            cv.imwrite(os.path.join(output_dir, 'pieces', fname),
                       piece['image'])
            metadata['pieces'].append({
                'idx': piece['idx'],
                'row': piece['row'],
                'col': piece['col'],
                'correct_position': piece['correct_position'],
                'bbox': list(piece['bbox']),
                'filename': fname,
            })

        with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"Saved to {output_dir}")
        print(f"  solved.png, scattered.png, cuts_visualised.png")
        print(f"  pieces/piece_00.png ... piece_{self.n_pieces-1:02d}.png")
        print(f"  metadata.json")

    def _make_scattered(self):
        """Create image with pieces scattered randomly."""
        canvas = np.ones((self.H * 2, self.W * 2, 3),
                         dtype=np.uint8) * 200

        random.seed(self.seed + 999)
        positions_used = []

        for piece in self.pieces:
            ph, pw = piece['image'].shape[:2]
            max_x = canvas.shape[1] - pw - 20
            max_y = canvas.shape[0] - ph - 20

            # Find non-overlapping position
            for _ in range(50):
                x = random.randint(20, max(20, max_x))
                y = random.randint(20, max(20, max_y))
                overlap = False
                for (px, py, ppw, pph) in positions_used:
                    if (x < px+ppw+10 and x+pw+10 > px and
                            y < py+pph+10 and y+ph+10 > py):
                        overlap = True
                        break
                if not overlap:
                    break

            positions_used.append((x, y, pw, ph))

            # Place piece on canvas using mask
            mask_3ch = cv.cvtColor(piece['mask'], cv.COLOR_GRAY2BGR)
            roi = canvas[y:y+ph, x:x+pw]
            piece_fg = cv.bitwise_and(piece['image'], mask_3ch)
            bg_mask  = cv.bitwise_not(piece['mask'])
            bg       = cv.bitwise_and(roi,
                                      roi,
                                      mask=bg_mask)
            canvas[y:y+ph, x:x+pw] = cv.add(piece_fg, bg)

            # Label piece
            cx, cy = x + pw//2, y + ph//2
            cv.putText(canvas, f"P{piece['idx']}",
                       (cx-15, cy+8),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7,
                       (0, 0, 255), 2)

        return canvas

    def _visualise_cuts(self):
        """Draw cut lines on a copy of the image."""
        vis = self.image.copy()

        # Draw horizontal cuts
        for row_cuts in self.h_cuts:
            for cut in row_cuts:
                pts = cut.astype(np.int32).reshape(-1, 1, 2)
                cv.polylines(vis, [pts], False, (0, 0, 255), 2)

        # Draw vertical cuts
        for col_cuts in self.v_cuts:
            for cut in col_cuts:
                pts = cut.astype(np.int32).reshape(-1, 1, 2)
                cv.polylines(vis, [pts], False, (255, 0, 0), 2)

        return vis


if __name__ == '__main__':
    # Test with a generated image
    import urllib.request

    # Download a test landscape image
    url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png"

    # Create a simple colourful test image instead
    test_img = np.zeros((600, 800, 3), dtype=np.uint8)

    # Add colourful regions so cuts are visible
    test_img[0:200,   0:267]  = [255, 100, 100]  # red top-left
    test_img[0:200,   267:533]= [100, 255, 100]  # green top-mid
    test_img[0:200,   533:800]= [100, 100, 255]  # blue top-right
    test_img[200:400, 0:267]  = [255, 255, 100]  # yellow mid-left
    test_img[200:400, 267:533]= [255, 100, 255]  # magenta mid-mid
    test_img[200:400, 533:800]= [100, 255, 255]  # cyan mid-right
    test_img[400:600, 0:267]  = [200, 150, 100]  # orange bot-left
    test_img[400:600, 267:533]= [150, 200, 100]  # lime bot-mid
    test_img[400:600, 533:800]= [100, 150, 200]  # sky bot-right

    # Add some texture so edges are visible
    noise = np.random.randint(0, 30, test_img.shape, dtype=np.uint8)
    test_img = cv.add(test_img, noise)

    test_path = '/tmp/test_image.png'
    cv.imwrite(test_path, test_img)

    gen = PuzzleGenerator(test_path, grid_rows=3, grid_cols=3,
                          amplitude=25, seed=42)
    gen.generate()
    gen.save('/tmp/puzzle_test/')

    print('\nDone! Check /tmp/puzzle_test/')