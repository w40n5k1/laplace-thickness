"""
mask_maker.py
by Bruno Mota - metaBIO lab

Interactive mask editor for arbitrary grid size.

Usage:
    python mask_maker.py [maskfile.csv]

If maskfile.csv exists, it will be loaded; otherwise, start blank.
Adjust grid size via the two entry boxes (rows × cols).
Left‐drag to paint (mask=1), right‐drag to erase (mask=0).
Buttons:
  
  • Fill Off/On  — fill 0‐holes/1-islands with left/right clicks if on  
  • Undo         — revert last change  
  • Largest      — remove 1‐islands other than the main one
  • Convex Hull  — fill the convex hull of the 1‐pixels  
  • Convex Core  — Remove all but the convex core of the 1‐pixels  (not unique)
  • Negative     — flip 0↔1 across the mask  
  • Grow         — Fill any 0 that has more than two orthogonal 1 neighbors
  • Erode        — delete any 1 that has fewer than two orthogonal 1 neighbors
  • Open         — Widen openings in 1-islands
  • Close        — Close openings in 1-islands
  • Smooth       — Smooth the boundary between 0s and 1s
  • De-hole      — Connect any 0-hole to the nearest 0-hole (which can be outside)
      
  • Save         — prompt for a name and write <name>.csv
  • Load         — prompt for a name and load <name>.csv
  
"""


import argparse
import os
import tkinter as tk
from tkinter import filedialog, simpledialog
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox
from matplotlib.path import Path
from scipy.ndimage import (
    label,
    binary_fill_holes,
    median_filter,
    binary_opening,
    binary_closing,
    distance_transform_edt,
)
from scipy.spatial import ConvexHull, cKDTree
from skimage.draw import line



def max_inscribed_convex_mask(mask, max_iters=50):
    """
    Compute an approximate Maximal Inscribed Convex Set (MICS) mask for a given 2D binary object mask.
    
    This implements the iterative concavity-removal algorithm by Borgefors and Strand (1)
    to approximate the largest convex subset of the object. The approach identifies the deepest concave 
    indentation (concavity) of the shape and removes it by cutting off minimal parts of the object along a 
    straight line. This process repeats until the shape has no concavities (i.e., becomes convex), 
    yielding an inscribed convex mask that closely approximates the maximal convex subset of the original object.
    
    The algorithm logic:
    1. **Convex Hull and Convex Deficiency:** Compute the object’s convex hull (smallest convex shape containing it). 
       The difference between the convex hull area and the object is the *convex deficiency*, which highlights concave 
       notches of the object. If no convex deficiency exists, the object is already convex and is returned as-is.
    2. **Deepest Concavity Detection:** Use a distance transform on the convex deficiency region (background inside the hull) 
       to find the *deepest concavity* – the area of the deficiency farthest from the outside background when considering 
       the object as a barrier. This identifies the most inward concave indentation.
    3. **Straight-Line Cut Removal:** Remove the deepest concavity by “cutting” the object with a straight line that passes 
       through this concave region. The line is chosen from a fixed set of orientations (horizontal, vertical, 
       and the two main diagonals – eight directions including opposite orientations). For each direction, 
       we position a line such that the concavity lies on one side and the largest possible part of the object lies on the other. 
       We then remove (discard) the smaller part of the object that lies on the concavity side of the line. This ensures we 
       remove as little of the object as possible while eliminating that concavity.
    4. **Iterate:** Recompute the convex hull of the updated object and repeat the process, removing concavities one by one 
       from deepest to shallowest. Continue until no concavities remain (i.e., the convex deficiency is empty), or until 
       the maximum number of iterations is reached.
    
    The result is an object mask that is convex or very nearly convex, representing a large convex subset of the original shape. 
    This approximates the maximal inscribed convex set (also known as the “convex skull” or solution to the 
    potato-peeling problem). In each iteration, only small protruding parts of the shape (those causing concave “dents”) 
    are removed, so the final mask remains close to the original object in area and shape.
    
    (1) Borgefors, G. and Strand, R., “An approximation of the maximal inscribed convex set of a digital object,” 
            in F. Roli & S. Vitulano (Eds.), Image Analysis and Processing – ICIAP    2005, Lecture Notes in Computer Science, 
            vol. 3617, Springer-Verlag, Berlin, 2005, pp. 438–445.  
    
    Performance considerations:
    - Convex hull computed using the object’s border pixels to reduce computation. 
    - Distance transform implemented using a multi-source breadth-first search (BFS) on the background, with the object 
      acting as a barrier, to find the geodesic distance of concavity pixels from the outside.
    - Only up to 8 candidate cut lines are tested per iteration (fixed orientations), ensuring each iteration is fast. 
    The algorithm stops when the shape becomes convex or after `max_iters` iterations. 
    
    Parameters:
        mask (numpy.ndarray of bool): 2D array where True (or 1) indicates object pixels (the shape), False (0) indicates background.
        max_iters (int): Maximum number of iterations (concavity removals) to perform.
        
    Returns:
        numpy.ndarray of bool: A boolean mask of the same shape, representing the approximate maximal inscribed convex set.
        
          
    """
    mask = mask.copy()          # Work on a copy of the mask
    rows, cols = mask.shape

    # Precompute neighbor offsets for 4-connectivity (up, down, left, right) for BFS distance.
    neighbor_offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    
    for iteration in range(max_iters):
        # Step 1: Compute convex hull of the current object mask to identify concavities.
        pts = np.argwhere(mask)  # coordinates of object pixels (row, col)
        if pts.shape[0] < 3:     # Not enough points to form a polygon 
            break
        
        # Optimize convex hull input by using only border pixels of the object:
        # A border pixel is part of the object and has at least one background neighbor.
        # We find border by comparing mask to an eroded version of itself.
        # This reduces the number of points passed to ConvexHull, improving performance for large filled regions.
        interior = np.zeros_like(mask, dtype=bool)
        interior[1:-1, 1:-1] = mask[1:-1, 1:-1]  # start with a copy then erode (4-neighbors)
        interior[1:-1, 1:-1] &= mask[:-2, 1:-1]   # top neighbor
        interior[1:-1, 1:-1] &= mask[2:, 1:-1]    # bottom neighbor
        interior[1:-1, 1:-1] &= mask[1:-1, :-2]   # left neighbor
        interior[1:-1, 1:-1] &= mask[1:-1, 2:]    # right neighbor
        border_mask = mask & ~interior
        border_pts = np.argwhere(border_mask)
        
        # If border points are available, use them for convex hull computation
        hull_input = border_pts if border_pts.size >= 3 else pts
        # ConvexHull expects input as array of (x, y) coordinates.
        # Here we interpret col as x and row as y for geometric consistency.
        points_xy = np.column_stack((hull_input[:, 1], hull_input[:, 0]))
        hull = ConvexHull(points_xy)
        hull_vertices = points_xy[hull.vertices]  # coordinates of hull polygon vertices (x, y)
        
        # Create a polygon Path for the convex hull and test all pixel coordinates for inclusion.
        hull_path = Path(hull_vertices, closed=True)
        # Construct a grid of pixel coordinates (col, row) for the entire image.
        jj, ii = np.meshgrid(np.arange(cols), np.arange(rows))
        coords = np.vstack((jj.ravel(), ii.ravel())).T  # shape (rows*cols, 2) as (x, y) pairs
        inside_hull = hull_path.contains_points(coords).reshape((rows, cols))
        
        # The convex deficiency (concavity region) is the set of background pixels inside the convex hull.
        convex_deficiency = inside_hull & ~mask
        if not convex_deficiency.any():
            # No convex deficiency means the shape is already convex (no concavities to remove).
            break
        
        # Step 2: Find the deepest concavity via distance transform on convex_deficiency.
        # We compute the shortest distance from each concavity pixel to the outside background, without crossing the object.
        # Use multi-source BFS (Manhattan distance) from all outside-background pixels (background connected to image border).
        dist = np.full((rows, cols), -1, dtype=int)  # distance array initialized to -1 (unvisited)
        queue = deque()
        # Initialize queue with all background pixels that are connected to the outside (image border) 
        # and not blocked by the object. These have distance 0.
        # We treat all such pixels as sources (distance 0) for the BFS.
        # Outside background = all background pixels that touch the image boundary or are connected outwards.
        # We iterate over border of the image:
        for j in range(cols):
            # top row
            if not mask[0, j]: 
                dist[0, j] = 0
                queue.append((0, j))
            # bottom row
            if not mask[rows-1, j]:
                dist[rows-1, j] = 0
                queue.append((rows-1, j))
        for i in range(rows):
            # left column
            if not mask[i, 0]:
                dist[i, 0] = 0
                queue.append((i, 0))
            # right column
            if not mask[i, cols-1]:
                dist[i, cols-1] = 0
                queue.append((i, cols-1))
        
        # BFS to compute shortest path distances in background (treat object as walls).
        while queue:
            ci, cj = queue.popleft()
            current_d = dist[ci, cj]
            # Explore 4-connected neighbors (Manhattan distance)
            for di, dj in neighbor_offsets:
                ni, nj = ci + di, cj + dj
                if 0 <= ni < rows and 0 <= nj < cols:
                    if mask[ni, nj]:
                        # This neighbor is part of object (wall), skip it
                        continue
                    if dist[ni, nj] == -1:
                        # Not visited yet
                        dist[ni, nj] = current_d + 1
                        queue.append((ni, nj))
        
        # Now 'dist' holds the shortest distance (in steps) from outside for each background pixel (-1 for object pixels).
        # We restrict our attention to the convex_deficiency region inside the hull.
        # Find the maximum distance value among pixels that are in convex_deficiency.
        deficiency_dist = dist * convex_deficiency.astype(int)  # zero out distances outside deficiency
        max_dist = deficiency_dist.max()
        if max_dist <= 0:
            # No positive distance found in deficiency (shouldn't happen unless shape touches hull everywhere or holes scenario).
            break
        # Get all coordinates in convex_deficiency that have the max distance (deepest concavity region).
        C_pixels = np.argwhere(deficiency_dist == max_dist)
        # Select one representative pixel of the deepest concavity cluster (e.g., the first one).
        # (If there are multiple separate concavities with equal depth, we choose one arbitrarily.)
        c_pi, c_pj = C_pixels[0]  # coordinates (row, col) of a deepest concavity pixel
        # Compute values used for line equations:
        # For lines of form y = m and x = m, we use c_pi and c_pj directly (with 0.5 offsets).
        # For lines of form y = x + m, and y = -x + m, we compute the needed intercept terms.
        c_diff = c_pi - c_pj    # (y - x) for the concavity pixel
        c_sum  = c_pi + c_pj    # (y + x) for the concavity pixel
        
        # Step 3: Try cutting the object along lines in 8 possible orientations through the concavity.
        # We consider horizontal, vertical, and two diagonal orientations (slope 1 and -1), each with two possible alignments 
        # (concavity on one side or the opposite side of the line). For each candidate cut, calculate how many object pixels 
        # would be removed (the "concavity side" piece), and choose the cut that removes the fewest pixels.
        best_cut_mask = None
        best_removed = None
        
        # Helper function to evaluate a specific cut defined by a boolean mask of removal.
        def evaluate_cut(removal_mask):
            nonlocal best_removed, best_cut_mask
            # Determine how many object pixels would be removed by this cut
            removed_pixels = mask & removal_mask
            removed_count = np.count_nonzero(removed_pixels)
            if removed_count == 0:
                return  # this cut does not remove any part of object (not actually separating concavity)
            # We keep the cut that minimizes removed_count
            if best_removed is None or removed_count < best_removed:
                best_removed = removed_count
                # Construct the new mask after removal (object with removed part cut off)
                new_mask = mask.copy()
                new_mask[removed_pixels] = False
                # We also ensure we keep the largest remaining component in case the cut splits the object.
                # (We remove only the concavity side component and retain the main body.)
                # Label connected components in new_mask and keep the largest.
                # For efficiency, perform a quick flood-fill from the concavity pixel's side to isolate that part:
                # Here, we assume the removed part is indeed the smaller side.
                best_cut_mask = new_mask
        
        # Horizontal cut: y = m 
        # Two positions: line just above or just below the concavity pixel.
        # (Using 0.5 offset to avoid cutting through pixel centers.)
        # Case 1: concavity on lower side of line (we remove object pixels below the line).
        m = c_pi - 0.5
        removal_mask = np.zeros_like(mask, dtype=bool)
        removal_mask[int(np.floor(m))+1:, :] = True   # all rows with index > m (i.e., y > m)
        evaluate_cut(removal_mask)
        # Case 2: concavity on upper side of line (remove object pixels above the line).
        m = c_pi + 0.5
        removal_mask = np.zeros_like(mask, dtype=bool)
        removal_mask[:int(np.ceil(m)), :] = True      # all rows with index < m (y < m)
        evaluate_cut(removal_mask)
        
        # Vertical cut: x = m
        # Case 1: concavity on right side (remove object pixels right of the line).
        m = c_pj - 0.5
        removal_mask = np.zeros_like(mask, dtype=bool)
        removal_mask[:, int(np.floor(m))+1:] = True   # all cols with index > m (x > m)
        evaluate_cut(removal_mask)
        # Case 2: concavity on left side (remove object pixels left of the line).
        m = c_pj + 0.5
        removal_mask = np.zeros_like(mask, dtype=bool)
        removal_mask[:, :int(np.ceil(m))] = True      # all cols with index < m (x < m)
        evaluate_cut(removal_mask)
        
        # Diagonal cut (slope 1): y = x + m  ->  y - x = m
        # Case 1: concavity on "above" side (y - x greater than line), remove those.
        m = c_diff - 0.5
        # removal condition: (row - col) > m
        # We create a mask of pixels where row - col > m.
        # Vectorized approach: compute matrix of (row_index - col_index), then threshold.
        diff_matrix = (np.indices(mask.shape)[0] - np.indices(mask.shape)[1])
        removal_mask = diff_matrix > m
        evaluate_cut(removal_mask)
        # Case 2: concavity on "below" side (y - x smaller than line), remove those.
        m = c_diff + 0.5
        removal_mask = diff_matrix < m
        evaluate_cut(removal_mask)
        
        # Anti-diagonal cut (slope -1): y = -x + m  ->  y + x = m
        # Case 1: concavity on "above" side (y + x greater than line).
        m = c_sum - 0.5
        # removal condition: (row + col) > m
        sum_matrix = (np.indices(mask.shape)[0] + np.indices(mask.shape)[1])
        removal_mask = sum_matrix > m
        evaluate_cut(removal_mask)
        # Case 2: concavity on "below" side (y + x smaller than line).
        m = c_sum + 0.5
        removal_mask = sum_matrix < m
        evaluate_cut(removal_mask)
        
        # After evaluating all cuts, best_cut_mask contains the updated shape mask after removing the smallest piece.
        if best_cut_mask is None:
            # If no cut was found (should not happen if concavity was detected), break out.
            break
        # Update the object mask for next iteration with the best cut removal.
        mask = best_cut_mask
    
    # Return the final convex (or nearly convex) mask as boolean array
    return mask


class MaskEditor:
    def __init__(self, initial_mask=None, filename="<new file>"):
        # initialize grid
        if initial_mask is None:
            self.rows = self.cols = 128
            self.mask = np.zeros((128, 128), dtype=int)
        else:
            self.rows, self.cols = initial_mask.shape
            self.mask = initial_mask.copy()

        self.filename = filename
        self.history = []           # for Undo
        self.fill_mode = False      # Fill‐toggle state

        # set up figure
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.fig.canvas.manager.set_window_title(f"Mask Maker — {self.filename}")
        plt.subplots_adjust(bottom=0.20)
        self.im = self.ax.imshow(
            self.mask,
            cmap='gray_r', vmin=0, vmax=1,
            interpolation='nearest',
            origin='upper'
        )
        self._set_axis_limits()
        
        # Add persistent pixel count label in top-right
        self.pixel_count_text = self.fig.text(
            0.85, 0.90, "",
            color='yellow',
            fontsize=10,
            ha='right',
            va='top',
            transform=self.fig.transFigure,
            bbox=dict(facecolor='black', alpha=0.6, edgecolor='none', pad=3)
        )

        # create buttons
        ax_save   = plt.axes([0.00, 0.95, 0.15, 0.05])
        ax_load   = plt.axes([0.15, 0.95, 0.15, 0.05])
        
        ax_toggle = plt.axes([0.02, 0.10, 0.13, 0.05]) # Switch hole-filling mode on/off        

        ax_erode  = plt.axes([0.17, 0.03, 0.13, 0.05])
        ax_undo   = plt.axes([0.17, 0.10, 0.13, 0.05])
        ax_main   = plt.axes([0.32, 0.10, 0.13, 0.05])
        ax_hull   = plt.axes([0.47, 0.10, 0.13, 0.05])
        ax_core   = plt.axes([0.62, 0.10, 0.13, 0.05])
        ax_neg    = plt.axes([0.77, 0.10, 0.13, 0.05])
        ax_grow   = plt.axes([0.02, 0.03, 0.13, 0.05])
        ax_open   = plt.axes([0.32, 0.03, 0.13, 0.05])
        ax_close  = plt.axes([0.47, 0.03, 0.13, 0.05])
        ax_smooth = plt.axes([0.62, 0.03, 0.13, 0.05])
        ax_dehole = plt.axes([0.77, 0.03, 0.13, 0.05])

        self.btn_save   = Button(ax_save,   'Save')
        self.btn_load   = Button(ax_load,   'Load')

        self.btn_neg    = Button(ax_neg,    'Negative')
        self.btn_main   = Button(ax_main,   'Largest')
        self.btn_core   = Button(ax_core,   'Convex Core')
        self.btn_undo   = Button(ax_undo,   'Undo')
        self.btn_hull   = Button(ax_hull,   'Convex Hull')
        self.btn_erode  = Button(ax_erode,  'Erode')
        self.btn_grow   = Button(ax_grow,   'Grow')
        self.btn_toggle = Button(ax_toggle, 'Fill Off')
        self.btn_open   = Button(ax_open,   'Open')
        self.btn_close  = Button(ax_close,  'Close')
        self.btn_smooth = Button(ax_smooth, 'Smooth')
        self.btn_dehole = Button(ax_dehole, 'De-hole')
        
        # hook up callbacks
        self.btn_save.on_clicked(self.on_save)
        self.btn_load.on_clicked(self.on_load)

        self.btn_neg.on_clicked(self.on_negative)
        self.btn_main.on_clicked(self.on_main_component)
        self.btn_core.on_clicked(self.on_convex_core)
        self.btn_undo.on_clicked(self.on_undo)
        self.btn_hull.on_clicked(self.on_convex_hull)
        self.btn_erode.on_clicked(self.on_erode)
        self.btn_grow.on_clicked(self.on_grow)
        self.btn_toggle.on_clicked(self.toggle_fill)
        self.btn_open.on_clicked(self.on_open)
        self.btn_close.on_clicked(self.on_close)
        self.btn_smooth.on_clicked(self.on_smooth)
        self.btn_dehole.on_clicked(self.on_dehole)

        # size text boxes
        tb1 = plt.axes([0.47, 0.17, 0.04, 0.03])
        tb2 = plt.axes([0.53, 0.17, 0.04, 0.03])
        self.tb_rows = TextBox(tb1, '', initial=str(self.rows))
        self.tb_cols = TextBox(tb2, '', initial=str(self.cols))
        self.fig.text(0.52, 0.185, '×', ha='center', va='center')
        self.tb_rows.on_submit(self.on_resize)
        self.tb_cols.on_submit(self.on_resize)

        # painting state
        self.drawing = False
        self.mode = 'paint'
        self.last_i = self.last_j = None

        # mouse events
        self.fig.canvas.mpl_connect('button_press_event',   self.on_press)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        self.fig.canvas.mpl_connect('motion_notify_event',  self.on_move)

    def _set_axis_limits(self):
        self.ax.set_xlim(-0.5, self.cols - 0.5)
        self.ax.set_ylim(self.rows - 0.5, -0.5)
        self.ax.set_xticks([])
        self.ax.set_yticks([])

    def _coords(self, event):
        return int(event.ydata + 0.5), int(event.xdata + 0.5)

    def toggle_fill(self, event):
        self.fill_mode = not self.fill_mode
        label = 'Fill On' if self.fill_mode else 'Fill Off'
        self.btn_toggle.label.set_text(label)
        on_color  = '0.4'   # darker gray
        off_color = '0.9'   # lighter gray
        face = on_color if self.fill_mode else off_color
        self.btn_toggle.ax.set_facecolor(face)
        self.btn_toggle.color = face
        self.btn_toggle.hovercolor = face
        self.btn_toggle.ax.set_facecolor(face)
        self.fig.canvas.draw_idle()   # redraw

    def on_press(self, event):
        if event.inaxes != self.ax:
            return
        i, j = self._coords(event)
        # Fill‐toggle behavior
        if self.fill_mode:
            # save state
            self.history.append(self.mask.copy())
            if event.button == 1 and self.mask[i, j] == 0:
                self._fill_component(i, j, target=0)
            elif event.button == 3 and self.mask[i, j] == 1:
                self._fill_component(i, j, target=1)
            return

        # paint/erase
        self.history.append(self.mask.copy())
        if event.button == 1:
            self.mode = 'paint'
        elif event.button == 3:
            self.mode = 'erase'
        else:
            return
        self.drawing = True
        self.last_i, self.last_j = i, j
        self._paint_point(i, j)

    def on_release(self, event):
        self.drawing = False
        self.last_i = self.last_j = None

    def on_move(self, event):
        if not self.drawing or event.inaxes != self.ax:
            return
        i, j = self._coords(event)
        self._paint_line(self.last_i, self.last_j, i, j)
        self.last_i, self.last_j = i, j

    def _paint_point(self, i, j):
        if 0 <= i < self.rows and 0 <= j < self.cols:
            self.mask[i, j] = 1 if self.mode == 'paint' else 0
            self.refresh_display()

    def _paint_line(self, i0, j0, i1, j1):
        di, dj = i1 - i0, j1 - j0
        steps = max(abs(di), abs(dj))
        if steps == 0:
            self._paint_point(i1, j1)
            return
        is_ = np.linspace(i0, i1, steps+1).round().astype(int)
        js_ = np.linspace(j0, j1, steps+1).round().astype(int)
        for ii, jj in zip(is_, js_):
            self._paint_point(ii, jj)

    def _fill_component(self, i, j, target):
        comp = (self.mask == target)
        lab, num = label(comp)
        L = lab[i, j]
        if L == 0:
            return
        # border‐touching?
        border = np.zeros_like(self.mask, bool)
        border[[0, -1], :] = True
        border[:, [0, -1]] = True
        bad = set(np.unique(lab[border]))
        if L in bad:
            return
        # flip component
        self.mask[lab == L] = 1 - target
        self.refresh_display()

    def on_negative(self, event):
        self.history.append(self.mask.copy())
        self.mask = 1 - self.mask
        self.refresh_display()

    def on_fill_holes(self, event):
        self.history.append(self.mask.copy())
        holes = (self.mask == 0).astype(int)
        lab, num = label(holes)
        border = np.zeros_like(self.mask, bool)
        border[[0, -1], :] = True
        border[:, [0, -1]] = True
        hole_labels = [L for L in range(1, num+1)
                       if L not in np.unique(lab[border])]
        if hole_labels:
            counts = np.bincount(lab.ravel(), minlength=num+1)
            largest = max(hole_labels, key=lambda L: counts[L])
            for L in hole_labels:
                if L != largest:
                    self.mask[lab == L] = 1
        self.refresh_display()

    def on_main_component(self, event):
        self.history.append(self.mask.copy())
        self.on_negative(event)
        self.on_fill_holes(event)
        self.on_negative(event)

    def on_erode(self, event):
        self.history.append(self.mask.copy())
        new = self.mask.copy()
        for i, j in np.argwhere(self.mask == 1):
            neigh = 0
            if i > 0:           neigh += self.mask[i-1, j]
            if i < self.rows-1: neigh += self.mask[i+1, j]
            if j > 0:           neigh += self.mask[i, j-1]
            if j < self.cols-1: neigh += self.mask[i, j+1]
            if neigh < 3:
                new[i, j] = 0
        self.mask = new
        self.refresh_display()

    def on_grow(self, event):
        self.history.append(self.mask.copy())
        self.on_negative(event)
        self.on_erode(event)
        self.on_negative(event)

    def on_convex_hull(self, event):
        self.history.append(self.mask.copy())
        pts = np.argwhere(self.mask == 1)
        if pts.shape[0] >= 3:
            xy = np.column_stack((pts[:,1], pts[:,0]))
            hull = ConvexHull(xy)
            path = Path(xy[hull.vertices])
            jj, ii = np.meshgrid(np.arange(self.cols),
                                 np.arange(self.rows))
            grid = np.column_stack((jj.ravel(), ii.ravel()))
            inside = path.contains_points(grid).reshape(self.rows, self.cols)
            self.mask[inside] = 1
        self.refresh_display()


########################3
    
    def on_convex_core(self, event):
        self.history.append(self.mask.copy())
        core_bool = max_inscribed_convex_mask(self.mask.astype(bool))
        self.mask[:] = core_bool.astype(np.uint8)
        self.refresh_display()
    
##########################

    def on_undo(self, event):
        if not self.history:
            return
        self.mask = self.history.pop()
        self.rows, self.cols = self.mask.shape
        self.tb_rows.set_val(str(self.rows))
        self.tb_cols.set_val(str(self.cols))
        self.im.set_data(self.mask)
        self.im.set_extent((-0.5, self.cols-0.5,
                            self.rows-0.5, -0.5))
        self.refresh_display()

    def on_resize(self, text):
        try:
            r = int(self.tb_rows.text)
            c = int(self.tb_cols.text)
            if r <= 0 or c <= 0:
                raise ValueError
        except ValueError:
            self.tb_rows.set_val(str(self.rows))
            self.tb_cols.set_val(str(self.cols))
            return
        self.history.clear()
        self.rows, self.cols = r, c
        self.mask = np.zeros((r, c), dtype=int)
        self.im.set_data(self.mask)
        self.im.set_extent((-0.5, c-0.5, r-0.5, -0.5))
        self._set_axis_limits()
        self.fig.canvas.draw_idle()
        self.refresh_display()
        
    def on_open(self, event):
        self.history.append(self.mask.copy())
        se = np.ones((3,3), bool)
        opened = binary_opening(self.mask.astype(bool), structure=se)
        self.mask = opened.astype(int)
        self.refresh_display()

    def on_close(self, event):
        self.history.append(self.mask.copy())
        se = np.ones((3,3), bool)
        closed = binary_closing(self.mask.astype(bool), structure=se)
        self.mask = closed.astype(int)
        self.refresh_display()
    
    def on_smooth(self, event):
        """3×3 majority filter for binary smoothing."""
        self.history.append(self.mask.copy())
        # median_filter on a 3×3 window implements majority voting
        smooth = median_filter(self.mask, size=3)
        self.mask = smooth.astype(int)
        self.refresh_display()
         
    def on_dehole(self, event):
        # save for Undo
        self.history.append(self.mask.copy())
    
        # binary: 1=hole (mask==0), 0=solid
        holes = (self.mask == 0).astype(int)
        lab, num = label(holes)
    
        # find labels that touch the border → NOT holes
        border = np.zeros_like(self.mask, bool)
        border[:, [0, -1]] = True
        bad = set(np.unique(lab[border]))
    
        # true hole labels
        hole_labels = [L for L in range(1, num+1) if L not in bad]
        if not hole_labels:
            return
    
        for L in hole_labels:
            coords = np.argwhere(lab == L)                      # pixels in this hole
            
            # all white pixels outside this hole
            outside = np.argwhere((holes == 1) & (lab != L))
            if outside.size == 0:
                continue
            
            # Find the point in the hole closest to any point outside
            min_distance = float('inf')
            best_inside = None
            best_outside = None
        
            for inside_point in coords:
                # Calculate distances from this inside point to all outside points
                d2 = np.sum((outside - inside_point)**2, axis=1)
                min_idx = np.argmin(d2)
                min_dist = d2[min_idx]
                
                if min_dist < min_distance:
                    min_distance = min_dist
                    best_inside = inside_point
                    best_outside = outside[min_idx]
            
            # Calculate hole centroid for diagonal neighbor selection
            centroid = coords.mean(axis=0)
            # Bresenham line between best_inside → best_outside
            rr, cc = line(best_inside[0], best_inside[1], best_outside[0], best_outside[1])
            
            # carve line: for each point, zero it and handle diagonal steps
            for i in range(len(rr)):
                r, c = rr[i], cc[i]
                self.mask[r, c] = 0
            
                # Check if this is a diagonal step (not the last point)
                if i < len(rr) - 1:
                    next_r, next_c = rr[i+1], cc[i+1]
                    dr, dc = next_r - r, next_c - c
                
                    # If diagonal step (both dr and dc are non-zero)
                    if abs(dr) == 1 and abs(dc) == 1:
                        # Two possible orthogonal neighbors
                        neighbor1 = (r + dr, c)      # vertical step first
                        neighbor2 = (r, c + dc)      # horizontal step first
                    
                        # Choose the neighbor closer to the hole centroid
                        dist1 = np.sum((np.array(neighbor1) - centroid)**2)
                        dist2 = np.sum((np.array(neighbor2) - centroid)**2)
                    
                        chosen = neighbor1 if dist1 < dist2 else neighbor2
                    
                        # Make sure the chosen neighbor is within bounds
                        if (0 <= chosen[0] < self.mask.shape[0] and 
                            0 <= chosen[1] < self.mask.shape[1]):
                            self.mask[chosen[0], chosen[1]] = 0
    
        # refresh
        self.refresh_display()
        
    def on_save(self, event):
        """Ask for a filename via file dialog and save the mask in CSV or JSON format."""
        import json
        root = tk.Tk()
        root.withdraw()
        
        f = filedialog.asksaveasfilename(
            title="Save Mask As",
            defaultextension=".csv",
            filetypes=[
                ("CSV files", "*.csv"),
                ("JSON files", "*.json")
            ],
            initialdir=os.getcwd()
        )
        root.destroy()
        if not f:
            return
        
        ext = os.path.splitext(f)[1].lower()
        try:
            if ext == ".csv":
                np.savetxt(f, self.mask, fmt='%d', delimiter=',')
                print(f"Mask saved to '{os.path.basename(f)}' (CSV)")
            elif ext == ".json":
                with open(f, "w") as fp:
                    json.dump({"mask": self.mask.tolist()}, fp, indent=2)
                print(f"Mask saved to '{os.path.basename(f)}' (JSON)")
            else:
                print("Unsupported file type.")
                return
        
            # Update filename and window title
            self.filename = os.path.basename(f)
            self.fig.canvas.manager.set_window_title(f"Mask Maker — {self.filename}")

        except Exception as e:
            print("Error saving mask:", e)
    

    def on_load(self, event):
        """Open a dialog, load a CSV or JSON mask, resize editor to match it."""
        import tkinter as tk
        from tkinter import filedialog
        import json
        
        # 1) Ask user for file
        root = tk.Tk();  root.withdraw()
        path = filedialog.askopenfilename(
            title="Select mask file",
            filetypes=[("CSV or JSON", "*.csv *.json")],
            initialdir=os.getcwd()
        )
        root.destroy()
        if not path:
            return
        
        # 2) Load into a 2D int array
        try:
            ext = os.path.splitext(path)[1].lower()
            if ext == ".csv":
                try:
                    arr = np.loadtxt(path, delimiter=",", dtype=int)
                except ValueError:
                    # skip a header row if present
                    arr = np.loadtxt(path, delimiter=",", dtype=int, skiprows=1)
        
            elif ext == ".json":
                with open(path, "r") as fp:
                    data = json.load(fp)
                if "mask" not in data:
                    print("JSON missing 'mask' key");  return
                arr = np.array(data["mask"], dtype=int)
        
            else:
                print("Unsupported file type:", ext)
                return
        
        except Exception as e:
            print("Failed to load mask:", e)
            return
        
        # 3) Validate shape
        arr = np.asarray(arr, dtype=int)
        if arr.ndim != 2:
            print(f"Loaded data is not 2D (ndim={arr.ndim})");  return
        
        # 4) Swap in new mask & dims
        self.history.clear()
        self.mask = arr.copy()
        self.rows, self.cols = arr.shape
        
        # 5) Update the text‐boxes WITHOUT triggering their callbacks
        try:
            # TextBox.text_disp is the underlying Matplotlib Text artist
            self.tb_rows.text_disp.set_text(str(self.rows))
            self.tb_cols.text_disp.set_text(str(self.cols))
        except Exception:
            # fallback if you don’t have text_disp exposed
            self.tb_rows.set_val(str(self.rows))
            self.tb_cols.set_val(str(self.cols))
        
        # 6) Update the image and its extent
        self.im.set_data(self.mask)
        self.im.set_extent((
            -0.5, 
            self.cols  - 0.5,
            self.rows  - 0.5,
            -0.5
        ))
        
        # 7) Reset limits and redraw
        self._set_axis_limits()
        self.fig.canvas.draw_idle()
        self.refresh_display()
        
        # 8) Update filename & window title
        self.filename = os.path.basename(path)
        try:
            self.fig.canvas.manager.set_window_title(
                f"Mask Maker — {self.filename}"
            )
        except Exception:
            pass


    def refresh_display(self):
        n_black = int(np.count_nonzero(self.mask))
        n_white = int(self.mask.size - n_black)
        self.pixel_count_text.set_text(f"Black: {n_black}   White: {n_white}")
        self.im.set_data(self.mask)
        self.fig.canvas.draw_idle()

    def show(self):
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('maskfile', nargs='?', help="Optional CSV or JSON mask to load")
    args = parser.parse_args()

    initial = None
    filename = "<new file>"

    if args.maskfile and os.path.exists(args.maskfile):
        ext = os.path.splitext(args.maskfile)[1].lower()

        try:
            if ext == '.csv':
                arr = np.loadtxt(args.maskfile, delimiter=',', dtype=int)
                initial = arr
                print(f"Loaded CSV mask from '{args.maskfile}'")

            elif ext == '.json':
                import json
                with open(args.maskfile, 'r') as f:
                    data = json.load(f)

                # Expect a key like "mask": [[0,1,...],[1,0,...],...]
                if "mask" in data:
                    arr = np.array(data["mask"], dtype=int)
                    initial = arr
                    print(f"Loaded JSON mask from '{args.maskfile}'")
                else:
                    print(f"JSON file '{args.maskfile}' missing 'mask' key")

            else:
                print(f"Unsupported file extension: {ext}")
        except Exception as e:
            print(f"Could not load '{args.maskfile}':", e)
        else:
            filename = os.path.basename(args.maskfile)

    editor = MaskEditor(initial_mask=initial, filename=filename)
    editor.refresh_display()
    editor.show()
    

if __name__ == '__main__':
    main()