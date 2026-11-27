# -*- coding: utf-8 -*-
"""
Laplace2D_gradient_thickness.py v. 3.8
by Bruno Mota
metaBIO lab
Original Laplacian solver by Victor Braga
Gradient integration code originally by Vaishaale Karthick - SGBC-IITM

Computes cortical thickness and gradient-aligned streamlines by solving the
2-D Laplace equation between two nested masks (inner/outer boundaries).  The
resulting potential field defines a smooth foliation of the domain, from which
an equipotential contour is extracted and used as a seed surface for thickness
integration.

Major components:

- Mask utilities
    - load_mask_csv: load binary masks from CSV
    - determine_inner_outer: identify which mask encloses the other
    - build_regions: derive inside / region / outside domains
    - remove_isolated_region_pixels: discard small or topologically isolated
      components (must touch both WM and pial boundaries)
    - remove_corridor_pixels: iteratively detect and remove 1-pixel-wide isthmus
      pixels (exactly 2 region-neighbours on opposite sides in 4-connectivity).
      Such pixels create irremediably degenerate transport problems because
      |∇φ| ≈ 0 there by geometry, not numerics.  After each removal pass,
      components disconnected from either boundary are discarded.

- Laplace solver
    - FreeNodeOperator: the Dirichlet Laplacian restricted to the N free
      pixels in compacted gather form (neighbour index table + RHS carrying
      the boundary values).  Dimension-agnostic; O(N) per application.
    - solve_laplace_2d: Preconditioned Conjugate Gradient on the free-node
      vector; one operator application per iteration; scatter back to the
      (H,W) field at the end.  Same matrix and same converged potential as
      the full-grid formulation of v3.6, at O(N) rather than O(H×W) per
      iteration.  Preconditioner: Jacobi (default) or red-black symmetric
      SOR (the bipartite stencil makes both half-sweeps vectorisable; halves
      the iteration count but costs more per iteration, see docstring).

- Interpolation and gradients
    - bilinear_interp: bilinear interpolation + analytic gradients for (1,C,H,W)
      tensors; handles any number of channels C simultaneously via a single
      F.grid_sample call, enabling vectorised multi-channel sampling
    - precompute_bicubic_nodes: slope-limited C¹ Hermite node derivatives
    - eval_bicubic_hermite: monotone bicubic value + analytic gradients
    - grid_field_interp_with_grad: unified bilinear/bicubic interface

- Gradient field
    - GradientField: dataclass holding ∇φ components, clamped and unclamped
      magnitudes, and bicubic cache.  The unclamped magnitude (gn_raw) is used
      to classify anomalous pixels into two tiers: stalled (|∇φ| < 1e-6,
      direction undefined, harmonic fill applied) and slow-convergence
      (1e-6 ≤ |∇φ| < 1e-4, where the interpolated gradient and the discrete
      φ ordering may disagree, producing back-edges in the transport graph).
    - compute_gradient_field: evaluate ∇φ at every pixel centre; shared across
      all thickness solves to avoid redundant O(H×W) bicubic precomputation

- Thickness computation
    - solve_thickness_field: upwind finite-difference solution of v·∇T = 1,
      v = ±∇φ/|∇φ|, on the compacted vector of region pixels.  Pixels are
      swept in exact causal order: depth in the acyclic graph of forward
      (upstream-in-φ) donor edges, so one sweep solves the forward system
      and only the rare back-edges need iteration (v3.8; replaces the
      64-pixel φ-chunking of v3.4–3.7).  Harmonic fill for stalled pixels;
      half-pixel upstream correction.
    - The three thickness solves (full, pial→medial, WM→medial) run
      sequentially (v3.8); threading was measured to be 3× slower.

- Contour extraction
    - find_contour: marching-squares extraction of the φ = level contour,
      followed by arc-length resampling to produce evenly spaced seed points

- Medial band
    - medial_band: pixels whose centre lies within half a pixel of the φ = 0
      isoline, defined directly from φ: the pixel shares a face with a
      neighbour of opposite sign and is the nearer of the two to the zero
      crossing (|φ_i| ≤ |φ_j|).  Discrete form of |φ| ≤ ½ h |∂φ/∂n|.
      Dimension-agnostic; replaces the v3.4 rasterised-isoline + EDT
      construction.

- Streamline tracing
    - compute_streamlines: fully vectorised batch RK4 tracer.  All N seeds are
      advanced simultaneously: each RK4 stage issues one bilinear_interp call
      for all active seeds together (or one eval_bicubic_hermite call in
      --exact_streamlines mode).  Intermediate positions are stored in a
      preallocated (N, max_steps+2, 2) tensor with no dynamic allocation in
      the inner loop.  Velocity vectors are renormalised to unit magnitude
      to correct bilinear averaging shrinkage.
    - snap_to_region_edge: exact intersection of the final RK4 chord with
      the pixel-edge boundary of the region (half-integer lines), so every
      streamline terminates on the boundary the WM/pial contours are drawn
      on.  Replaces the v3.5 signed-EDT secant approximation.

- Plotting helpers
    - background maps, contour overlays, streamline visualization
    - pial_adjacent_thickness_stats: thickness distribution at pial-adjacent
      pixels of T_w2p (gyral-weighted, since pial arc length oversamples
      gyral crowns)
    - medial_thickness_stats: thickness distribution on the medial band
      (T_w2m + T_p2m), evenly weighted across the sulco-gyral spectrum
    - create_avthickness_bar: draw the average-thickness bar and histogram
      inset from a precomputed (mean, std, vals) tuple; source-agnostic
    - draw_stalled_pixel_diagnostic: two-tier diagnostic plot.  Stalled pixels
      (direction undefined, filled) shown in alien green; slow-convergence
      pixels in light green.  Streamline arc-lengths are mapped through the
      same colormap normalisation as the T_w2p background.
    - export_field_to_stl: export any scalar field as a binary STL mesh
      (z = field value); useful for diagnosing the Laplace solution in 3D.

- Main orchestration
    - load masks → clean corridors → solve Laplace → compute gradient field
      → build medial mask → parallel thickness solves → optional streamlines
      → visualization
    - The thickness map background always shows T_w2p (the full WM→pial solve,
      the only field defined everywhere).  The reported average and histogram
      use the medial distribution by default (--medial_thickness); pass
      --no-medial_thickness for the pial-adjacent measure.
    - Supports --device cpu|cuda|mps for GPU acceleration; all tensor ops are
      already device-agnostic.
"""

import os
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as colors
from matplotlib.collections import LineCollection
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import argparse
import random
import matplotlib.gridspec as gridspec
import struct
from typing import Tuple, Optional
from collections import namedtuple
from dataclasses import dataclass
from skimage import measure


# -------------------------------------------------------------------------
# Mask management
# -------------------------------------------------------------------------

MaskSet = namedtuple("MaskSet", ["outer", "inner", "inside", "region", "outside"])


def load_mask_csv(path: str, device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Load a CSV file with 0/1 (or any non-zero) entries into a (H, W) torch.bool mask.
    Raises if shape is not 2-D after squeeze.
    """
    arr = np.loadtxt(path, delimiter=",")
    mask = (arr != 0)
    t = torch.as_tensor(mask, device=device).to(torch.bool).squeeze()
    if t.ndim != 2:
        raise ValueError(f"Mask must be (H, W) after squeeze; got {tuple(t.shape)}")
    return t


def determine_inner_outer(
    m1: torch.Tensor,
    m2: torch.Tensor,
    device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Return (outer, inner) by containment.
    Raises if neither mask encloses the other.
    """
    def contains(A: torch.Tensor, B: torch.Tensor) -> bool:
        return torch.all(A[B]).item()

    if contains(m1, m2):
        return m1.to(device), m2.to(device)
    if contains(m2, m1):
        return m2.to(device), m1.to(device)
    raise ValueError("Neither mask encloses the other.")


def remove_isolated_region_pixels(
    region: torch.Tensor,
    inner: torch.Tensor,
    outside: torch.Tensor,
    min_size: int = 100,
    require_touch_both: bool = True
) -> torch.Tensor:
    """
    Keep components that are >= min_size and (optionally) touch both the
    WM (inner) and pial (outside) masks.  Remove small or topologically
    isolated islands.

    Parameters
    ----------
    region : (H,W) bool torch.Tensor
        Binary region mask to filter.
    inner : (H,W) bool torch.Tensor
        WM mask (used to test adjacency).
    outside : (H,W) bool torch.Tensor
        Pial/outside mask (used to test adjacency).
    min_size : int
        Minimum pixel count to keep a component.
    require_touch_both : bool
        If True, a kept component must be adjacent to both `inner` and
        `outside` (within a 3x3 neighbourhood).  If False, only size is used.

    Returns
    -------
    kept : (H,W) bool torch.Tensor
        Filtered region mask (same device as input).
    """
    device = region.device
    region_np  = region.cpu().numpy().astype(np.uint8)
    inner_np   = inner.cpu().numpy().astype(np.uint8)
    outside_np = outside.cpu().numpy().astype(np.uint8)

    labeled, n_components = measure.label(region_np, connectivity=1, return_num=True)
    if n_components == 0:
        return region

    kept_mask = np.zeros_like(region_np, dtype=bool)

    # 3×3 neighbourhood offsets for manual dilation
    offsets = [(-1,-1), (-1,0), (-1,1),
               ( 0,-1), ( 0,0), ( 0,1),
               ( 1,-1), ( 1,0), ( 1,1)]
    H, W = region_np.shape

    for lab in range(1, n_components + 1):
        comp      = (labeled == lab)
        comp_size = int(comp.sum())
        if comp_size < min_size:
            continue

        if require_touch_both:
            dil    = np.zeros_like(comp, dtype=bool)
            padded = np.pad(comp, ((1,1),(1,1)), mode='constant', constant_values=False)
            for dy, dx in offsets:
                sy = 1 + dy
                sx = 1 + dx
                dil |= padded[sy:sy+H, sx:sx+W]

            touches_inner   = bool((dil & inner_np).any())
            touches_outside = bool((dil & outside_np).any())
            if not (touches_inner and touches_outside):
                continue

        kept_mask |= comp

    kept      = torch.as_tensor(kept_mask, device=device, dtype=torch.bool)
    n_dropped = int(region.sum().item() - kept.sum().item())
    if n_dropped > 0:
        print(f"Removed {n_dropped} region pixel(s) from small or isolated island(s).")
    return kept


def build_regions(outer: torch.Tensor, inner: torch.Tensor) -> MaskSet:
    """
    Carve the five regions from outer and inner boundary masks.

      inside  = inner              (Dirichlet BC: φ = high_pot)
      region  = outer ∧ ¬inner    (free domain: Laplace equation is solved here)
      outside = ¬outer             (Dirichlet BC: φ = low_pot)
    """
    inside  = inner
    region  = outer & (~inner)
    outside = ~outer
    return MaskSet(outer=outer, inner=inner, inside=inside,
                   region=region, outside=outside)


def _keep_region_connected_to_both(
    region:  torch.Tensor,
    inner:   torch.Tensor,
    outside: torch.Tensor,
) -> torch.Tensor:
    """
    Keep only connected components of `region` that are adjacent (within a
    3×3 neighbourhood) to both `inner` (WM mask) and `outside` (pial exterior).

    Used after each corridor-removal pass to discard fragments that have
    lost connectivity to one or both anatomical boundaries.
    """
    device     = region.device
    region_np  = region.cpu().numpy().astype(np.uint8)
    inner_np   = inner.cpu().numpy().astype(bool)
    outside_np = outside.cpu().numpy().astype(bool)

    labeled, n_comp = measure.label(region_np, connectivity=1, return_num=True)
    if n_comp == 0:
        return region

    struct      = np.ones((3, 3), dtype=bool)
    inner_dil   = ndimage.binary_dilation(inner_np,   structure=struct)
    outside_dil = ndimage.binary_dilation(outside_np, structure=struct)

    kept = np.zeros_like(region_np, dtype=bool)
    for lab in range(1, n_comp + 1):
        comp = labeled == lab
        if (comp & inner_dil).any() and (comp & outside_dil).any():
            kept |= comp

    return torch.as_tensor(kept, device=device, dtype=torch.bool)


def remove_corridor_pixels(
    region:  torch.Tensor,
    inner:   torch.Tensor,
    outside: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """
    Iteratively remove 1-pixel-wide corridor (isthmus) pixels from region.

    A corridor pixel has exactly 2 region-neighbours on *opposite* sides
    in 4-connectivity — top+bottom, or left+right.  Such pixels create an
    irremediably degenerate transport problem: the Laplace potential is
    locally constant in the transverse direction, so |∇φ| ≈ 0 there
    regardless of solver quality.  Any 1D chain of such pixels behaves
    like a 1D Ising model at infinite temperature: no contraction exists
    along the uniform-shift direction and the upwind update never converges.

    Algorithm (iterated until stable):
      1. Detect corridor pixels (vectorised tensor op, O(N)).
      2. Remove them from region.
      3. Discard fragments no longer touching both boundaries.
      4. Repeat from 1 until no corridors remain.

    Termination is guaranteed because the region strictly shrinks each pass.
    Orphaned tips left by corridor removal are discarded by step 3.

    Parameters
    ----------
    region  : (H,W) bool — cortical region to be cleaned
    inner   : (H,W) bool — WM mask (Dirichlet inner boundary)
    outside : (H,W) bool — pial exterior mask (Dirichlet outer boundary)

    Returns
    -------
    cleaned : (H,W) bool — region with corridors and orphaned fragments removed
    n_total : int — total number of pixels removed (corridors + orphans)
    """
    device  = region.device
    cleaned = region.clone()
    n_start = int(cleaned.sum().item())

    pass_idx = 0
    while True:
        pass_idx += 1
        n_before = int(cleaned.sum().item())

        # Neighbour detection via zero-padded shift (border pixels are always
        # in outside_mask and cannot be corridors).
        r_pad = F.pad(
            cleaned.float().unsqueeze(0).unsqueeze(0),
            (1, 1, 1, 1), mode='constant', value=0
        ).squeeze()

        n_up    = r_pad[:-2, 1:-1] > 0.5   # (row-1, col)
        n_down  = r_pad[2:,  1:-1] > 0.5   # (row+1, col)
        n_left  = r_pad[1:-1, :-2] > 0.5   # (row, col-1)
        n_right = r_pad[1:-1, 2:]  > 0.5   # (row, col+1)

        # Vertical corridor: exactly top+bottom, nothing lateral
        v_corr    = cleaned & n_up & n_down & ~n_left & ~n_right
        # Horizontal corridor: exactly left+right, nothing vertical
        h_corr    = cleaned & n_left & n_right & ~n_up & ~n_down
        corridors = v_corr | h_corr

        if not corridors.any():
            break

        n_corr  = int(corridors.sum().item())
        cleaned = cleaned & ~corridors

        # Discard fragments that lost connectivity to either boundary
        cleaned = _keep_region_connected_to_both(cleaned, inner, outside)

        n_removed = n_before - int(cleaned.sum().item())
        print(f"  Corridor pass {pass_idx}: {n_corr} isthmus pixel(s) removed, "
              f"{n_removed - n_corr} orphan(s) discarded.")

    n_total = n_start - int(cleaned.sum().item())
    return cleaned, n_total


# -------------------------------------------------------------------------
# Laplace solver — free-node (compacted) representation
# -------------------------------------------------------------------------

class FreeNodeOperator:
    """
    The discrete Dirichlet Laplace operator restricted to the free nodes,
    stored in compacted (gather) form.

    Let the N free pixels be numbered 0 … N−1 in raster order (`idx`).  For
    the 5-point stencil, the negated Laplacian A = −L acting on a vector u
    over the free nodes reads

        (A·u)_i = diag · u_i − Σ_k u_{nb_k(i)}          k = up, down, left, right

    where diag = 2·Σ_axes 1/h_axis² (= 4 for unit pixels) and the sum runs
    over the stencil neighbours that are themselves free.  A neighbour that
    is a Dirichlet pixel contributes a known value instead; those are moved
    to the right-hand side once, at construction:

        b_i = Σ_{k : nb_k(i) is Dirichlet} w_k · φ_D(nb_k(i))

    so that the system solved is A·u = b with A symmetric positive definite,
    constant diagonal, and −w_k off the diagonal for every free–free edge.
    The matrix is identical to the one the full-grid roll-and-mask version
    applied; only the representation differs.

    Implementation.  `nb` is an (N, 2·ndim) long tensor of flat neighbour
    indices into a padded vector u_pad = [u, 0]: a Dirichlet or out-of-grid
    neighbour points at the trailing zero, so the gather needs no masking.
    `apply` is then 2·ndim gathers of length N plus arithmetic.  Everything
    scales with N (the ribbon), not with the image.

    The class is dimension-agnostic: the stencil is built from `grid.ndim`
    axis shifts, so a (D, H, W) mask gives the 7-point operator unchanged.

    Attributes
    ----------
    idx     : (N, ndim) long — pixel coordinates of each free node
    nb      : (N, 2·ndim) long — padded flat index of each stencil neighbour
    w       : (2·ndim,) float — per-direction weights 1/h_axis²
    diag    : float — constant diagonal of A
    b       : (N,) float — right-hand side carrying the Dirichlet values
    N       : int
    """

    def __init__(
        self,
        inside_mask:  torch.Tensor,
        outside_mask: torch.Tensor,
        high_pot:     float,
        low_pot:      float,
        spacing:      Optional[tuple] = None,
    ):
        device = inside_mask.device
        ndim   = inside_mask.ndim
        shape  = inside_mask.shape

        if spacing is None:
            spacing = (1.0,) * ndim
        if len(spacing) != ndim:
            raise ValueError(f"spacing must have {ndim} entries, got {len(spacing)}")

        free = ~(inside_mask | outside_mask)
        self.free_mask = free
        self.N = N = int(free.sum().item())

        # Flat index of every free pixel, −1 elsewhere; one trailing pad slot
        lin = torch.full(shape, -1, dtype=torch.long, device=device)
        self.idx = free.nonzero(as_tuple=False)                     # (N, ndim)
        lin[tuple(self.idx.T)] = torch.arange(N, device=device)

        # Dirichlet values as a full-grid field (zero on free pixels)
        phi_D = torch.zeros(shape, dtype=torch.float32, device=device)
        phi_D[inside_mask]  = high_pot
        phi_D[outside_mask] = low_pot

        nb_cols = []
        b       = torch.zeros(N, dtype=torch.float32, device=device)
        w_list  = []
        for axis in range(ndim):
            w_axis = 1.0 / float(spacing[axis]) ** 2
            for shift in (+1, -1):
                # Neighbour coordinates; those leaving the grid are clamped
                # and flagged so they read the pad slot.  (Border pixels are
                # always Dirichlet in practice, so this is a safety net.)
                nb_coord = self.idx.clone()
                nb_coord[:, axis] += shift
                in_grid = (nb_coord[:, axis] >= 0) & (nb_coord[:, axis] < shape[axis])
                nb_coord[:, axis] = nb_coord[:, axis].clamp(0, shape[axis] - 1)
                coord_t = tuple(nb_coord.T)

                nb_lin  = lin[coord_t]                               # (N,) −1 if not free
                is_free = (nb_lin >= 0) & in_grid
                nb_cols.append(torch.where(is_free, nb_lin,
                                           torch.full_like(nb_lin, N)))

                # Dirichlet contribution to the RHS
                is_D = in_grid & ~is_free
                b   += torch.where(is_D, w_axis * phi_D[coord_t],
                                   torch.zeros_like(b))
                w_list.append(w_axis)

        self.nb   = torch.stack(nb_cols, dim=1)                       # (N, 2·ndim)
        self.w    = torch.tensor(w_list, dtype=torch.float32, device=device)
        self.diag = float(2.0 * sum(1.0 / float(s) ** 2 for s in spacing))
        self.b    = b
        self._pad = torch.zeros(1, dtype=torch.float32, device=device)

        # Red-black colouring by parity of the coordinate sum.  Every
        # axis-aligned stencil neighbour flips the parity, so the free-node
        # graph is bipartite: A has no red–red or black–black couplings.
        self.red   = (self.idx.sum(dim=1) % 2 == 0)
        self.black = ~self.red

    def apply(self, u: torch.Tensor) -> torch.Tensor:
        """A·u for u of shape (N,)."""
        u_pad = torch.cat([u, self._pad])
        acc   = self.diag * u
        for k in range(self.nb.shape[1]):
            acc = acc - self.w[k] * u_pad[self.nb[:, k]]
        return acc

    def _offdiag(self, u: torch.Tensor) -> torch.Tensor:
        """S·u = Σ_k w_k u_{nb_k}, the (positive) off-diagonal sum, so A = diag·I − S."""
        u_pad = torch.cat([u, self._pad])
        acc   = torch.zeros_like(u)
        for k in range(self.nb.shape[1]):
            acc = acc + self.w[k] * u_pad[self.nb[:, k]]
        return acc

    def jacobi(self, r: torch.Tensor) -> torch.Tensor:
        """Jacobi preconditioner M⁻¹ r = r / diag(A)."""
        return r / self.diag

    def ssor(self, r: torch.Tensor, omega: float = 1.0) -> torch.Tensor:
        """
        Red-black symmetric SOR preconditioner (ω = 1: symmetric Gauss–Seidel).

        With the nodes ordered red first, A = D + L + U where L couples black
        rows to red columns and U = Lᵀ.  The SSOR preconditioner is

            M = [ω(2−ω)]⁻¹ (D + ωL) D⁻¹ (D + ωU),

        symmetric positive definite for 0 < ω < 2, as PCG requires.  Solving
        M z = r on a bipartite graph needs no sequential sweep: a red node's
        neighbours are all black and vice versa, so each half-sweep is one
        vectorised gather over the opposite colour.  Writing S = −(L + U) =
        diag·I − A for the off-diagonal sum,

            y_r = ω(2−ω) r_r / d
            y_b = [ω(2−ω) r_b + ω (S y)_b] / d        (forward: black from red)
            z_b = y_b
            z_r = y_r + ω (S z)_r / d                 (backward: red from black)

        Cost: two off-diagonal gathers, i.e. about two applications of A.
        Measured on cortical ribbons (v3.7): halves the CG iteration count
        at ω = 1 but roughly triples the cost per iteration, so it is not a
        wall-clock improvement over Jacobi for this problem; ω > 1 only
        increases the iteration count.  Kept for use as a multigrid smoother
        and for experimentation; Jacobi is the default.
        """
        d    = self.diag
        c    = omega * (2.0 - omega)
        red  = self.red
        y    = torch.where(red, c * r / d, torch.zeros_like(r))
        Sy   = self._offdiag(y)
        y    = torch.where(red, y, (c * r + omega * Sy) / d)
        Sz   = self._offdiag(torch.where(red, torch.zeros_like(y), y))
        z    = torch.where(red, y + omega * Sz / d, y)
        return z

    def scatter(self, u: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """Write the free-node vector u into the full-grid field phi (in place)."""
        phi[tuple(self.idx.T)] = u
        return phi


def solve_laplace_2d(
    inside_mask:  torch.Tensor,
    outside_mask: torch.Tensor,
    iterations:   int   = 10_000,
    tol:          float = 1e-4,
    high_pot:     float = 1.0,
    low_pot:      float = -1.0,
    spacing:      Optional[tuple] = None,
    precond:      str   = "jacobi",
    omega:        float = 1.0,
):
    """
    Preconditioned Conjugate Gradient (PCG) Laplace solver on the compacted
    free-node vector (v3.7), with Jacobi or red-black SSOR preconditioning.

    Solves A·u = b on the free domain, where A = −L is the discrete
    Dirichlet Laplacian restricted to free nodes (see FreeNodeOperator) and
    b carries the boundary values:
      φ = high_pot  on inside_mask  (WM surface)
      φ = low_pot   on outside_mask (pial surface and exterior)

    Every CG vector has length N = number of free pixels; the image enters
    only through the one-time construction of the operator and the final
    scatter back to the (H, W) field.  The matrix, the iterates and the
    converged potential are the same as in the full-grid formulation of
    v3.6, up to float32 roundoff.

    Stopping criterion: max_i |r_i| / (high_pot − low_pot) < tol, i.e. no
    free pixel differs from its neighbour average by more than tol·span.
    (Identical to v3.6.)

    Args:
        inside_mask : (H,W) bool, Dirichlet φ = high_pot
        outside_mask: (H,W) bool, Dirichlet φ = low_pot
        iterations  : max CG iterations
        tol         : residual tolerance (relative to potential span)
        high_pot    : potential on inside (WM)
        low_pot     : potential on outside (pial)
        spacing     : optional per-axis pixel size; None → unit pixels
        precond     : "jacobi" (default; diagonal scaling, a no-op for the
                      constant-diagonal stencil but the cheapest iteration)
                      or "ssor" (red-black symmetric SOR, see FreeNodeOperator.ssor)
        omega       : SSOR relaxation parameter, 0 < ω < 2 (ignored for jacobi)

    Returns:
        potential : (H,W) float32
        iters     : number of iterations performed
    """
    device = inside_mask.device
    denom  = (high_pot - low_pot) or 1.0

    op = FreeNodeOperator(inside_mask, outside_mask, high_pot, low_pot, spacing)

    if precond == "ssor":
        if not (0.0 < omega < 2.0):
            raise ValueError(f"SSOR requires 0 < omega < 2, got {omega}")
        M_inv = lambda r: op.ssor(r, omega)
    elif precond == "jacobi":
        M_inv = op.jacobi
    else:
        raise ValueError(f"precond must be 'ssor' or 'jacobi', got {precond!r}")

    # Full-grid field with Dirichlet values; free nodes filled at the end
    phi = torch.zeros(inside_mask.shape, dtype=torch.float32, device=device)
    phi[inside_mask]  = high_pot
    phi[outside_mask] = low_pot

    if op.N == 0:
        return phi, 0

    # Initial guess u = 0  →  r = b − A·0 = b
    u = torch.zeros(op.N, dtype=torch.float32, device=device)
    r = op.b.clone()
    z = M_inv(r)
    p = z.clone()
    r_dot_z = torch.dot(r, z)

    it = 0
    if r.abs().max().item() / denom < tol:
        return op.scatter(u, phi), 0

    for it in range(1, iterations + 1):
        Ap  = op.apply(p)
        pAp = torch.dot(p, Ap)
        if pAp.abs().item() < 1e-20:
            break

        alpha = r_dot_z / pAp
        u     = u + alpha * p
        r     = r - alpha * Ap                     # CG residual recurrence

        if r.abs().max().item() / denom < tol:
            break

        z           = M_inv(r)
        r_dot_z_new = torch.dot(r, z)
        beta        = r_dot_z_new / r_dot_z
        p           = z + beta * p
        r_dot_z     = r_dot_z_new

    return op.scatter(u, phi), it


# -------------------------------------------------------------------------
# Interpolation helpers
# -------------------------------------------------------------------------

def bilinear_interp(arr, yq, xq, align_corners=True):
    """
    Bilinear interpolation + analytic gradients for a (1,C,H,W) tensor.

    Handles any number of channels C simultaneously.  F.grid_sample already
    supports multi-channel input; the only change relative to the single-
    channel case is that corner values are indexed with [:] on the channel
    axis, giving (C,N) outputs that broadcast naturally against the (N,)
    fractional offsets fx, fy.

    Parameters
    ----------
    arr          : (1,C,H,W) float tensor — one or more channels
    yq, xq       : (N,) float — query coordinates in pixel units
    align_corners: passed through to F.grid_sample

    Returns
    -------
    vals     : (C,N) — interpolated values for each channel
    dval_dy  : (C,N) — ∂val/∂y  (bilinear finite difference)
    dval_dx  : (C,N) — ∂val/∂x  (bilinear finite difference)

    For single-channel callers (C=1), index [0] to obtain (N,) vectors.
    """
    H, W          = arr.shape[-2:]
    C             = arr.shape[1]
    device, dtype = arr.device, arr.dtype

    gx = 2 * xq / (W - 1) - 1
    gy = 2 * yq / (H - 1) - 1
    coords = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)

    # F.grid_sample handles all C channels at once → (1,C,1,N)
    vals = F.grid_sample(
        arr, coords,
        mode="bilinear",
        align_corners=align_corners,
        padding_mode="border"
    ).view(C, -1)   # (C, N)

    ix = torch.clamp(torch.floor(xq).long(), 0, W - 2)
    iy = torch.clamp(torch.floor(yq).long(), 0, H - 2)

    fx = (xq - ix.to(dtype)).clamp(0.0, 1.0)   # (N,)
    fy = (yq - iy.to(dtype)).clamp(0.0, 1.0)   # (N,)

    # Corner values: (C,N) — all channels simultaneously
    f00 = arr[0, :, iy,     ix    ]
    f10 = arr[0, :, iy,     ix + 1]
    f01 = arr[0, :, iy + 1, ix    ]
    f11 = arr[0, :, iy + 1, ix + 1]

    # fx, fy broadcast (N,) → (C,N) against the (C,N) corner differences
    dval_dx = (f10 - f00) * (1 - fy) + (f11 - f01) * fy   # (C,N)
    dval_dy = (f01 - f00) * (1 - fx) + (f11 - f10) * fx   # (C,N)

    return vals, dval_dy, dval_dx


@dataclass
class BicubicCache:
    dx:  torch.Tensor
    dy:  torch.Tensor
    dxy: torch.Tensor


@dataclass
class GradientField:
    """
    Gradient of the Laplace potential φ, precomputed at every pixel centre.

    Produced by compute_gradient_field; consumed by solve_thickness_field.
    Decoupling this computation from the thickness solver allows the same
    gradient field to be shared across the full solve, the pial-half solve,
    and the WM-half solve, avoiding three redundant O(H×W) bicubic
    precomputations.

    Attributes
    ----------
    gy     : (H,W) float32 — ∂φ/∂y, raw (un-normalised)
    gx     : (H,W) float32 — ∂φ/∂x, raw (un-normalised)
    gn_raw : (H,W) float32 — |∇φ|, NOT clamped; use for tier classification
    gn     : (H,W) float32 — |∇φ|, clamped to ≥ 1e-6; use for velocity
    cache  : BicubicCache or None — Hermite node derivatives; None for bilinear mode

    Two diagnostic tiers based on gn_raw
    -------------------------------------
    gn_raw < 1e-6  : noise-floor — gradient direction is numerically undefined
                     (below bicubic precision; direction is floating-point noise).
                     Harmonic fill is applied to these pixels in the solver.
    1e-6 ≤ gn_raw < 1e-4 : slow-convergence — gradient is real but small
                     (e.g. deep WM concavity where flanking walls partially
                     cancel).  Transport equation is valid, but the
                     interpolated gradient and the discrete φ ordering can
                     disagree there, producing back-edges in the causal
                     graph that the sweep must iterate over
                     (see solve_thickness_field).
    """
    gy:     torch.Tensor
    gx:     torch.Tensor
    gn_raw: torch.Tensor
    gn:     torch.Tensor
    cache:  Optional[BicubicCache]


def precompute_bicubic_nodes(
    grid:           torch.Tensor,
    dirichlet_mask: Optional[torch.Tensor] = None,
) -> BicubicCache:
    """
    Precompute monotone Hermite nodal derivatives for a scalar field.

    dirichlet_mask : optional (H, W) bool tensor marking pixels whose
                     values are Dirichlet-forced (inside | outside).
                     When provided, one-sided differences replace the
                     symmetric FC/Catmull-Rom slope at pixels adjacent
                     to the forced boundary, avoiding the symmetric
                     cancellation that produces zero gradients there.
                     Pass None (default) for the original behaviour.
    """
    G   = F.pad(grid[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    C   = G[1:-1, 1:-1]
    L   = G[1:-1, 0:-2];  R  = G[1:-1, 2:  ]
    U   = G[0:-2, 1:-1];  D  = G[2:  , 1:-1]
    UL  = G[0:-2, 0:-2];  UR = G[0:-2, 2:  ]
    DL  = G[2:  , 0:-2];  DR = G[2:  , 2:  ]

    def fc_slope(a, b):
        nonzero   = (a.abs() > 1e-12) | (b.abs() > 1e-12)
        same_sign = (a * b >= 0)
        hm        = 2.0 * a * b / (a.abs() + b.abs() + 1e-12)
        m_same    = hm * torch.sign(a + b + 1e-12)
        m_diff    = 0.5 * (a + b)          # Catmull-Rom when signs differ
        return torch.where(same_sign & nonzero, m_same, m_diff)

    sL, sR = C - L, R - C
    sU, sD = C - U, D - C

    dx_fc = fc_slope(sL, sR)
    dy_fc = fc_slope(sU, sD)

    if dirichlet_mask is not None:
        dm = F.pad(
            dirichlet_mask.float()[None, None], (1, 1, 1, 1), mode="replicate"
        )[0, 0] > 0.5

        is_L = dm[1:-1, 0:-2]
        is_R = dm[1:-1, 2:  ]
        is_U = dm[0:-2, 1:-1]
        is_D = dm[2:  , 1:-1]

        dx_node = torch.where(
            is_L & is_R,  dx_fc,
            torch.where(is_L, sR,
            torch.where(is_R, sL,
                        dx_fc)))

        dy_node = torch.where(
            is_U & is_D,  dy_fc,
            torch.where(is_U, sD,
            torch.where(is_D, sU,
                        dy_fc)))
    else:
        dx_node = dx_fc
        dy_node = dy_fc

    dxy_raw  = 0.25 * (DR - DL - UR + UL)
    dxy_node = torch.clamp(
        dxy_raw,
        -0.5 * (dx_node.abs() + dy_node.abs()),
        +0.5 * (dx_node.abs() + dy_node.abs()),
    )

    return BicubicCache(dx=dx_node, dy=dy_node, dxy=dxy_node)


def eval_bicubic_hermite(
    grid:  torch.Tensor,
    cache: BicubicCache,
    xq:    torch.Tensor,
    yq:    torch.Tensor,
) -> tuple:
    """
    Evaluate the monotone bicubic Hermite interpolant and its analytic
    gradients at (xq, yq), given precomputed nodal derivatives.
    Cost: O(N) in number of query points.

    grid  : (H, W) float tensor
    cache : BicubicCache from precompute_bicubic_nodes(grid)
    xq,yq : (N,) query coordinates in pixel units
    Returns : (val, dval_dy, dval_dx) each (N,)
    """
    H, W          = grid.shape
    device, dtype = grid.device, grid.dtype
    xq = xq.to(device=device, dtype=dtype)
    yq = yq.to(device=device, dtype=dtype)

    ix = torch.clamp(torch.floor(xq).long(), 0, W - 2)
    iy = torch.clamp(torch.floor(yq).long(), 0, H - 2)
    fx = (xq - ix.to(dtype)).clamp(0.0, 1.0)
    fy = (yq - iy.to(dtype)).clamp(0.0, 1.0)

    f00  = grid     [iy,   ix  ];  f10  = grid     [iy,   ix+1]
    f01  = grid     [iy+1, ix  ];  f11  = grid     [iy+1, ix+1]
    dx00 = cache.dx [iy,   ix  ];  dx10 = cache.dx [iy,   ix+1]
    dx01 = cache.dx [iy+1, ix  ];  dx11 = cache.dx [iy+1, ix+1]
    dy00 = cache.dy [iy,   ix  ];  dy10 = cache.dy [iy,   ix+1]
    dy01 = cache.dy [iy+1, ix  ];  dy11 = cache.dy [iy+1, ix+1]
    dxy00= cache.dxy[iy,   ix  ];  dxy10= cache.dxy[iy,   ix+1]
    dxy01= cache.dxy[iy+1, ix  ];  dxy11= cache.dxy[iy+1, ix+1]

    fx2, fx3 = fx**2, fx**3
    fy2, fy3 = fy**2, fy**3

    h00x  =  2*fx3 - 3*fx2 + 1;   h00xp =  6*fx2 - 6*fx
    h10x  =    fx3 - 2*fx2 + fx;   h10xp =  3*fx2 - 4*fx + 1
    h01x  = -2*fx3 + 3*fx2;        h01xp = -6*fx2 + 6*fx
    h11x  =    fx3 -   fx2;         h11xp =  3*fx2 - 2*fx

    h00y  =  2*fy3 - 3*fy2 + 1;   h00yp =  6*fy2 - 6*fy
    h10y  =    fy3 - 2*fy2 + fy;   h10yp =  3*fy2 - 4*fy + 1
    h01y  = -2*fy3 + 3*fy2;        h01yp = -6*fy2 + 6*fy
    h11y  =    fy3 -   fy2;         h11yp =  3*fy2 - 2*fy

    def contract(hx, hy):
        return (
            f00*hx[0]*hy[0]  + f10*hx[2]*hy[0]  + f01*hx[0]*hy[2]  + f11*hx[2]*hy[2]  +
            dx00*hx[1]*hy[0] + dx10*hx[3]*hy[0] + dx01*hx[1]*hy[2] + dx11*hx[3]*hy[2] +
            dy00*hx[0]*hy[1] + dy10*hx[2]*hy[1] + dy01*hx[0]*hy[3] + dy11*hx[2]*hy[3] +
            dxy00*hx[1]*hy[1]+ dxy10*hx[3]*hy[1]+ dxy01*hx[1]*hy[3]+ dxy11*hx[3]*hy[3]
        )

    hx  = (h00x,  h10x,  h01x,  h11x )
    hxp = (h00xp, h10xp, h01xp, h11xp)
    hy  = (h00y,  h10y,  h01y,  h11y )
    hyp = (h00yp, h10yp, h01yp, h11yp)

    val      = contract(hx,  hy )
    dval_dx  = contract(hxp, hy )
    dval_dy  = contract(hx,  hyp)

    return val, dval_dy, dval_dx


def grid_field_interp_with_grad(arr, y, x, mode="bilinear",
                                padding_mode="border", align_corners=True):

    H, W = arr.shape[-2:]
    device, dtype = arr.device, arr.dtype

    xq = x.to(device=device, dtype=dtype)
    yq = y.to(device=device, dtype=dtype)

    if mode == "bilinear":
        # bilinear_interp returns (C,N); squeeze C=1 to preserve (N,) contract
        vals, dval_dy, dval_dx = bilinear_interp(arr, yq, xq, align_corners=align_corners)
        return vals[0], dval_dy[0], dval_dx[0]

    else:
        grid  = arr[0, 0]
        cache = precompute_bicubic_nodes(grid)
        return eval_bicubic_hermite(grid, cache, xq, yq)


# -------------------------------------------------------------------------
# STL generator where the z coordinate is the field value
# -------------------------------------------------------------------------

def export_field_to_stl(arr, filename_base, mode="bilinear", sub_res=10):
    """
    Export a scalar field to a binary STL surface mesh.

    Parameters
    ----------
    arr : torch.Tensor
        Scalar field of shape (H, W), (1, H, W), or (1, 1, H, W).
    filename_base : str
        Base name for STL file (extension and mode will be appended).
    mode : str
        Interpolation mode: "bilinear" or "bicubic".
    sub_res : int
        Number of subdivisions per pixel in each direction.
    """
    if mode not in ("bilinear", "bicubic"):
        raise ValueError("mode must be 'bilinear' or 'bicubic'")

    if arr.ndim == 2:
        arr = arr.unsqueeze(0).unsqueeze(0)
    elif arr.ndim == 3:
        arr = arr.unsqueeze(0)
    elif arr.ndim != 4:
        raise ValueError(f"Unexpected arr.ndim={arr.ndim}, expected 2, 3, or 4")

    H, W = arr.shape[-2:]
    scale_z = 0.1 * max(H, W)

    ys = np.linspace(0, H - 1, (H - 1) * sub_res + 1)
    xs = np.linspace(0, W - 1, (W - 1) * sub_res + 1)
    Y, X = np.meshgrid(ys, xs, indexing="ij")

    y_t = torch.tensor(Y.ravel(), dtype=torch.float32, device=arr.device)
    x_t = torch.tensor(X.ravel(), dtype=torch.float32, device=arr.device)
    vals, _, _ = grid_field_interp_with_grad(arr, y_t, x_t, mode=mode)

    Z = (vals.cpu().numpy().reshape(Y.shape) + 1.0) * scale_z

    vertices = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    faces = []
    nrows, ncols = Y.shape
    for i in range(nrows - 1):
        for j in range(ncols - 1):
            v0 = i * ncols + j
            v1 = v0 + 1
            v2 = v0 + ncols
            v3 = v2 + 1
            faces.append((v0, v1, v2))
            faces.append((v1, v3, v2))

    filename = f"{filename_base}_{mode}.stl"

    with open(filename, "wb") as f:
        header_text = "Binary STL generated from Laplacian field"
        header = header_text.encode("ascii") + b" " * (80 - len(header_text))
        f.write(header)
        f.write(struct.pack("<I", len(faces)))

        for tri in faces:
            p0, p1, p2 = vertices[list(tri)]
            u = p1 - p0
            v = p2 - p0
            n = np.cross(u, v)
            norm = np.linalg.norm(n)
            n = n / norm if norm != 0 else np.zeros(3)
            f.write(struct.pack("<3f", *n))
            f.write(struct.pack("<3f", *p0))
            f.write(struct.pack("<3f", *p1))
            f.write(struct.pack("<3f", *p2))
            f.write(struct.pack("<H", 0))

    print(f"Binary STL file written to {filename} with {len(faces)} triangles, "
          f"mode={mode}, sub_res={sub_res}, z-scale={scale_z:.1f}")


# -------------------------------------------------------------------------
# Gradient field
# -------------------------------------------------------------------------

def compute_gradient_field(
    potential:   torch.Tensor,
    masks:       MaskSet,
    interp_mode: str = "bicubic",
) -> GradientField:
    """
    Precompute ∂φ/∂y, ∂φ/∂x, and |∇φ| at every pixel centre.

    Uses the monotone bicubic Hermite interpolant (default) or bilinear
    finite differences.  The Dirichlet mask (inside | outside) is forwarded
    to the bicubic node precomputation so that one-sided differences replace
    the symmetric Catmull-Rom slope adjacent to forced-boundary pixels,
    preventing gradient suppression at the WM and pial edges.

    The returned GradientField is shared across all calls to
    solve_thickness_field (full, pial-half, WM-half) so that the O(H×W)
    bicubic precomputation is performed only once.

    Parameters
    ----------
    potential   : (H, W) float32 tensor — Laplace potential φ
    masks       : MaskSet containing inside/outside Dirichlet masks
    interp_mode : "bicubic" (default) or "bilinear"

    Returns
    -------
    GradientField with (gy, gx, gn, cache) on the same device as potential.
    """
    device = potential.device
    H, W   = potential.shape

    dirichlet_mask = masks.inside | masks.outside

    ys_g = torch.arange(H, device=device, dtype=torch.float32)
    xs_g = torch.arange(W, device=device, dtype=torch.float32)
    yg, xg = torch.meshgrid(ys_g, xs_g, indexing="ij")

    if interp_mode == "bicubic":
        cache = precompute_bicubic_nodes(potential, dirichlet_mask=dirichlet_mask)
        _, gy, gx = eval_bicubic_hermite(
            potential, cache, xg.reshape(-1), yg.reshape(-1))
    else:
        cache  = None
        field4 = potential.unsqueeze(0).unsqueeze(0)
        _, gy, gx = grid_field_interp_with_grad(
            field4, yg.reshape(-1), xg.reshape(-1), mode="bilinear")

    gy = gy.reshape(H, W)
    gx = gx.reshape(H, W)

    gn_raw    = torch.sqrt(gy**2 + gx**2)
    near_zero = (gn_raw < 1e-6) & masks.region
    if near_zero.any():
        print(f"Warning: {int(near_zero.sum())} region pixel(s) have "
              f"near-zero |∇φ| (<1e-6); thickness field may be inaccurate there.")

    gn = gn_raw.clamp(min=1e-6)

    return GradientField(gy=gy, gx=gx, gn_raw=gn_raw, gn=gn, cache=cache)


# -------------------------------------------------------------------------
# Thickness field via upwind transport, swept in causal order
# -------------------------------------------------------------------------

def solve_thickness_field(
    potential:   torch.Tensor,
    masks:       MaskSet,
    grad_field:  GradientField,
    voxel_size:  float = 1.0,
    max_iters:   int   = 100,
    tol:         float = 1e-4,
    inward:      bool  = False,
    label:       str   = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Solve  v·∇T = 1,  T = 0 on the upstream boundary,  v = ±∇φ/|∇φ|,
    by first-order upwind differences swept in exact causal order (v3.8).

    Discretisation
    --------------
    At a region pixel i with unit velocity (v_y, v_x), the upwind donor along
    y is the neighbour at y−1 if v_y > 0, else at y+1, with weight |v_y|;
    likewise along x.  Then

        T_i = ( |v_y| T_{d_y} + |v_x| T_{d_x} + h ) / ( |v_y| + |v_x| ),

    a donor outside the region contributing T = 0 (the upstream boundary).
    This is the same scheme as in earlier versions.

    Causal order
    ------------
    The donors define a directed graph on the region.  An edge i → d is
    *forward* if the donor is upstream in φ (φ_d > φ_i for WM→pial flow,
    φ_d < φ_i for pial→WM).  The forward graph is acyclic, since φ strictly
    orders it, so every pixel has a well-defined depth

        depth_i = 1 + max over forward donors of depth_d,

    with depth 0 for pixels whose forward donors are all on the boundary.
    Pixels are swept level by level in increasing depth; within a level the
    pixels are mutually independent and are updated in one vectorised call.
    By construction every forward donor is final before its dependant is
    visited, so one sweep solves the forward system exactly.  The number of
    levels is of the order of the ribbon thickness in pixels (not N/64 as in
    the chunked heuristic of v3.4–3.7, which also broke causality inside
    each chunk).

    Back-edges — a donor *downstream* in φ — arise only where a velocity
    component is at noise level and the discrete φ along that axis is
    non-monotone.  They are few (≲1% of edges in practice) and their weights
    are usually tiny.  They are taken from the previous sweep, so the
    iteration converges geometrically with ratio at most the largest
    relative back-edge weight.  Pixels where that ratio is large are the
    "slow-convergence" tier of the diagnostics: the interpolated gradient and
    the discrete φ ordering disagree there.

    Representation
    --------------
    All work is done on the compacted vector of N region pixels: T is (N,),
    donors are (N,) index arrays into T padded with one trailing zero that
    stands for every boundary donor.  The (H, W) grid appears only at the
    final scatter.

    Post-processing
    ---------------
    Stalled pixels (|∇φ| < 1e-6): the transport direction is undefined, and
    T is replaced by the iterated 4-neighbour average (harmonic fill), the
    correct limit when the advection coefficient vanishes.

    Half-pixel correction: the scheme seeds T = 0 at boundary pixel centres;
    subtracting h/2 moves the datum to the boundary edge.  In the medial sum
    T_p2m + T_w2m both halves carry the correction, i.e. one full voxel for
    the two boundary edges.

    Parameters
    ----------
    potential   : (H,W) float32 — Laplace potential φ
    masks       : MaskSet (region, inside, outside)
    grad_field  : precomputed GradientField, shared across the three solves
    voxel_size  : physical size of one pixel (h)
    max_iters   : maximum number of sweeps
    tol         : convergence threshold on max |ΔT| between sweeps
    inward      : False → v = −∇φ/|∇φ| (WM→pial);  True → v = +∇φ/|∇φ| (pial→WM)
    label       : prefix for printed output

    Returns
    -------
    T        : (H,W) float32 thickness field (zero outside region)
    vel_grid : (1,2,H,W) float32 unit velocity field [vy, vx]
    """
    device = potential.device
    H, W   = potential.shape
    pfx    = f"[{label}] " if label else ""

    region = masks.region

    # ------------------------------------------------------------------
    # 1. Unit velocity field (full grid; also returned for the streamlines)
    # ------------------------------------------------------------------
    sign = 1.0 if inward else -1.0
    vy   = sign * grad_field.gy / grad_field.gn
    vx   = sign * grad_field.gx / grad_field.gn
    vel_grid = torch.stack([vy, vx], dim=0).unsqueeze(0)          # (1,2,H,W)

    # ------------------------------------------------------------------
    # 2. Compact the region: pixel coordinates, flat numbering, pad slot
    # ------------------------------------------------------------------
    idx = region.nonzero(as_tuple=False)                           # (N, 2)
    N   = idx.shape[0]
    T_grid = torch.zeros((H, W), dtype=torch.float32, device=device)
    if N == 0:
        return T_grid, vel_grid

    y, x = idx[:, 0], idx[:, 1]
    lin  = torch.full((H, W), -1, dtype=torch.long, device=device)
    lin[y, x] = torch.arange(N, device=device)
    PAD  = N                                   # index of the trailing T = 0 slot

    def flat(yy, xx):
        """Flat index of pixel (yy, xx), or PAD if it is not in the region.
        Out-of-grid coordinates clamp onto a border pixel, which is always
        outside the region (outside_mask covers the border), hence PAD."""
        f = lin[yy.clamp(0, H - 1), xx.clamp(0, W - 1)]
        return torch.where(f >= 0, f, torch.full_like(f, PAD))

    # ------------------------------------------------------------------
    # 3. Upwind donors and weights
    # ------------------------------------------------------------------
    vy_i, vx_i = vy[y, x], vx[y, x]
    wy, wx     = vy_i.abs(), vx_i.abs()
    denom      = (wy + wx).clamp(min=1e-12)

    don_y = flat(torch.where(vy_i > 0, y - 1, y + 1), x)
    don_x = flat(y, torch.where(vx_i > 0, x - 1, x + 1))
    # A zero-weight donor carries nothing and must not create an edge
    don_y = torch.where(wy > 0, don_y, torch.full_like(don_y, PAD))
    don_x = torch.where(wx > 0, don_x, torch.full_like(don_x, PAD))

    # ------------------------------------------------------------------
    # 4. Depth over forward edges; level partition
    # ------------------------------------------------------------------
    # "Upstream" means higher φ for WM→pial flow and lower φ for pial→WM;
    # flipping the sign of φ for the inward solve lets one comparison serve.
    phi_i   = (-1.0 if inward else 1.0) * potential[y, x]
    phi_pad = torch.cat([phi_i, torch.tensor([float("inf")], device=device)])   # PAD is upstream of everything
    fwd_y   = phi_pad[don_y] > phi_i
    fwd_x   = phi_pad[don_x] > phi_i
    don_y_f = torch.where(fwd_y, don_y, torch.full_like(don_y, PAD))
    don_x_f = torch.where(fwd_x, don_x, torch.full_like(don_x, PAD))

    depth = torch.zeros(N + 1, dtype=torch.long, device=device)
    depth[PAD] = -1
    for _ in range(N + 1):                     # acyclic ⇒ terminates in ≤ max depth + 1 passes
        new = 1 + torch.maximum(depth[don_y_f], depth[don_x_f])
        if torch.equal(new, depth[:N]):
            break
        depth[:N] = new
    n_levels = int(depth[:N].max().item()) + 1

    order  = torch.argsort(depth[:N])
    ends   = torch.cumsum(torch.bincount(depth[:N], minlength=n_levels), dim=0).tolist()
    starts = [0] + ends[:-1]
    levels = [order[s:e] for s, e in zip(starts, ends)]

    back   = ((~fwd_y) & (don_y < N)) | ((~fwd_x) & (don_x < N))
    n_back = int(back.sum().item())
    if n_back:
        w_back = torch.cat([(wy / denom)[(~fwd_y) & (don_y < N)],
                            (wx / denom)[(~fwd_x) & (don_x < N)]])
        print(f"{pfx}{N} pixels, {n_levels} causal levels, {n_back} back-edge(s) "
              f"(max relative weight {w_back.max().item():.2f}).")
    else:
        print(f"{pfx}{N} pixels, {n_levels} causal levels, no back-edges.")

    # ------------------------------------------------------------------
    # 5. Level-ordered sweeps
    # ------------------------------------------------------------------
    T = torch.zeros(N + 1, dtype=torch.float32, device=device)     # T[PAD] stays 0
    for it in range(1, max_iters + 1):
        T_old = T[:N].clone()
        for sl in levels:
            T[sl] = (wy[sl] * T[don_y[sl]] + wx[sl] * T[don_x[sl]] + voxel_size) / denom[sl]
        diff = (T[:N] - T_old).abs().max().item()
        if diff < tol:
            print(f"{pfx}Thickness field converged in {it} sweep(s).")
            break
    else:
        print(f"{pfx}Warning: thickness field did not converge after "
              f"{max_iters} sweeps (last Δ={diff:.3e}).")

    # ------------------------------------------------------------------
    # 6. Harmonic fill for stalled pixels (|∇φ| below the noise floor)
    # ------------------------------------------------------------------
    _NOISE_FLOOR = 1e-6                        # matches the gn clamp in compute_gradient_field
    stalled = (grad_field.gn_raw[y, x] < _NOISE_FLOOR).nonzero().flatten()
    if stalled.numel():
        print(f"{pfx}Harmonic fill: {stalled.numel()} stalled pixel(s) "
              f"(|∇φ| < {_NOISE_FLOOR:.0e}); replacing upwind value with 4-neighbour average.")
        sy, sx = y[stalled], x[stalled]
        nb = torch.stack([flat(sy - 1, sx), flat(sy + 1, sx),
                          flat(sy, sx - 1), flat(sy, sx + 1)], dim=1)   # (S, 4); PAD reads 0
        for fill_it in range(1, 501):
            T_prev      = T[stalled].clone()
            T[stalled]  = T[nb].mean(dim=1)
            if (T[stalled] - T_prev).abs().max().item() < tol:
                print(f"{pfx}  Fill converged in {fill_it} pass(es).")
                break
        else:
            print(f"{pfx}  Warning: harmonic fill did not converge in 500 passes.")

    # ------------------------------------------------------------------
    # 7. Scatter to the grid with the half-pixel upstream correction
    # ------------------------------------------------------------------
    T_grid[y, x] = (T[:N] - 0.5 * voxel_size).clamp(min=0.0)
    return T_grid, vel_grid


# -------------------------------------------------------------------------
# Medial band
# -------------------------------------------------------------------------

def medial_band(potential: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """
    Pixels whose centre lies within half a pixel of the φ = 0 isoline.

    A pixel i belongs to the band if it shares a face with a neighbour j of
    opposite sign and is the nearer of the two to the zero crossing:

        sign(φ_i) ≠ sign(φ_j)   and   |φ_i| ≤ |φ_j|

    The second condition is equivalent to |φ_i| ≤ ½ |φ_i − φ_j|, the discrete
    form of |φ| ≤ ½ h |∂φ/∂n|, so the band is ~1 pixel wide.  Pixels with
    φ = 0 exactly are included; ties (|φ_i| = |φ_j|) put both pixels in the
    band, both being at distance exactly ½.

    The construction uses φ directly, not a rasterised contour, and is
    dimension-agnostic: it works unchanged for (H, W) and (D, H, W).
    torch.roll wraps at the borders, which is harmless because border
    pixels lie in outside_mask and are therefore never in `region`.

    Parameters
    ----------
    potential : (H, W) float — Laplace potential φ
    region    : (H, W) bool  — cortical region (free domain)

    Returns
    -------
    band : (H, W) bool — medial band restricted to `region`
    """
    phi  = potential
    aphi = phi.abs()
    band = (phi == 0.0)
    for dim in range(phi.ndim):
        for shift in (1, -1):
            phi_j  = torch.roll(phi,  shift, dims=dim)
            aphi_j = torch.roll(aphi, shift, dims=dim)
            band  |= (phi * phi_j < 0) & (aphi <= aphi_j)
    return band & region


# -------------------------------------------------------------------------
# Exact chord / pixel-edge intersection
# -------------------------------------------------------------------------

def snap_to_region_edge(
    y_in:   torch.Tensor,
    x_in:   torch.Tensor,
    y_out:  torch.Tensor,
    x_out:  torch.Tensor,
    region: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact first intersection of the chord p_in → p_out with the boundary of
    `region`, for M chords at once.

    Geometry.  Pixel (i, j) occupies the closed square
    [i−½, i+½] × [j−½, j+½]; the boundary of `region` is therefore a union of
    axis-aligned segments lying on half-integer lines.  A straight chord
    crosses the line y = i+½ (or x = j+½) at a single parameter
    t = (line − coord)/d, so every candidate crossing is available in closed
    form.  The chord leaves the region at the smallest t ∈ [0, 1] for which
    the pixel entered on the far side of the crossed line is not in `region`.
    The returned point lies on that boundary segment to floating-point
    precision.

    Which lines to test.  Along one axis the chord spans |d| ≤ L pixels and
    crosses at most ⌈L⌉ + 1 half-integer lines (it may start just before one
    and end just after another).  Lines are enumerated outward from p_in in
    the direction of travel: first = nearest half-integer line ahead of
    coord, then first + k·sign(d), k = 0 … K−1, with K = ⌈max|d|⌉ + 1.
    Both axes are tested; crossings sharing the same t (a chord through a
    pixel corner) are resolved by the strict-minimum test, and a diagonal
    exit (two lines crossed, the intermediate pixel in region) is handled
    because each candidate is tested against the pixel it actually enters.

    Preconditions.  p_in rounds to a pixel in `region`; p_out rounds to a
    pixel not in `region` (this is how callers detect an exit).  Under those
    conditions at least one candidate succeeds and the fallback t = 1 is
    never taken.

    Parameters
    ----------
    y_in, x_in   : (M,) float — last position inside the region
    y_out, x_out : (M,) float — first position outside the region
    region       : (H, W) bool

    Returns
    -------
    y_hit, x_hit : (M,) float — intersection with the region boundary
    """
    H, W   = region.shape
    dy, dx = y_out - y_in, x_out - x_in
    one    = torch.ones_like(dy)

    L = max(float(dy.abs().max().item()), float(dx.abs().max().item()), 0.0)
    K = int(np.ceil(L)) + 1

    t_best = one.clone()    # fallback: p_out itself (unreachable under preconditions)

    # (coord along axis, displacement along axis, coord along other axis,
    #  displacement along other axis, axis index)
    for coord, d, ocoord, od, axis in ((y_in, dy, x_in, dx, 0),
                                        (x_in, dx, y_in, dy, 1)):
        step  = torch.sign(d)                                   # 0 where d == 0
        safe  = torch.where(d == 0, one, d)                     # avoid 0/0
        first = torch.where(step > 0,
                            torch.floor(coord + 0.5) + 0.5,     # next line above
                            torch.ceil (coord - 0.5) - 0.5)     # next line below
        for k in range(K):
            line  = first + k * step
            t     = (line - coord) / safe
            valid = (d != 0) & (t >= 0.0) & (t <= 1.0)

            # Pixel entered beyond the crossed line
            c_ent = line + 0.5 * step               # centre coord along `axis`
            o_ent = ocoord + t * od                 # position along other axis
            if axis == 0:
                iy = c_ent.round().long().clamp(0, H - 1)
                ix = o_ent.round().long().clamp(0, W - 1)
            else:
                iy = o_ent.round().long().clamp(0, H - 1)
                ix = c_ent.round().long().clamp(0, W - 1)
            exits = ~region[iy, ix]

            cand   = valid & exits & (t < t_best)
            t_best = torch.where(cand, t, t_best)

    return y_in + t_best * dy, x_in + t_best * dx


# -------------------------------------------------------------------------
# Streamline tracing — vectorised batch implementation
# -------------------------------------------------------------------------

def compute_streamlines(seeds, potential, T_w2p, masks, cache,
                        vel_grid, step_h: float = 0.5,
                        max_steps: int = 2000, exact: bool = False):
    """
    Compute all streamlines in a single vectorised batch pass.

    All N seeds are advanced simultaneously: each RK4 stage issues one
    bilinear_interp call (or one eval_bicubic_hermite call in exact mode)
    for all currently active seeds together.

    Parameters
    ----------
    seeds       : (N,2) array-like of seed coordinates (y,x)
    potential   : (H,W) float32 — Laplace potential (used in exact mode)
    T_w2p     : (H,W) float32 — thickness field (unused; kept for API compat)
    masks       : MaskSet — region mask used for termination detection
    cache       : BicubicCache or None — required when exact=True
    vel_grid    : (1,2,H,W) precomputed unit velocity grid; used when exact=False
    step_h      : RK4 step size in pixels
    max_steps   : maximum steps per half-streamline
    exact       : if True, use per-step C¹ bicubic evaluation (requires cache);
                  if False (default), use bilinear vel_grid interpolation

    Termination
    -----------
    A seed is deactivated the first time its RK4 position rounds to a pixel
    outside masks.region.  The final vertex is the exact intersection of the
    last chord with the pixel-edge boundary of the region
    (snap_to_region_edge), so every streamline ends on the same boundary the
    WM/pial contours are drawn on (find_contours at level 0.5 on the masks).

    Returns
    -------
    lines : list of N numpy arrays, each (N_i, 2) — one path per seed
    """
    device = potential.device
    H, W   = potential.shape
    grid   = potential   # alias used by eval_bicubic_hermite

    seeds_t = torch.as_tensor(np.asarray(seeds), device=device, dtype=torch.float32)
    N       = seeds_t.shape[0]
    if N == 0:
        return []

    y0_all = seeds_t[:, 0]   # (N,)
    x0_all = seeds_t[:, 1]   # (N,)

    # ------------------------------------------------------------------
    # Velocity mode
    # ------------------------------------------------------------------
    use_grid = (vel_grid is not None) and not exact
    if exact and cache is None:
        print("Warning: --exact_streamlines requires a bicubic cache; "
              "falling back to vel_grid interpolation.")
        use_grid = vel_grid is not None
    vel_grid_dev = vel_grid.to(device=device, dtype=torch.float32) if use_grid else None

    # ------------------------------------------------------------------
    # Vectorised velocity sampler — processes M seeds at once
    # ------------------------------------------------------------------
    def _sample_vel(yq, xq):
        if use_grid:
            vals, _, _ = bilinear_interp(vel_grid_dev, yq, xq)   # (2,M)
            vy_s, vx_s = vals[0], vals[1]
            mag = torch.sqrt(vy_s**2 + vx_s**2).clamp(min=1e-12)
            return vy_s / mag, vx_s / mag
        else:
            _, gy, gx = eval_bicubic_hermite(grid, cache, xq, yq)
            gn = torch.sqrt(gy**2 + gx**2).clamp(min=1e-12)
            return -gy / gn, -gx / gn

    def _rk4_batch(yq, xq, sign):
        vy1, vx1 = _sample_vel(yq, xq)
        y2 = yq + sign * 0.5 * step_h * vy1;  x2 = xq + sign * 0.5 * step_h * vx1
        vy2, vx2 = _sample_vel(y2, x2)
        y3 = yq + sign * 0.5 * step_h * vy2;  x3 = xq + sign * 0.5 * step_h * vx2
        vy3, vx3 = _sample_vel(y3, x3)
        y4 = yq + sign * step_h * vy3;         x4 = xq + sign * step_h * vx3
        vy4, vx4 = _sample_vel(y4, x4)
        dy = sign * step_h / 6.0 * (vy1 + 2*vy2 + 2*vy3 + vy4)
        dx = sign * step_h / 6.0 * (vx1 + 2*vx2 + 2*vx3 + vx4)
        return dy, dx

    def _in_region(yq, xq):
        yi = yq.round().long().clamp(0, H - 1)
        xi = xq.round().long().clamp(0, W - 1)
        return masks.region[yi, xi]   # (M,) bool

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # _sweep: advance all N seeds one step at a time in a given direction.
    #
    # Storage: preallocated (N, max_steps+2, 2) float32 tensor.  Each seed
    # has its own write counter n_pts[i]; pts[i, n_pts[i], :] is the next
    # free slot.  Advanced indexing (pts[idx, n_pts[idx], :] = values) writes
    # all active seeds in one tensor op — no Python loop over seeds.
    #
    # Termination: when a seed exits the region it is deactivated by clearing
    # active[seed_idx] and its last chord is cut exactly at the region's
    # pixel-edge boundary (snap_to_region_edge).  n_pts is read before
    # incrementing because the index must point to the current free slot.
    # ------------------------------------------------------------------
    def _sweep(y_start, x_start, sign):
        pts    = torch.zeros(N, max_steps + 2, 2, device=device, dtype=torch.float32)
        n_pts  = torch.zeros(N, dtype=torch.long, device=device)
        y      = y_start.clone()
        x      = x_start.clone()
        active = torch.ones(N, dtype=torch.bool, device=device)
        all_idx = torch.arange(N, device=device)

        for _ in range(max_steps):
            if not active.any():
                break

            act_idx  = all_idx[active]          # (M,) global seed indices
            ya, xa   = y[act_idx], x[act_idx]

            dy, dx   = _rk4_batch(ya, xa, sign)
            ya_new   = ya + dy
            xa_new   = xa + dx

            still_in = _in_region(ya_new, xa_new)   # (M,) bool

            # Seeds exiting the region — record exact boundary intersection
            if (~still_in).any():
                ex_gl          = act_idx[~still_in]
                ya_ex, xa_ex   = ya[~still_in], xa[~still_in]
                ye_n,  xe_n    = snap_to_region_edge(
                    ya_ex, xa_ex,
                    ya_new[~still_in], xa_new[~still_in],
                    masks.region)
                n_ex = n_pts[ex_gl]
                pts[ex_gl, n_ex, 0] = ye_n
                pts[ex_gl, n_ex, 1] = xe_n
                n_pts[ex_gl] += 1

            # Seeds continuing — record new position and advance
            if still_in.any():
                cont_gl = act_idx[still_in]
                yc, xc  = ya_new[still_in], xa_new[still_in]
                n_cont  = n_pts[cont_gl]         # snapshot before increment: current write slot
                pts[cont_gl, n_cont, 0] = yc
                pts[cont_gl, n_cont, 1] = xc
                n_pts[cont_gl] += 1
                y[cont_gl] = yc
                x[cont_gl] = xc

            active[act_idx[~still_in]] = False   # deactivate seeds that just exited

        return pts, n_pts

    # ------------------------------------------------------------------
    # Trace both arms and assemble: pial-arm (reversed) + seed + WM-arm.
    # vel_grid stores v = −∇φ/|∇φ| (pial-pointing); negating gives the
    # WM-pointing direction, so sign=−1 → WM-ward, sign=+1 → pial-ward.
    # ------------------------------------------------------------------
    pts_fwd, n_fwd = _sweep(y0_all, x0_all, sign=-1.0)   # WM-ward arm
    pts_bwd, n_bwd = _sweep(y0_all, x0_all, sign=+1.0)   # pial-ward arm

    seed_col = torch.stack([y0_all, x0_all], dim=1).unsqueeze(1)   # (N,1,2)
    lines    = []
    for i in range(N):
        bwd_rev = pts_bwd[i, :n_bwd[i]].flip(0)
        fwd     = pts_fwd[i, :n_fwd[i]]
        lines.append(torch.cat([bwd_rev, seed_col[i], fwd], dim=0).cpu().numpy())
    return lines


# -------------------------------------------------------------------------
# Contour extraction
# -------------------------------------------------------------------------

def find_contour(
    potential: torch.Tensor,
    level: float = 0.0,
    n_points: int = 200,
) -> torch.Tensor:
    """
    Fast closed contour extraction using marching squares + arc-length
    resampling.

    Returns:
        pts : (n_points, 2) tensor of (y, x)
    """
    device  = potential.device
    pot_np  = potential.detach().cpu().numpy()

    pad     = 1
    pot_pad = np.pad(pot_np, pad_width=pad, mode="edge")

    contours = measure.find_contours(pot_pad, level=level)

    if len(contours) == 0:
        return torch.zeros((0, 2), dtype=torch.float32, device=device)

    contour  = max(contours, key=lambda c: c.shape[0])
    contour -= pad

    pts = contour.astype(np.float32)

    diffs  = np.diff(pts, axis=0)
    seglen = np.sqrt((diffs**2).sum(axis=1))
    cumlen = np.concatenate([[0], np.cumsum(seglen)])
    total  = cumlen[-1]

    if total == 0:
        return torch.zeros((0, 2), dtype=torch.float32, device=device)

    target  = np.linspace(0, total, n_points)
    new_pts = np.zeros((n_points, 2), dtype=np.float32)
    for i in range(2):
        new_pts[:, i] = np.interp(target, cumlen, pts[:, i])

    return torch.tensor(new_pts, dtype=torch.float32, device=device)


def extract_mask_boundary_contour(
    mask:     torch.Tensor,
    n_points: int = 100,
) -> torch.Tensor:
    """
    Robust contour extraction using marching squares via skimage.measure.find_contours.

    Returns (n_points, 2) tensor of (y, x) pixel coordinates.
    """
    device = mask.device
    H, W   = mask.shape

    fmask    = mask.to(torch.float32).cpu().numpy()
    contours = measure.find_contours(fmask, level=0.5,
                                     fully_connected='high',
                                     positive_orientation='low')

    if not contours:
        return torch.zeros((0, 2), dtype=torch.float32, device=device)

    longest = max(contours, key=lambda c: c.shape[0])

    if not np.allclose(longest[0], longest[-1]):
        longest = np.vstack([longest, longest[0]])

    diffs  = np.diff(longest, axis=0)
    seglen = np.sqrt((diffs**2).sum(axis=1))
    cum    = np.concatenate([[0.0], np.cumsum(seglen)])
    total  = cum[-1]

    if total == 0 or n_points <= 0:
        pts = longest[:1]
    else:
        target_s = np.linspace(0.0, total, n_points + 1)[:-1]
        pts = []
        j = 0
        for s in target_s:
            while j < len(cum) - 2 and cum[j+1] < s:
                j += 1
            seg_d = cum[j+1] - cum[j]
            if seg_d <= 1e-12:
                p = longest[j].copy()
            else:
                t = (s - cum[j]) / seg_d
                p = (1.0 - t) * longest[j] + t * longest[j+1]
            pts.append(p)
        pts = np.vstack(pts)

    return torch.as_tensor(pts, dtype=torch.float32, device=device)


# -------------------------------------------------------------------------
# Plotting helpers
# -------------------------------------------------------------------------

def plot_background(ax, potential_np, domain_mask_np,
                    cmap='coolwarm', cbar_label='Potential',
                    add_colorbar=True):
    """
    Show scalar field with domain mask; mask regions black.
    Both arguments must be numpy arrays; callers should call .cpu().numpy()
    on any torch tensors before passing here.
    If add_colorbar=False, no colorbar is drawn (caller can add it manually).
    """
    img = np.where(domain_mask_np, potential_np, np.nan)
    im  = ax.imshow(img, cmap=cmap, origin='lower', interpolation='nearest')

    if add_colorbar:
        plt.colorbar(im, ax=ax, label=cbar_label, fraction=0.046, pad=0.04)

    black_mask = np.where(domain_mask_np, np.nan, 0.0)
    ax.imshow(black_mask, cmap='gray', origin='lower', interpolation='nearest')
    return im


def plot_contour(ax, contour_pts, color='yellow', lw=1.5, alpha=0.9):
    """Overlay equipotential contour as a closed loop."""
    if contour_pts.ndim == 2 and contour_pts.shape[0] > 1:
        pts = np.concatenate([contour_pts, contour_pts[:1]], axis=0)
        ax.plot(pts[:, 1], pts[:, 0], color=color, lw=lw, alpha=alpha)


def draw_contours(ax, wm_contour, pial_contour, contours, show_levels=True):
    plot_contour(ax, pial_contour.cpu().numpy(), color='white', lw=0.6)
    plot_contour(ax, wm_contour.cpu().numpy(),   color='white', lw=0.6)

    if show_levels:
        gold = '#FFD700'
        for lev, pts in contours.items():
            if pts.numel() > 0:
                plot_contour(ax, pts.cpu().numpy(), color=gold, lw=1.0)


def draw_potential(
    ax,
    potential,
    masks,
    wm_contour,
    pial_contour,
    contours,
    lines: Optional[list] = None,
    linewidth: float = 1.0,
):
    """
    Draw the Laplace potential field with gradient streamlines overlaid in black.

    Parameters
    ----------
    lines : precomputed list of (N_i,2) numpy arrays from compute_streamlines
    """
    im = plot_background(ax, potential.cpu().numpy(), masks.region.cpu().numpy(),
                         cmap='coolwarm', add_colorbar=False)
    if lines:
        for pts in lines:
            ax.plot(pts[:, 1], pts[:, 0], color='black', linewidth=linewidth)
    draw_contours(ax, wm_contour, pial_contour, contours, show_levels=True)
    return im


def draw_thickness(
    ax,
    T_w2p,
    masks,
    wm_contour,
    pial_contour,
    contours,
    lines: Optional[list] = None,
    linewidth: float = 1.0,
    cmap_name: str = 'viridis',
):
    """
    Draw the thickness field with gradient streamlines colour-coded by arc-length.

    Streamline arc-lengths are normalised using the background image's own
    matplotlib Normalize (im.norm), so each line reaches the pial surface at
    exactly the same colour as the T field pixel behind it.

    Parameters
    ----------
    lines : precomputed list of (N_i,2) numpy arrays from compute_streamlines
    """
    im = plot_background(ax, T_w2p.cpu().numpy(), masks.region.cpu().numpy(),
                         cmap=cmap_name, add_colorbar=False)
    if lines:
        lengths = np.array(
            [np.sqrt(((p[1:] - p[:-1])**2).sum(axis=1)).sum() for p in lines],
            dtype=np.float32)
        cmap = plt.get_cmap(cmap_name)
        for pts, L in zip(lines, lengths):
            ax.plot(pts[:, 1], pts[:, 0], color=cmap(im.norm(L)), linewidth=linewidth)
    draw_contours(ax, wm_contour, pial_contour, contours, show_levels=False)
    return im


def draw_stalled_pixel_diagnostic(
    potential:    torch.Tensor,
    masks:        MaskSet,
    masks_half:   MaskSet,
    grad_field:   GradientField,
    medial_mask:  torch.Tensor,
    label:        str,
    stall_thresh: float = 1e-4,
    noise_floor:  float = 1e-6,
) -> int:
    """
    Diagnostic visualisation for anomalous-gradient pixels.

    Two tiers are distinguished using gn_raw (unclamped |∇φ|):

      Tier 1 — stalled  (gn_raw < noise_floor = 1e-6)
        Gradient direction is floating-point noise.  Harmonic fill was
        applied in the solver.  Shown as alien green (0.10, 1.00, 0.10).

      Tier 2 — slow-convergence  (noise_floor ≤ gn_raw < stall_thresh = 1e-4)
        Gradient is real but small (e.g. deep WM concavity); transport
        equation is valid but these pixels are where back-edges of the
        causal graph concentrate, so the sweep iterates there.
        Shown as light green (0.70, 1.00, 0.70).

    Parameters
    ----------
    potential    : (H,W) Laplace potential
    masks        : full-domain MaskSet
    masks_half   : half-domain MaskSet (pial-half or WM-half)
    grad_field   : GradientField — provides gn_raw for tier classification
    medial_mask  : (H,W) bool — medial band
    label        : solve name shown in titles, e.g. "pial→medial"
    stall_thresh : outer |∇φ| threshold for diagnostic (default 1e-4)
    noise_floor  : inner threshold separating the two tiers (default 1e-6)

    Returns
    -------
    n_flagged : int — total pixels in either tier (0 means all clear)
    """
    H, W = potential.shape

    # Two-tier classification on unclamped gradient magnitude
    in_region    = masks_half.region
    noise_mask   = (grad_field.gn_raw < noise_floor)  & in_region
    slow_mask    = (grad_field.gn_raw >= noise_floor)  & \
                   (grad_field.gn_raw < stall_thresh)  & in_region
    flagged_mask = noise_mask | slow_mask

    noise_list   = noise_mask.nonzero(as_tuple=False).cpu().tolist()
    slow_list    = slow_mask.nonzero(as_tuple=False).cpu().tolist()
    all_list     = noise_list + slow_list

    print(f"\n{'─'*60}")
    print(f"  Gradient diagnostics  [{label}]")
    print(f"{'─'*60}")

    if not all_list:
        print(f"  No anomalous pixels (|∇φ| < {stall_thresh:.0e}) in this half-region.")
        print(f"{'─'*60}\n")
        return 0

    print(f"  {len(noise_list)} stalled pixel(s)          (|∇φ| < {noise_floor:.0e})")
    print(f"  {len(slow_list)} slow-convergence pixel(s)  ({noise_floor:.0e} ≤ |∇φ| < {stall_thresh:.0e})\n")
    print(f"  {'(row, col)':>14}  {'|∇φ|':>10}  {'tier':<18}  masks")
    print(f"  {'-'*14}  {'-'*10}  {'-'*18}  {'─'*30}")

    for yi, xi in all_list[:30]:
        mem = []
        if masks.region[yi, xi]:       mem.append("full_region")
        if medial_mask[yi, xi]:        mem.append("medial")
        if masks_half.region[yi, xi]:  mem.append("half_region")
        if masks.inside[yi, xi]:       mem.append("WM_BC")
        if masks.outside[yi, xi]:      mem.append("pial_BC")
        gn_val = float(grad_field.gn_raw[yi, xi].item())
        tier   = "stalled" if gn_val < noise_floor else "slow-convergence"
        print(f"  ({yi:4d}, {xi:4d})       {gn_val:.3e}  {tier:<18}  [{', '.join(mem)}]")

    if len(all_list) > 30:
        print(f"  ... and {len(all_list) - 30} more (not shown)")
    print(f"{'─'*60}\n")

    # ----------------------------------------------------------
    # Plot
    # ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 7))

    # Background: φ over the half-region
    im = plot_background(
        ax,
        potential.cpu().numpy(),
        masks_half.region.cpu().numpy(),
        cmap='coolwarm',
        add_colorbar=False,
    )
    fig.colorbar(im, ax=ax, label='φ', fraction=0.046, pad=0.04)

    # Semi-transparent gray: medial band
    med_np   = medial_mask.cpu().numpy()
    med_rgba = np.zeros((H, W, 4), dtype=np.float32)
    med_rgba[med_np, :3] = 0.65
    med_rgba[med_np,  3] = 0.65
    ax.imshow(med_rgba, origin='lower', interpolation='nearest')

    # Light green: slow-convergence pixels (physically real small gradient)
    slow_np      = slow_mask.cpu().numpy()
    slow_rgba    = np.zeros((H, W, 4), dtype=np.float32)
    slow_rgba[slow_np, 0] = 0.70
    slow_rgba[slow_np, 1] = 1.00
    slow_rgba[slow_np, 2] = 0.70
    slow_rgba[slow_np, 3] = 1.0
    ax.imshow(slow_rgba, origin='lower', interpolation='nearest')

    # Alien green: stalled pixels (direction undefined, harmonic fill applied)
    noise_np     = noise_mask.cpu().numpy()
    alien_rgba   = np.zeros((H, W, 4), dtype=np.float32)
    alien_rgba[noise_np, 0] = 0.10
    alien_rgba[noise_np, 1] = 1.00
    alien_rgba[noise_np, 2] = 0.10
    alien_rgba[noise_np, 3] = 1.0
    ax.imshow(alien_rgba, origin='lower', interpolation='nearest')

    n_half = int(masks_half.region.sum())
    ax.set_title(
        f"Gradient diagnostics — {label}\n"
        f"{len(noise_list)} stalled  +  {len(slow_list)} slow-convergence  "
        f"= {len(all_list)} px  ({100*len(all_list)/max(n_half,1):.2f}% of {n_half})",
        fontsize=9,
    )
    # Colour legend — stacked vertically
    ax.text(0.02, 0.08, "● medial band",       transform=ax.transAxes,
            fontsize=8, color=(0.65, 0.65, 0.65), va='bottom')
    ax.text(0.02, 0.05, "● slow-convergence",  transform=ax.transAxes,
            fontsize=8, color=(0.70, 1.00, 0.70), va='bottom')
    ax.text(0.02, 0.02, "● stalled",           transform=ax.transAxes,
            fontsize=8, color=(0.10, 1.00, 0.10), va='bottom')
    finalise(ax, f"Gradient diagnostics — {label}")
    plt.tight_layout()
    plt.show()
    return len(all_list)


def pial_adjacent_thickness_stats(
    T_w2p:    torch.Tensor,
    masks:      MaskSet,
    voxel_size: float = 1.0,
) -> Optional[Tuple[float, float, torch.Tensor]]:
    """
    Compute mean, std, and per-pixel thickness values at pial-adjacent pixels.

    Pial-adjacent pixels are region pixels within one step of the outside
    (pial) mask, identified by 3×3 max-pool dilation of masks.outside.
    The pial-side half-pixel correction (+0.5 * voxel_size) is included
    in the returned values, matching the physical boundary edge.

    Returns (mean, std, vals) or None if no pial-adjacent pixels exist.
    """
    outside_dilated = F.max_pool2d(
        masks.outside.float().unsqueeze(0).unsqueeze(0),
        kernel_size=3, stride=1, padding=1
    ).squeeze() > 0
    pial_adj = outside_dilated & masks.region
    if not pial_adj.any():
        return None
    vals  = T_w2p[pial_adj] + 0.5 * voxel_size
    mean_ = float(vals.mean().item())
    std_  = float(vals.std(unbiased=True).item())
    return mean_, std_, vals


def medial_thickness_stats(
    T_p2m:       torch.Tensor,
    T_w2m:       torch.Tensor,
    medial_mask: torch.Tensor,
) -> Optional[Tuple[float, float, torch.Tensor]]:
    """
    Compute mean, std, and per-pixel total thickness on the medial band.

    Total thickness at each medial pixel is the co-located sum of the two
    half-solves, T_p2m + T_w2m.  Sampling on the medial band (rather than at
    pial-adjacent pixels) weights each cortical column roughly equally: the
    pial surface oversamples gyral crowns because its arc length exceeds the
    medial arc length there, so a pial-adjacent histogram is biased toward
    thin gyral values.  The medial band removes that geometric bias.

    Returns (mean, std, vals) or None if fewer than two medial pixels exist.
    """
    vals = T_p2m[medial_mask] + T_w2m[medial_mask]
    if vals.numel() < 2:
        return None
    mean_ = float(vals.mean().item())
    std_  = float(vals.std(unbiased=True).item())
    return mean_, std_, vals


def create_avthickness_bar(ax, stats, shape, distribution_label="Thickness Distribution"):
    """
    Draw the average-thickness bar and histogram inset from precomputed stats.

    Decoupled from the statistics source so the caller chooses which thickness
    distribution to display: pial-adjacent (gyral-weighted) via
    pial_adjacent_thickness_stats, or medial (T_w2m + T_p2m, evenly weighted
    across the sulco-gyral spectrum).

    Parameters
    ----------
    ax                 : matplotlib axis to draw on
    stats              : (mean, std, vals) tuple, or None (draws nothing)
    shape              : (H, W) of the field, for positioning the bar in data coords
    distribution_label : inset title
    """
    if stats is None:
        return
    mean_thickness, std_thickness, vals = stats

    H, W = shape

    # --- Draw bar in data coordinates ---
    y0      = 0.03 * H
    x_start = 0.65 * W
    x_end   = x_start + mean_thickness

    ax.plot([x_start, x_end], [y0, y0], color="red", linewidth=3.0)
    ax.text(
        x_start,
        y0 - 0.005 * H,
        f"average thickness ± SD = {mean_thickness:.3f} ± {std_thickness:.3f}",
        color="red", fontsize=8, va="top", ha="left",
    )

    # Histogram inset with KDE curve, mean, SD whiskers
    inset = ax.inset_axes([0.79, 0.06, 0.20, 0.20])
    data  = vals.cpu().numpy()

    inset.set_facecolor((0, 0, 0, 0.30))

    counts, bins, _ = inset.hist(
        data, bins=30, density=True,
        color="white", alpha=1.0, linewidth=0.2
    )

    inset.tick_params(axis='both', which='major', labelsize=6, colors="white")
    inset.axvline(mean_thickness, color="red", linewidth=1.2)
    inset.axvline(mean_thickness - std_thickness, color="red",
                  linestyle="--", linewidth=0.8)
    inset.axvline(mean_thickness + std_thickness, color="red",
                  linestyle="--", linewidth=0.8)
    inset.set_title(distribution_label, fontsize=7, color="white")

    # Silverman's rule KDE
    xs        = np.linspace(data.min(), data.max(), 300)
    bandwidth = 1.06 * data.std() * (len(data) ** (-1/5))
    kernel    = np.exp(-0.5 * ((xs[:, None] - data[None, :]) / bandwidth) ** 2)
    kde_density = kernel.sum(axis=1) / (len(data) * bandwidth * np.sqrt(2 * np.pi))
    inset.plot(xs, kde_density, color="red", linewidth=1.5)

    for spine in inset.spines.values():
        spine.set_linewidth(0.5)
        spine.set_edgecolor("white")


def finalise(ax, title):
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title)


# -------------------------------------------------------------------------
# Main orchestration
# -------------------------------------------------------------------------

def main():
    voxel_size           = 1.0
    high_pot             = 1.0
    low_pot              = -1.0
    interp_mode          = "bicubic"
    sub_res              = 4
    streamline_step_h    = 0.5
    streamline_max_steps = 2000

    parser = argparse.ArgumentParser(
        description="Laplace cortical thickness via transport equation"
    )
    parser.add_argument('mask1', help="Path to first CSV mask")
    parser.add_argument('mask2', help="Path to second CSV mask")
    parser.add_argument('--n_gradients', type=int, default=32,
                        help="Number of illustrative streamlines (default: 32)")
    parser.add_argument('--n_interpol', type=int, default=256,
                        help="Number of contour points (default: 256)")
    parser.add_argument('--map', choices=['potential', 'thickness', 'all'],
                        default='all')
    parser.add_argument('--visualize_3D', action='store_true', default=False)
    parser.add_argument('--exact_streamlines', action='store_true', default=False,
                        help="Use per-step C¹ bicubic velocity evaluation for streamlines "
                             "(slower but exact; default: fast bilinear vel_grid mode)")
    parser.add_argument('--medial_thickness', action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Measure the thickness histogram/average on the medial band "
                             "(T_w2m + T_p2m, evenly weighted across the sulco-gyral "
                             "spectrum) instead of at pial-adjacent pixels (gyral-weighted). "
                             "Use --no-medial_thickness for the pial-adjacent measure. "
                             "The background thickness map always shows T_w2p. Default: on.")
    parser.add_argument('--precond', default='jacobi', choices=['jacobi', 'ssor'],
                        help="Laplace PCG preconditioner: Jacobi (default) or "
                             "red-black symmetric SOR.")
    parser.add_argument('--omega', type=float, default=1.0,
                        help="SSOR relaxation parameter, 0 < omega < 2 (default 1.0).")
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'],
                        help="Compute device (default: cpu).  All tensor ops are "
                             "device-agnostic; use 'cuda' or 'mps' for GPU acceleration.")
    args = parser.parse_args()

    device = torch.device(args.device)

    # ------------------------------------------------------------
    # Load masks and build regions
    # ------------------------------------------------------------
    try:
        M1 = load_mask_csv(args.mask1, device=device)
        M2 = load_mask_csv(args.mask2, device=device)
        outer, inner = determine_inner_outer(M1, M2)
        masks = build_regions(outer, inner)
        masks = masks._replace(region=remove_isolated_region_pixels(
            masks.region, masks.inner, masks.outside, min_size=100))
    except Exception as e:
        print("Error:", e)
        return

    # Corridor (isthmus) removal — must run before Laplace solve.
    # Only masks.region is modified; outer/inner/inside/outside are unchanged
    # so the Laplace BCs are unaffected.
    cleaned_region, n_corridors = remove_corridor_pixels(
        masks.region, masks.inner, masks.outside)
    if n_corridors > 0:
        masks = masks._replace(region=cleaned_region)
        print(f"Corridor removal: {n_corridors} pixel(s) eliminated "
              f"({int(masks.region.sum())} region pixels remain).")

    print(f"Outer mask:   {int(masks.outer.sum()):>7} pixels")
    print(f"Inner mask:   {int(masks.inner.sum()):>7} pixels")
    print(f"Region mask:  {int(masks.region.sum()):>7} pixels")
    print(f"Outside mask: {int(masks.outside.sum()):>7} pixels\n")

    # ------------------------------------------------------------
    # Solve Laplace
    # ------------------------------------------------------------
    potential, iters = solve_laplace_2d(
        masks.inside, masks.outside,
        high_pot=high_pot, low_pot=low_pot,
        precond=args.precond, omega=args.omega,
    )
    print(f"Laplace solver converged in {iters} iterations.")

    # ------------------------------------------------------------
    # Contours
    # ------------------------------------------------------------
    levels = [-0.5, 0.0, 0.5]

    contours = {
        lev: find_contour(potential, level=lev, n_points=args.n_interpol)
        for lev in levels
    }

    wm_contour = extract_mask_boundary_contour(
        masks.inner, n_points=args.n_interpol)

    pial_contour = extract_mask_boundary_contour(
        masks.outer, n_points=args.n_interpol)

    # ------------------------------------------------------------
    # Gradient field  —  computed once, shared by all thickness solves
    # ------------------------------------------------------------
    grad_field = compute_gradient_field(potential, masks, interp_mode=interp_mode)

    # ------------------------------------------------------------
    # Full-domain thickness field  +  medial band  +  half-solves
    #
    # The medial mask depends only on the potential (not on T), so it is
    # built first; the three transport solves then share grad_field.
    # ------------------------------------------------------------

    # --- Medial mask: face-wise sign change of φ, nearer pixel kept ---
    # ~1-pixel-wide band whose pixel centres lie within 0.5 px of the φ=0
    # isoline, defined from φ directly (see medial_band).
    medial_mask = medial_band(potential, masks.region)

    if not medial_mask.any():
        print("Warning: medial mask is empty.")
    else:
        print(f"Medial mask: {int(medial_mask.sum())} pixels "
              f"({100.0 * float(medial_mask.sum()) / float(masks.region.sum()):.1f}% "
              f"of region).")

    # Half-regions: split at φ=0; medial_mask participates in both solves.
    pial_half_region = ((potential <= 0.0) & masks.region) | medial_mask
    wm_half_region   = ((potential >= 0.0) & masks.region) | medial_mask

    masks_p2m = MaskSet(outer=masks.outer, inner=masks.inner, inside=masks.inner,
                        region=pial_half_region, outside=masks.outside)
    masks_w2m = MaskSet(outer=masks.outer, inner=masks.inner, inside=masks.inner,
                        region=wm_half_region,  outside=masks.outside)

    # --- Thickness solves, run sequentially ---
    # (v3.4–3.7 ran these in a ThreadPoolExecutor.  The sweep loop is bound
    # by Python-level overhead per level, which holds the GIL, so the three
    # threads serialised on the interpreter and contended for torch's own
    # thread pool: measured 3× slower than sequential execution.)
    T_w2p, vel_grid = solve_thickness_field(potential, masks,     grad_field,
                                            voxel_size=voxel_size, inward=False, label="full")
    T_p2m, _        = solve_thickness_field(potential, masks_p2m, grad_field,
                                            voxel_size=voxel_size, inward=True,  label="p2m ")
    T_w2m, _        = solve_thickness_field(potential, masks_w2m, grad_field,
                                            voxel_size=voxel_size, inward=False, label="w2m ")

    # --- Full-domain stats ---
    result = pial_adjacent_thickness_stats(T_w2p, masks, voxel_size)
    if result is not None:
        mean_thickness, std_thickness, _ = result
        print(f"Mean (pial) thickness ± SD = {mean_thickness:.3f} ± {std_thickness:.3f}\n")
    else:
        print("Warning: no pial-adjacent pixels found for thickness statistics.\n")

    # --- Medial stats ---
    vals_p2m    = T_p2m[medial_mask]
    vals_w2m    = T_w2m[medial_mask]
    vals_medial = vals_p2m + vals_w2m

    if vals_medial.numel() > 1:
        mean_medial_thickness = float(vals_medial.mean().item())
        std_medial_thickness  = float(vals_medial.std(unbiased=True).item())
    else:
        print("Warning: insufficient medial pixels for statistics.")
        mean_medial_thickness = float('nan')
        std_medial_thickness  = float('nan')

    print(f"Medial half-thickness (pial → medial): "
          f"{float(vals_p2m.mean().item()):.3f} ± "
          f"{float(vals_p2m.std(unbiased=True).item()):.3f}")
    print(f"Medial half-thickness (WM   → medial): "
          f"{float(vals_w2m.mean().item()):.3f} ± "
          f"{float(vals_w2m.std(unbiased=True).item()):.3f}")
    print(f"Medial thickness ± SD = "
          f"{mean_medial_thickness:.3f} ± {std_medial_thickness:.3f}")

    # ------------------------------------------------------------
    # Choose which distribution feeds the histogram / average bar.
    #   --medial_thickness      → medial band, T_w2m + T_p2m (default)
    #   --no-medial_thickness   → pial-adjacent pixels of T_w2p
    # The background thickness map always shows T_w2p regardless.
    # ------------------------------------------------------------
    if args.medial_thickness:
        thickness_stats = medial_thickness_stats(T_p2m, T_w2m, medial_mask)
        distribution_label = "Medial Thickness Distribution"
        if thickness_stats is None:
            print("Warning: medial band too small for histogram; "
                  "falling back to pial-adjacent measure.")
            thickness_stats = pial_adjacent_thickness_stats(T_w2p, masks, voxel_size)
            distribution_label = "Thickness Distribution"
    else:
        thickness_stats = pial_adjacent_thickness_stats(T_w2p, masks, voxel_size)
        distribution_label = "Thickness Distribution"

    # ------------------------------------------------------------
    # Stalled-pixel diagnostic — only runs if any survive corridor removal
    # ------------------------------------------------------------
    _STALL = 1e-4
    n_stalled = int(
        ((grad_field.gn_raw < _STALL) & (masks_p2m.region | masks_w2m.region)).sum().item()
    )
    if n_stalled > 0:
        draw_stalled_pixel_diagnostic(
            potential, masks, masks_p2m, grad_field, medial_mask,
            label="pial→medial",
        )
        draw_stalled_pixel_diagnostic(
            potential, masks, masks_w2m, grad_field, medial_mask,
            label="WM→medial",
        )

    # ------------------------------------------------------------
    # Optional 3D STL export
    # ------------------------------------------------------------
    if args.visualize_3D:
        base1 = os.path.splitext(os.path.basename(args.mask1))[0]
        base2 = os.path.splitext(os.path.basename(args.mask2))[0]
        export_field_to_stl(
            potential,
            f"{base1}_{base2}_Laplacian_Field",
            mode=interp_mode,
            sub_res=sub_res
        )

    # ------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------
    seeds = find_contour(potential, level=0.0, n_points=args.n_gradients)
    cache = grad_field.cache   # already computed; None for bilinear (vel_grid takes over)

    lines = compute_streamlines(
        seeds, potential, T_w2p, masks, cache,
        vel_grid=vel_grid,
        step_h=streamline_step_h, max_steps=streamline_max_steps,
        exact=args.exact_streamlines,
    )

    def _draw_potential(ax):
        return draw_potential(
            ax, potential, masks,
            wm_contour, pial_contour, contours,
            lines=lines,
        )

    def _draw_thickness(ax):
        return draw_thickness(
            ax, T_w2p, masks,
            wm_contour, pial_contour, contours,
            lines=lines,
        )

    panels = {
        "all":       ("both",   _draw_potential, _draw_thickness),
        "potential": ("single", _draw_potential),
        "thickness": ("single", _draw_thickness),
    }

    mode = args.map
    if mode not in panels:
        raise ValueError(f"Unknown map option: {mode}")

    kind = panels[mode][0]

    if kind == "both":
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        im1 = panels[mode][1](ax1)
        fig.colorbar(im1, ax=ax1, label='Potential Field', fraction=0.046, pad=0.04)
        finalise(ax1, 'Potential field')

        im2 = panels[mode][2](ax2)
        fig.colorbar(im2, ax=ax2, label='Thickness', fraction=0.046, pad=0.04)
        create_avthickness_bar(ax2, thickness_stats, T_w2p.shape,
                               distribution_label=distribution_label)
        finalise(ax2, 'Thickness Field')

    else:
        fig, ax = plt.subplots(figsize=(6, 6))
        im = panels[mode][1](ax)
        label = 'Potential' if mode == "potential" else 'Thickness'
        fig.colorbar(im, ax=ax, label=label, fraction=0.046, pad=0.04)
        if mode == "thickness":
            create_avthickness_bar(ax, thickness_stats, T_w2p.shape,
                                   distribution_label=distribution_label)
        finalise(ax, f'{label} field')

    plt.tight_layout()
    plt.show()

    phrases = [
        "Avast! Seize that miscreant!",
        "Valar morghulis",
        "Valar dohaeris",
        "ash nazg durbatulûk ash nazg gimbatul ash nazg thrakatulûk agh burzum-ishi krimpatul",
        "The answer is 42",
        "The calculation is left as an exercise to the reader",
        "Nuke it from orbit, it is the only way to be sure",
        "Fool of a Took!",
        "My parole officer will attest to my good character",
        "Come with me if you want to live",
    ]
    print("\033[94m" + random.choice(phrases) + "\033[0m")


if __name__ == "__main__":
    main()