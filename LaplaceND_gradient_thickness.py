# -*- coding: utf-8 -*-
"""
LaplaceND_gradient_thickness.py v. 1.2.1
by Bruno Mota
metaBIO lab
Lineage: Laplace2D_gradient_thickness v3.8 (original Laplacian solver by Victor
Braga; gradient integration code originally by Vaishaale Karthick - SGBC-IITM;
inspired by code by Karoline Leiberg)

Voxel-based cortical thickness by the Laplace / transport method, in any number
of dimensions.  (Renamed from Laplace3D v1.0/1.1, which this supersedes.)  The code is written for an N-dimensional grid and reads ndim
from the masks: a pair of 2-D CSV masks and a pair of 3-D volumes (.npy or
NIfTI) go through the same functions.  Running the 2-D masks is how this file
was validated against Laplace2D v3.8: with --datum voxel it reproduces v3.8's
φ and gradient field bit for bit and its thickness fields to float32 roundoff
on the CB and weird masks (v1.0).  v1.1 narrows the corridor rule (see
below): weird is unchanged; on CB, 27 of the 29 pixels v3.8 removed are
one-pixel cortex between WM and pial and are now kept, with |∇φ| ≈ 1 and
T ≈ 1 pixel there and no effect on convergence.

Pipeline (same as 2D v3.8)
  load masks → inner/outer by containment → regions → drop small / isolated
  components → drop corridor voxels → Laplace (PCG on the free nodes) →
  nodal gradient field → medial band → three transport solves (WM→pial,
  pial→medial, WM→medial) → statistics → streamlines → plots / export.

What changed from 2D v3.8, and why
  - Gradient field.  v3.8 evaluated a monotone bicubic Hermite interpolant at
    pixel centres.  At integer coordinates every Hermite basis function is 0
    or 1, so the gradient it returned there was exactly the nodal slope it had
    precomputed: the Fritsch–Carlson limited central difference, replaced by a
    one-sided difference next to Dirichlet pixels.  The thickness pipeline
    therefore never depended on the interpolant, only on those nodal slopes;
    the interpolant served the --exact_streamlines option alone.  Here the
    nodal slopes are computed directly, axis by axis (compute_gradient_field),
    and streamlines sample the nodal velocity multilinearly (the 2D default).
    No tricubic interpolant, no --exact_streamlines.
  - Corridor voxels.  The 2D rule "exactly two opposite region neighbours and
    nothing else" becomes: along every axis the two neighbours are both in or
    both out of the region, with at least one thin axis and at least one
    extended axis (one-voxel lines, tubes and sheets), and — new in v1.1 —
    the neighbours across the thin axes all carry the same Dirichlet value.
    Only then is the structure degenerate (φ relaxes to that value and
    |∇φ| → 0); a one-voxel sheet between WM and pial is kept.
  - Voxel spacing.  Anisotropic spacing enters the Laplacian weights, the
    gradient, the transport weights |v_a|/h_a and the arc lengths.
  - Boundary datum.  The upwind scheme seeds T = 0 at the centres of the
    boundary voxels; the first region voxel receives T = 1/Σ_a(|v_a|/h_a), the
    local upwind step, and the boundary face lies halfway along it.  The
    default here shifts T by half that step (--datum upwind).  v3.8 shifted by
    half a voxel, 0.5h, which is the same thing for axis-aligned flow but
    over-corrects oblique flow by up to 0.15h (2D) or 0.21h (3D) per boundary;
    on toy shells and on the CB/weird masks the medial thickness came out
    0.2–0.4 voxel below the exact face-to-face streamline lengths with 0.5h and
    within the scheme's own ±1–2 % with the upwind half step.  --datum voxel
    reproduces v3.8 exactly.
  - Seeds and surfaces.  The φ = 0 isosurface comes from marching cubes
    (find_contours in 2D); seeds are evenly spaced along its vertex list.
    The medial surface can be exported as a PLY with per-vertex thickness.
  - Plots.  2D: potential and thickness maps with streamlines, as before.
    3D: three orthogonal slices through the region centroid of φ and of the
    thickness field.  The stalled-voxel diagnostic is printed, not drawn.
  - Dropped: CSV-only input, bilinear interp_mode, STL height-map export.
  - v1.1 (ND): the gradient field is computed on the free-node vector from the
    operator's neighbour table instead of on shifted copies of the whole grid
    (same arithmetic, O(N) instead of O(grid)); solve_laplace now also returns
    the FreeNodeOperator, whose tables are documented in its docstring.
  - v1.2 (ND): the causal depths of the transport sweep are obtained by
    topological peeling (causal_depths) instead of the fixed-point relaxation,
    O(N·ndim) instead of O(N·levels); identical depths, and the function
    verifies acyclicity and strict causality on every forward edge before
    returning.  Thickness fields are bit-identical to v1.1.
  - v1.2.1 (ND; plots only, no numerical change): the colour scale of the
    thickness map is capped at a percentile of T over the region
    (--tmax_percentile, default 99.5; 100 restores the full range), so a few
    stalled voxels with very large T no longer set the scale; the colorbar is
    drawn with an arrow when values lie above the cap.  In 3D the three
    thickness slices now share one colour scale, the one the colorbar shows.
    The average-thickness label is right-anchored inside the axes.

Usage
  python LaplaceND_gradient_thickness.py WM.npy PIAL.npy [--spacing 1 1 1]
  python LaplaceND_gradient_thickness.py CB_wm.csv CB_pial.csv       (2D)
  Masks: .csv (2D), .npy / .npz, .nii / .nii.gz (spacing read from header).
"""

import argparse
from dataclasses import dataclass
from collections import namedtuple
from pathlib import Path
from typing import Optional, Tuple, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from skimage import measure
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# |∇φ| thresholds in units of (potential span) per voxel, as in 2D v3.8.
NOISE_FLOOR = 1e-6   # below: direction undefined → harmonic fill
SLOW_THRESH = 1e-4   # below: "slow-convergence" tier of the diagnostics

MaskSet = namedtuple("MaskSet", ["outer", "inner", "inside", "region", "outside"])


# -------------------------------------------------------------------------
# Grid helpers
# -------------------------------------------------------------------------

def _shift(t: torch.Tensor, axis: int, step: int, fill=None) -> torch.Tensor:
    """
    s[..., i, ...] = t[..., i + step, ...] along `axis`.  Entries that would
    come from outside the grid take `fill`; fill=None replicates the edge.
    """
    n = t.shape[axis]
    s = torch.roll(t, -step, dims=axis)
    if step > 0:
        wrapped, edge = s.narrow(axis, n - step, step), t.narrow(axis, n - 1, 1)
    else:
        wrapped, edge = s.narrow(axis, 0, -step), t.narrow(axis, 0, 1)
    wrapped.copy_(edge.expand_as(wrapped) if fill is None else torch.full_like(wrapped, fill))
    return s


def sample_grid(field: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """
    Multilinear (bilinear / trilinear) sampling of a (C, *shape) field at
    points given in voxel-index coordinates, axis order as the grid.
    Border padding.  Returns (C, M).
    """
    ndim  = pts.shape[1]
    shape = field.shape[1:]
    size  = torch.tensor(shape, dtype=field.dtype, device=field.device)
    g     = (2.0 * pts.to(field.dtype) / (size - 1) - 1.0).flip(1)   # grid_sample wants (x, y[, z])
    grid  = g.view(1, *([1] * (ndim - 1)), -1, ndim)
    out   = F.grid_sample(field.unsqueeze(0), grid, mode="bilinear",
                          padding_mode="border", align_corners=True)
    return out.reshape(field.shape[0], -1)


def _clamp_coords(coords: torch.Tensor, shape) -> torch.Tensor:
    size = torch.tensor(shape, device=coords.device)
    return torch.minimum(torch.maximum(coords, torch.zeros_like(coords)), size - 1)


# -------------------------------------------------------------------------
# Mask I/O and regions
# -------------------------------------------------------------------------

def load_mask(path: str, device=None) -> Tuple[torch.Tensor, Optional[Tuple[float, ...]]]:
    """
    Load a binary mask.  Returns (bool tensor, voxel spacing or None).
      .csv            2-D, any non-zero entry is True
      .npy / .npz     any dimension (first array of an .npz)
      .nii / .nii.gz  via nibabel; spacing from the header
    """
    p = Path(path)
    suffixes = "".join(p.suffixes).lower()
    spacing = None
    if suffixes.endswith(".csv"):
        arr = np.loadtxt(p, delimiter=",")
    elif suffixes.endswith(".npy"):
        arr = np.load(p)
    elif suffixes.endswith(".npz"):
        arr = next(iter(np.load(p).values()))
    elif suffixes.endswith(".nii") or suffixes.endswith(".nii.gz"):
        import nibabel as nib
        img = nib.load(str(p))
        arr = np.asanyarray(img.dataobj)
        spacing = tuple(float(z) for z in img.header.get_zooms()[:arr.ndim])
    else:
        raise ValueError(f"Unknown mask format: {p.name}")
    mask = torch.as_tensor(np.asarray(arr) != 0, device=device).squeeze()
    if mask.ndim not in (2, 3):
        raise ValueError(f"Mask must be 2-D or 3-D after squeeze; got {tuple(mask.shape)}")
    return mask, spacing


def determine_inner_outer(m1: torch.Tensor, m2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (outer, inner) by containment.  Raises if neither encloses the other."""
    if torch.all(m1[m2]):
        return m1, m2
    if torch.all(m2[m1]):
        return m2, m1
    raise ValueError("Neither mask encloses the other.")


def build_regions(outer: torch.Tensor, inner: torch.Tensor) -> MaskSet:
    """
    inside  = inner            (Dirichlet φ = high_pot)
    region  = outer ∧ ¬inner   (free domain)
    outside = ¬outer           (Dirichlet φ = low_pot)
    """
    return MaskSet(outer=outer, inner=inner, inside=inner,
                   region=outer & ~inner, outside=~outer)


def keep_components_touching_both(region: torch.Tensor, inner: torch.Tensor,
                                  outside: torch.Tensor, min_size: int = 0) -> torch.Tensor:
    """
    Keep the face-connected components of `region` that have at least
    `min_size` voxels and are adjacent (within the 3^ndim neighbourhood) to
    both `inner` and `outside`.  Same criterion as 2D v3.8, vectorised over
    components.
    """
    device    = region.device
    region_np = region.cpu().numpy().astype(np.uint8)
    labels, n = measure.label(region_np, connectivity=1, return_num=True)
    if n == 0:
        return region
    struct      = np.ones((3,) * region.ndim, dtype=bool)
    inner_adj   = ndimage.binary_dilation(inner.cpu().numpy(),   structure=struct)
    outside_adj = ndimage.binary_dilation(outside.cpu().numpy(), structure=struct)

    keep = np.bincount(labels.ravel(), minlength=n + 1) >= max(min_size, 1)
    touches_inner   = np.zeros(n + 1, dtype=bool); touches_inner[np.unique(labels[inner_adj])]     = True
    touches_outside = np.zeros(n + 1, dtype=bool); touches_outside[np.unique(labels[outside_adj])] = True
    keep &= touches_inner & touches_outside
    keep[0] = False
    return torch.as_tensor(keep[labels], device=device)


def remove_isolated_region_voxels(region, inner, outside, min_size: int = 100) -> torch.Tensor:
    kept = keep_components_touching_both(region, inner, outside, min_size)
    n_dropped = int(region.sum().item() - kept.sum().item())
    if n_dropped > 0:
        print(f"Removed {n_dropped} region voxel(s) from small or isolated component(s).")
    return kept


def remove_corridor_voxels(region: torch.Tensor, inner: torch.Tensor,
                           outside: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """
    Iteratively remove one-voxel-thick corridors that are degenerate for the
    transport problem.

    A voxel is a corridor voxel when
      (i)  along every axis its two neighbours are either both in the region
           ("extended" axis) or both outside it ("thin" axis), with at least
           one thin and at least one extended axis — in 2D a line of pixels,
           in 3D a one-voxel tube (two thin axes) or sheet (one thin axis);
      (ii) every neighbour across every thin axis carries the same Dirichlet
           value: all in `inner` (WM) or all in `outside` (pial / exterior).

    Condition (ii) is what makes the structure degenerate: φ then relaxes
    exponentially toward that single boundary value along the corridor, so
    |∇φ| vanishes both across and along it and the transport direction is
    noise.  A one-voxel sheet with WM on one face and pial on the other is
    kept — there the transverse gradient is the largest in the domain and
    T = h is the right answer.  (2D v3.8 removed corridors regardless of the
    lateral phases; this rule is the strictly smaller set.)

    After each pass, fragments no longer touching both boundaries are
    discarded.  Terminates because the region strictly shrinks.
    """
    cleaned = region.clone()
    n_start = int(cleaned.sum().item())
    pass_idx = 0
    while True:
        pass_idx += 1
        n_before = int(cleaned.sum().item())

        thin, extended, thin_wm, thin_pial = [], [], [], []
        for ax in range(cleaned.ndim):
            prev_r, next_r = _shift(cleaned, ax, -1, fill=False), _shift(cleaned, ax, +1, fill=False)
            prev_i, next_i = _shift(inner,   ax, -1, fill=False), _shift(inner,   ax, +1, fill=False)
            prev_o, next_o = _shift(outside, ax, -1, fill=False), _shift(outside, ax, +1, fill=False)
            t = ~prev_r & ~next_r
            thin.append(t)
            extended.append(prev_r & next_r)
            thin_wm.append(t & prev_i & next_i)        # thin axis, WM on both sides
            thin_pial.append(t & prev_o & next_o)      # thin axis, pial / exterior on both sides

        any_thin = torch.stack(thin).any(dim=0)
        any_ext  = torch.stack(extended).any(dim=0)
        # Every axis is extended or thin-with-the-same-phase, the phase being the same for all thin axes
        all_wm   = torch.stack([e | t for e, t in zip(extended, thin_wm)]).all(dim=0)
        all_pial = torch.stack([e | t for e, t in zip(extended, thin_pial)]).all(dim=0)
        corridors = cleaned & any_thin & any_ext & (all_wm | all_pial)

        if not corridors.any():
            break
        n_corr  = int(corridors.sum().item())
        cleaned = cleaned & ~corridors
        cleaned = keep_components_touching_both(cleaned, inner, outside)
        n_removed = n_before - int(cleaned.sum().item())
        print(f"  Corridor pass {pass_idx}: {n_corr} corridor voxel(s) removed, "
              f"{n_removed - n_corr} orphan(s) discarded.")

    return cleaned, n_start - int(cleaned.sum().item())


# -------------------------------------------------------------------------
# Laplace solver — free-node (compacted) representation  (from 2D v3.7/3.8)
# -------------------------------------------------------------------------

class FreeNodeOperator:
    """
    The free domain as a vector, with the discrete Dirichlet Laplacian on it.

    The N free voxels (neither WM nor exterior) are numbered 0 … N−1 in raster
    order.  Three tables describe them:

        idx[k]            grid coordinates of free voxel k                 (N, ndim)
        nb[k, a, s]       vector index of its face neighbour along axis a   (N, ndim, 2)
                          on side s (0: coordinate −1, 1: coordinate +1),
                          or PAD = N when that neighbour is not free
        nb_dirichlet[k, a, s]   the boundary potential of that neighbour     (N, ndim, 2)
                          when it is a Dirichlet voxel, 0 when it is free

    A vector u over the free voxels is read at the neighbours as
    u_pad[nb] with u_pad = [u, 0]: the trailing zero is what every
    non-free neighbour returns, so no masking is needed anywhere.
    neighbour_potentials(u) adds nb_dirichlet to that, giving the actual φ
    at both neighbours of every free voxel.

    The negated Laplacian A = −L on the free voxels is

        (A·u)_k = diag · u_k − Σ_{a,s} w_a u_pad[nb[k,a,s]],
        w_a = 1/h_a²,  diag = 2 Σ_a w_a  (= 2·ndim for unit voxels),

    and the Dirichlet neighbours go to the right-hand side,
    b_k = Σ_{a,s} w_a nb_dirichlet[k,a,s], so the system is A·u = b with A
    symmetric positive definite.  Everything scales with N, not the grid.
    """

    def __init__(self, inside_mask, outside_mask, high_pot, low_pot, spacing=None):
        device = inside_mask.device
        ndim   = inside_mask.ndim
        shape  = inside_mask.shape
        spacing = (1.0,) * ndim if spacing is None else tuple(float(s) for s in spacing)
        if len(spacing) != ndim:
            raise ValueError(f"spacing must have {ndim} entries, got {len(spacing)}")

        free = ~(inside_mask | outside_mask)
        self.free_mask = free
        self.shape     = shape
        self.ndim      = ndim
        self.N = N = int(free.sum().item())
        self.PAD = N

        # Vector index of every grid voxel: 0 … N−1 on free voxels, −1 elsewhere
        self.lin = torch.full(shape, -1, dtype=torch.long, device=device)
        self.idx = free.nonzero(as_tuple=False)                      # (N, ndim)
        self.lin[tuple(self.idx.T)] = torch.arange(N, device=device)

        phi_D = torch.zeros(shape, dtype=torch.float32, device=device)
        phi_D[inside_mask]  = high_pot
        phi_D[outside_mask] = low_pot

        self.nb           = torch.full((N, ndim, 2), N, dtype=torch.long, device=device)
        self.nb_dirichlet = torch.zeros((N, ndim, 2), dtype=torch.float32, device=device)
        for a in range(ndim):
            for side, step in ((0, -1), (1, +1)):
                coord = self.idx.clone()
                coord[:, a] += step
                in_grid = (coord[:, a] >= 0) & (coord[:, a] < shape[a])
                coord[:, a] = coord[:, a].clamp(0, shape[a] - 1)
                at = tuple(coord.T)
                nb_lin  = self.lin[at]
                is_free = (nb_lin >= 0) & in_grid
                self.nb[:, a, side]           = torch.where(is_free, nb_lin, torch.full_like(nb_lin, N))
                self.nb_dirichlet[:, a, side] = torch.where(in_grid & ~is_free, phi_D[at], torch.zeros_like(phi_D[at]))

        self.w    = torch.tensor([1.0 / h ** 2 for h in spacing], dtype=torch.float32, device=device)   # (ndim,)
        self.diag = float(2.0 * self.w.sum().item())
        self.b    = (self.w[None, :, None] * self.nb_dirichlet).sum(dim=(1, 2))
        self._pad = torch.zeros(1, dtype=torch.float32, device=device)

        # Red-black colouring by parity of the coordinate sum (bipartite stencil)
        self.red   = (self.idx.sum(dim=1) % 2 == 0)
        self.black = ~self.red

    # ---- vector ↔ grid ---------------------------------------------------
    def gather(self, field):
        """Values of a full-grid field at the free voxels, as an (N,) vector."""
        return field[tuple(self.idx.T)]

    def to_grid(self, vec, fill=0.0):
        """Scatter an (N,) or (N, C) vector onto the grid (one grid per trailing component)."""
        if vec.ndim == 1:
            grid = torch.full(self.shape, fill, dtype=vec.dtype, device=vec.device)
            grid[tuple(self.idx.T)] = vec
            return grid
        return torch.stack([self.to_grid(vec[:, c], fill) for c in range(vec.shape[1])])

    def scatter(self, u, phi):
        """Write the free-node vector u into the full-grid field phi (in place)."""
        phi[tuple(self.idx.T)] = u
        return phi

    # ---- neighbour access --------------------------------------------------
    def neighbour_values(self, u):
        """u at the face neighbours of every free voxel, 0 for non-free ones: (N, ndim, 2)."""
        return torch.cat([u, self._pad.to(u.dtype)])[self.nb]

    def neighbour_potentials(self, u):
        """φ at the face neighbours: u for free neighbours, the boundary value for Dirichlet ones."""
        return self.neighbour_values(u) + self.nb_dirichlet

    # ---- the operator --------------------------------------------------------
    def apply(self, u):
        """A·u for u of shape (N,)."""
        return self.diag * u - self._offdiag(u)

    def _offdiag(self, u):
        """
        S·u = Σ_{a,s} w_a u_{nb[k,a,s]}, so that A = diag·I − S.
        Mathematically (w · neighbour_values(u)).sum over (a, s); written as
        one in-place index_select per neighbour because that runs about twice
        as fast as the gather-and-broadcast form in the CG loop.
        """
        u_pad = torch.cat([u, self._pad])
        acc   = torch.zeros_like(u)
        for a in range(self.ndim):
            for side in (0, 1):
                acc.add_(u_pad.index_select(0, self.nb[:, a, side]), alpha=float(self.w[a]))
        return acc

    def jacobi(self, r):
        """Jacobi preconditioner M⁻¹ r = r / diag(A)."""
        return r / self.diag

    def ssor(self, r, omega: float = 1.0):
        """
        Red-black symmetric SOR preconditioner (ω = 1: symmetric Gauss–Seidel),
        M = [ω(2−ω)]⁻¹ (D + ωL) D⁻¹ (D + ωU).  Two vectorised half-sweeps on the
        bipartite stencil.  Halves the CG iteration count but costs about three
        times as much per iteration; measured slower than Jacobi on cortical
        ribbons (2D v3.7), kept for experimentation.
        """
        d, c, red = self.diag, omega * (2.0 - omega), self.red
        y  = torch.where(red, c * r / d, torch.zeros_like(r))
        Sy = self._offdiag(y)
        y  = torch.where(red, y, (c * r + omega * Sy) / d)
        Sz = self._offdiag(torch.where(red, torch.zeros_like(y), y))
        return torch.where(red, y + omega * Sz / d, y)


def solve_laplace(inside_mask, outside_mask, iterations: int = 10_000, tol: float = 1e-4,
                  high_pot: float = 1.0, low_pot: float = -1.0, spacing=None,
                  precond: str = "jacobi", omega: float = 1.0):
    """
    Preconditioned conjugate gradient for A·u = b on the free nodes
    (FreeNodeOperator), Dirichlet φ = high_pot on inside_mask and φ = low_pot
    on outside_mask.  One operator application per iteration; residual by the
    CG recurrence.  Stops when max|r| / (high_pot − low_pot) < tol, i.e. when
    no free voxel differs from its neighbour average by more than tol·span.

    Returns (potential (full grid, float32), iterations, FreeNodeOperator).
    The operator is returned because the gradient field is computed on the
    same free-node vector (compute_gradient_field).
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
        raise ValueError(f"precond must be 'jacobi' or 'ssor', got {precond!r}")

    phi = torch.zeros(inside_mask.shape, dtype=torch.float32, device=device)
    phi[inside_mask]  = high_pot
    phi[outside_mask] = low_pot
    if op.N == 0:
        return phi, 0, op

    u = torch.zeros(op.N, dtype=torch.float32, device=device)
    r = op.b.clone()
    z = M_inv(r)
    p = z.clone()
    r_dot_z = torch.dot(r, z)

    it = 0
    if r.abs().max().item() / denom < tol:
        return op.scatter(u, phi), 0, op

    for it in range(1, iterations + 1):
        Ap  = op.apply(p)
        pAp = torch.dot(p, Ap)
        if pAp.abs().item() < 1e-20:
            break
        alpha = r_dot_z / pAp
        u = u + alpha * p
        r = r - alpha * Ap
        if r.abs().max().item() / denom < tol:
            break
        z = M_inv(r)
        r_dot_z_new = torch.dot(r, z)
        p = z + (r_dot_z_new / r_dot_z) * p
        r_dot_z = r_dot_z_new

    return op.scatter(u, phi), it, op


# -------------------------------------------------------------------------
# Gradient field at voxel centres
# -------------------------------------------------------------------------

@dataclass
class GradientField:
    """
    ∇φ at every free voxel, physical units (potential per length), stored as
    vectors over the free domain of `op` (see FreeNodeOperator).

    g      : (N, ndim) components, axis order as the grid
    gn_raw : (N,) |∇φ|, unclamped
    gn     : (N,) |∇φ| clamped below at the noise floor; use for v = ∇φ/|∇φ|
    gn_vox : (N,) |∇φ| in potential-per-voxel units (gn_raw × mean spacing);
             the stalled / slow classification uses this so that the
             thresholds NOISE_FLOOR and SLOW_THRESH do not depend on resolution

    unit_velocity(inward) and to_grid() produce full-grid fields for the few
    places that need them (transport solver, streamlines, diagnostics).
    """
    op:     FreeNodeOperator
    g:      torch.Tensor
    gn_raw: torch.Tensor
    gn:     torch.Tensor
    gn_vox: torch.Tensor

    def unit_velocity(self, inward: bool) -> torch.Tensor:
        """v = ∓∇φ/|∇φ| on the grid, (ndim, *shape): WM→pial for inward=False."""
        sign = 1.0 if inward else -1.0
        return self.op.to_grid(sign * self.g / self.gn[:, None])

    def to_grid(self, vec: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
        return self.op.to_grid(vec, fill)


def fc_slope(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Fritsch–Carlson limited slope from the backward difference a and forward
    difference b: harmonic mean when they agree in sign (zero if either is
    zero), Catmull-Rom average when they disagree.  Verbatim from 2D v3.8.
    """
    nonzero   = (a.abs() > 1e-12) | (b.abs() > 1e-12)
    same_sign = (a * b >= 0)
    hm        = 2.0 * a * b / (a.abs() + b.abs() + 1e-12)
    m_same    = hm * torch.sign(a + b + 1e-12)
    m_diff    = 0.5 * (a + b)
    return torch.where(same_sign & nonzero, m_same, m_diff)


def compute_gradient_field(potential: torch.Tensor, op: FreeNodeOperator,
                           spacing: Sequence[float]) -> GradientField:
    """
    Nodal gradient at the free voxels, axis by axis: the Fritsch–Carlson
    limited central slope, replaced by the one-sided difference pointing away
    from the boundary where the neighbour on the other side is a Dirichlet
    voxel (so the gradient is not suppressed at the WM and pial edges).
    Divided by the voxel spacing.

    Same arithmetic as the full-grid version (2D v3.8, ND v1.0), which built
    shifted copies of the whole grid; here the two neighbours of every free
    voxel are read from the operator's neighbour table, so the cost is O(N)
    rather than O(grid).  Dirichlet neighbours contribute their boundary
    value to the differences, exactly as the grid version saw them.
    """
    u      = op.gather(potential)                                  # (N,)
    phi_nb = op.neighbour_potentials(u)                            # (N, ndim, 2)
    is_D   = (op.nb == op.PAD)                                     # (N, ndim, 2) Dirichlet neighbour?

    backward = u[:, None] - phi_nb[:, :, 0]                        # φ_k − φ_{k−1}  (N, ndim)
    forward  = phi_nb[:, :, 1] - u[:, None]                        # φ_{k+1} − φ_k
    central  = fc_slope(backward, forward)
    D_minus, D_plus = is_D[:, :, 0], is_D[:, :, 1]
    slope = torch.where(D_minus & D_plus, central,
            torch.where(D_minus, forward,
            torch.where(D_plus,  backward, central)))

    h      = torch.tensor([float(x) for x in spacing], dtype=torch.float32, device=u.device)
    g      = slope / h
    gn_raw = torch.linalg.vector_norm(g, dim=1)
    h_mean = float(np.mean(spacing))
    gn_vox = gn_raw * h_mean

    n_zero = int((gn_vox < NOISE_FLOOR).sum().item())
    if n_zero:
        print(f"Warning: {n_zero} free voxel(s) have near-zero |∇φ| "
              f"(< {NOISE_FLOOR:.0e} per voxel); harmonic fill will be applied where they lie in the region.")
    gn = gn_raw.clamp(min=NOISE_FLOOR / h_mean)
    return GradientField(op=op, g=g, gn_raw=gn_raw, gn=gn, gn_vox=gn_vox)


# -------------------------------------------------------------------------
# Medial band  (from 2D v3.5)
# -------------------------------------------------------------------------

def medial_band(potential: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """
    Voxels whose centre lies within half a voxel of the φ = 0 isosurface:
    voxel i shares a face with a neighbour j of opposite sign and is the
    nearer of the two to the zero crossing, |φ_i| ≤ |φ_j|.  Ties keep both.
    torch.roll wraps at the borders, harmless because border voxels are never
    in `region`.
    """
    phi, aphi = potential, potential.abs()
    band = (phi == 0.0)
    for dim in range(phi.ndim):
        for shift in (1, -1):
            phi_j, aphi_j = torch.roll(phi, shift, dims=dim), torch.roll(aphi, shift, dims=dim)
            band |= (phi * phi_j < 0) & (aphi <= aphi_j)
    return band & region


# -------------------------------------------------------------------------
# Thickness field via upwind transport, swept in causal order  (from 2D v3.8)
# -------------------------------------------------------------------------

def causal_depths(forward_donors: torch.Tensor, N: int) -> torch.Tensor:
    """
    Depth of every voxel in the forward-donor graph: 0 for a voxel whose
    forward donors are all boundary, otherwise 1 + the largest depth among its
    forward donors.  Sweeping the transport update in order of depth makes
    every forward donor final before its dependant is visited.

    forward_donors : (N, ndim) long — for each voxel, the vector index of its
                     forward donor along each axis, or N for none.
    Returns depth  : (N,) long.

    Algorithm: topological peeling.  Each voxel keeps a count of forward
    donors not yet resolved.  Level 0 is the set of voxels whose count is
    zero.  Peeling a level decrements the count of every voxel that depends
    on a peeled voxel; those that reach zero form the next level.  Each voxel
    is peeled once and each edge traversed once, so the work is O(N·ndim)
    plus a small fixed cost per level, against O(N·levels) for the fixed-point
    relaxation  depth ← 1 + max(depth of donors)  it replaces (ND v1.0–1.1).
    The two give identical depths; the equality test is in the test script.

    The forward graph is acyclic because its edges go strictly upstream in φ,
    so every voxel is eventually peeled.  Before returning, the function
    checks that this happened and that depth[donor] < depth[voxel] on every
    forward edge, which is the property the sweep's exactness rests on.
    """
    device = forward_donors.device
    ndim   = forward_donors.shape[1]
    PAD    = N

    # Dependants of every voxel (the reverse edges), as one array sorted by
    # donor, with per-donor start offset and count:
    #   dependants[start[d] : start[d] + count[d]]  are the voxels that have d as a forward donor.
    voxel   = torch.arange(N, device=device).repeat_interleave(ndim)
    donor   = forward_donors.reshape(-1)
    is_edge = donor < PAD
    voxel, donor = voxel[is_edge], donor[is_edge]
    by_donor   = torch.argsort(donor)
    dependants = voxel[by_donor]
    count      = torch.bincount(donor, minlength=N)
    start      = torch.cumsum(count, dim=0) - count

    unresolved = (forward_donors < PAD).sum(dim=1)            # forward donors not yet peeled
    depth      = torch.full((N,), -1, dtype=torch.long, device=device)
    level      = (unresolved == 0).nonzero().flatten()
    k = 0
    while level.numel():
        depth[level] = k
        # Concatenate the dependant slices of all voxels in this level
        n_dep   = count[level]
        offsets = torch.arange(int(n_dep.sum().item()), device=device) \
                  - torch.repeat_interleave(torch.cumsum(n_dep, dim=0) - n_dep, n_dep)
        deps    = dependants[torch.repeat_interleave(start[level], n_dep) + offsets]
        unresolved.scatter_add_(0, deps, -torch.ones_like(deps))
        level = torch.unique(deps[unresolved[deps] == 0])
        k += 1

    # Certificates
    if (depth < 0).any():
        raise RuntimeError(f"{int((depth < 0).sum())} voxel(s) never reached by the causal "
                           f"ordering: the forward-donor graph is not acyclic.")
    depth_pad = torch.cat([depth, torch.tensor([-1], device=device)])
    if not (depth_pad[forward_donors] < depth[:, None]).all():
        raise RuntimeError("Causal ordering violated: a forward donor is not shallower than its dependant.")
    return depth


def solve_thickness_field(potential: torch.Tensor, masks: MaskSet, grad_field: GradientField,
                          spacing: Sequence[float], max_iters: int = 100, tol: float = 1e-4,
                          inward: bool = False, label: str = "",
                          datum: str = "upwind") -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Solve  v·∇T = 1,  T = 0 on the upstream boundary,  v = ±∇φ/|∇φ|,
    by first-order upwind differences swept in exact causal order.

    Discretisation.  At region voxel i the upwind donor along axis a is the
    neighbour at i_a − 1 if v_a > 0, else i_a + 1, with weight w_a = |v_a|/h_a:

        T_i = ( Σ_a w_a T_{d_a} + 1 ) / Σ_a w_a ,

    a donor outside the region contributing T = 0.  For unit spacing this is
    the 2D v3.8 scheme ( Σ|v_a| T_d + h ) / Σ|v_a|.

    Causal order.  An edge i → d is forward if the donor is upstream in φ
    (φ_d > φ_i for WM→pial flow, φ_d < φ_i for pial→WM).  The forward graph is
    acyclic, so every voxel has a depth = 1 + max depth of its forward donors
    (0 when they are all boundary), computed by causal_depths; sweeping by
    depth makes every forward donor final before its dependant is visited, so
    one sweep solves the forward system.  Back-edges (donor downstream in φ, which happens only
    where a velocity component is at noise level and the discrete φ along
    that axis is non-monotone) are read from the previous sweep; the
    iteration converges geometrically with ratio at most the largest relative
    back-edge weight, which is printed.

    Representation.  Everything is on the compacted vector of N region
    voxels; donors are (N, ndim) indices into T padded with a trailing zero
    standing for every boundary donor.  The grid appears only at the final
    scatter.

    Post-processing.  Stalled voxels (|∇φ| below NOISE_FLOOR per voxel) get
    the iterated 2·ndim-neighbour average (harmonic fill).  Then T is shifted
    so that the datum moves from the boundary voxel centres to the boundary
    faces:  datum="upwind" (default) subtracts half the local upwind step,
    0.5 / Σ_a(|v_a|/h_a), which is where the staircase face lies on average
    (exact for axis-aligned flow, where it equals 0.5h);  datum="voxel"
    subtracts 0.5h (the |v|-weighted mean spacing when anisotropic), the 2D
    v3.8 convention, which over-corrects oblique flow.  See module docstring.

    Returns (T on the grid, zero outside region; unit velocity (ndim, *shape)).
    """
    device = potential.device
    ndim   = potential.ndim
    shape  = potential.shape
    pfx    = f"[{label}] " if label else ""
    region = masks.region
    h      = torch.tensor([float(s) for s in spacing], dtype=torch.float32, device=device)

    # 1. Unit velocity (full grid; also returned for the streamlines)
    vel = grad_field.unit_velocity(inward)                              # (ndim, *shape)

    # 2. Compact the region
    idx = region.nonzero(as_tuple=False)                                 # (N, ndim)
    N   = idx.shape[0]
    T_grid = torch.zeros(shape, dtype=torch.float32, device=device)
    if N == 0:
        return T_grid, vel
    cols = tuple(idx.T)
    lin  = torch.full(shape, -1, dtype=torch.long, device=device)
    lin[cols] = torch.arange(N, device=device)
    PAD = N

    def flat(coords):
        """Flat index of each voxel in `coords` (M, ndim), or PAD if not in the region."""
        f = lin[tuple(_clamp_coords(coords, shape).T)]
        return torch.where(f >= 0, f, torch.full_like(f, PAD))

    # 3. Upwind donors and weights
    v_i = vel[(slice(None),) + cols]                                     # (ndim, N)
    W   = (v_i.abs() / h[:, None]).T                                     # (N, ndim)
    donors = []
    for ax in range(ndim):
        coords = idx.clone()
        coords[:, ax] += torch.where(v_i[ax] > 0, -1, 1)
        d = flat(coords)
        donors.append(torch.where(W[:, ax] > 0, d, torch.full_like(d, PAD)))
    D     = torch.stack(donors, dim=1)                                   # (N, ndim)
    denom = W.sum(dim=1).clamp(min=1e-12)

    # 4. Depth over forward edges; level partition
    phi_i   = (-1.0 if inward else 1.0) * potential[cols]
    phi_pad = torch.cat([phi_i, torch.tensor([float("inf")], device=device)])
    fwd     = phi_pad[D] > phi_i[:, None]
    D_f     = torch.where(fwd, D, torch.full_like(D, PAD))

    depth    = causal_depths(D_f, N)                                     # (N,) exact, self-checked
    n_levels = int(depth.max().item()) + 1
    order    = torch.argsort(depth)
    ends     = torch.cumsum(torch.bincount(depth, minlength=n_levels), dim=0).tolist()
    levels   = [order[s:e] for s, e in zip([0] + ends[:-1], ends)]

    back = (~fwd) & (D < N)
    if back.any():
        w_back = (W / denom[:, None])[back]
        print(f"{pfx}{N} voxels, {n_levels} causal levels, {int(back.sum())} back-edge(s) "
              f"(max relative weight {w_back.max().item():.2f}).")
    else:
        print(f"{pfx}{N} voxels, {n_levels} causal levels, no back-edges.")

    # 5. Level-ordered sweeps
    T = torch.zeros(N + 1, dtype=torch.float32, device=device)
    for it in range(1, max_iters + 1):
        T_old = T[:N].clone()
        for sl in levels:
            T[sl] = ((W[sl] * T[D[sl]]).sum(dim=1) + 1.0) / denom[sl]
        diff = (T[:N] - T_old).abs().max().item()
        if diff < tol:
            print(f"{pfx}Thickness field converged in {it} sweep(s).")
            break
    else:
        print(f"{pfx}Warning: thickness field did not converge after {max_iters} sweeps "
              f"(last Δ={diff:.3e}).")

    # 6. Harmonic fill for stalled voxels
    stalled = (grad_field.to_grid(grad_field.gn_vox)[cols] < NOISE_FLOOR).nonzero().flatten()
    if stalled.numel():
        print(f"{pfx}Harmonic fill: {stalled.numel()} stalled voxel(s); "
              f"replacing upwind value with {2 * ndim}-neighbour average.")
        nb = []
        for ax in range(ndim):
            for step in (-1, 1):
                coords = idx[stalled].clone()
                coords[:, ax] += step
                nb.append(flat(coords))
        nb = torch.stack(nb, dim=1)                                      # (S, 2·ndim); PAD reads 0
        for fill_it in range(1, 501):
            T_prev     = T[stalled].clone()
            T[stalled] = T[nb].mean(dim=1)
            if (T[stalled] - T_prev).abs().max().item() < tol:
                print(f"{pfx}  Fill converged in {fill_it} pass(es).")
                break
        else:
            print(f"{pfx}  Warning: harmonic fill did not converge in 500 passes.")

    # 7. Scatter with the upstream datum shift (boundary voxel centres → faces)
    if datum == "upwind":
        shift = 0.5 / denom                                              # half the local upwind step
    elif datum == "voxel":
        shift = 0.5 * (v_i.abs() * h[:, None]).sum(dim=0) / v_i.abs().sum(dim=0).clamp(min=1e-12)
    else:
        raise ValueError(f"datum must be 'upwind' or 'voxel', got {datum!r}")
    T_grid[cols] = (T[:N] - shift).clamp(min=0.0)
    return T_grid, vel


# -------------------------------------------------------------------------
# φ = 0 isosurface, seeds, streamlines
# -------------------------------------------------------------------------

def medial_surface(potential: torch.Tensor):
    """
    The φ = 0 isosurface in voxel-index coordinates: (points (P, ndim), faces).
    2D: all find_contours polylines concatenated, faces None.
    3D: marching-cubes vertices and triangles.
    """
    phi = potential.detach().cpu().numpy()
    if phi.ndim == 2:
        contours = measure.find_contours(phi, level=0.0)
        pts = np.concatenate(contours, axis=0) if contours else np.zeros((0, 2))
        return pts.astype(np.float32), None
    verts, faces, _, _ = measure.marching_cubes(phi, level=0.0)
    return verts.astype(np.float32), faces


def pick_seeds(points: np.ndarray, region: torch.Tensor, n_seeds: int) -> torch.Tensor:
    """n_seeds points evenly spaced along the isosurface vertex list, restricted to the region."""
    if len(points) == 0 or n_seeds <= 0:
        return torch.zeros((0, region.ndim), dtype=torch.float32, device=region.device)
    pts = torch.as_tensor(points, device=region.device, dtype=torch.float32)
    vox = _clamp_coords(pts.round().long(), region.shape)
    pts = pts[region[tuple(vox.T)]]
    sel = torch.linspace(0, len(pts) - 1, min(n_seeds, len(pts)), device=pts.device).round().long()
    return pts[sel]


def snap_to_region_edge(p_in: torch.Tensor, p_out: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """
    Exact first intersection of the chords p_in → p_out with the voxel-face
    boundary of `region`.  Voxel i occupies Π_a [i_a − ½, i_a + ½], so the
    boundary lies on half-integer planes; the chord crosses the plane
    x_a = i_a + ½ at t = (plane − p_in,a) / d_a, and leaves the region at the
    smallest t ∈ [0, 1] whose entered voxel is not in `region`.  Along one axis
    a chord of extent |d_a| ≤ L crosses at most ⌈L⌉ + 1 planes, enumerated
    outward from p_in.  Preconditions: p_in rounds into the region, p_out
    rounds out of it (how callers detect an exit), so the fallback t = 1 is
    never taken.  From 2D v3.6, generalised to any dimension.
    """
    shape = region.shape
    ndim  = p_in.shape[1]
    d     = p_out - p_in
    one   = torch.ones_like(d[:, 0])
    K     = int(np.ceil(d.abs().max().item())) + 1 if d.numel() else 1
    t_best = one.clone()

    for ax in range(ndim):
        coord, da = p_in[:, ax], d[:, ax]
        step  = torch.sign(da)
        safe  = torch.where(da == 0, one, da)
        first = torch.where(step > 0, torch.floor(coord + 0.5) + 0.5,
                                      torch.ceil(coord - 0.5) - 0.5)
        for k in range(K):
            plane = first + k * step
            t     = (plane - coord) / safe
            valid = (da != 0) & (t >= 0.0) & (t <= 1.0)
            ent   = p_in + t[:, None] * d
            ent[:, ax] = plane + 0.5 * step                         # centre beyond the plane
            vox   = _clamp_coords(ent.round().long(), shape)
            exits = ~region[tuple(vox.T)]
            cand  = valid & exits & (t < t_best)
            t_best = torch.where(cand, t, t_best)
    return p_in + t_best[:, None] * d


def compute_streamlines(seeds: torch.Tensor, vel: torch.Tensor, region: torch.Tensor,
                        step_h: float = 0.5, max_steps: int = 2000):
    """
    Batched RK4 streamlines through the unit velocity field `vel`
    ((ndim, *shape), pointing WM→pial), traced both ways from each seed.
    All seeds advance together; each RK4 stage is one multilinear sample of
    `vel` for all active seeds, renormalised to unit length.  A seed stops
    when its position rounds to a voxel outside the region; its last vertex is
    the exact intersection of the final chord with the region boundary.
    Returns a list of (n_i, ndim) numpy arrays in voxel-index coordinates.
    """
    device = vel.device
    ndim   = vel.shape[0]
    N      = seeds.shape[0]
    if N == 0:
        return []
    seeds = seeds.to(device=device, dtype=torch.float32)

    def sample_vel(pts):
        v   = sample_grid(vel, pts).T                                       # (M, ndim)
        mag = torch.linalg.vector_norm(v, dim=1, keepdim=True).clamp(min=1e-12)
        return v / mag

    def rk4(pts, sign):
        k1 = sample_vel(pts)
        k2 = sample_vel(pts + sign * 0.5 * step_h * k1)
        k3 = sample_vel(pts + sign * 0.5 * step_h * k2)
        k4 = sample_vel(pts + sign * step_h * k3)
        return sign * step_h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    def in_region(pts):
        return region[tuple(_clamp_coords(pts.round().long(), region.shape).T)]

    def sweep(sign):
        pts    = torch.zeros(N, max_steps + 2, ndim, device=device)
        n_pts  = torch.zeros(N, dtype=torch.long, device=device)
        pos    = seeds.clone()
        active = torch.ones(N, dtype=torch.bool, device=device)
        all_idx = torch.arange(N, device=device)
        for _ in range(max_steps):
            if not active.any():
                break
            act = all_idx[active]
            p   = pos[act]
            p_new    = p + rk4(p, sign)
            still_in = in_region(p_new)
            if (~still_in).any():
                ex  = act[~still_in]
                hit = snap_to_region_edge(p[~still_in], p_new[~still_in], region)
                pts[ex, n_pts[ex]] = hit
                n_pts[ex] += 1
            if still_in.any():
                cont = act[still_in]
                pts[cont, n_pts[cont]] = p_new[still_in]
                n_pts[cont] += 1
                pos[cont] = p_new[still_in]
            active[act[~still_in]] = False
        return pts, n_pts

    pts_wm,   n_wm   = sweep(-1.0)      # against the WM→pial velocity: WM-ward arm
    pts_pial, n_pial = sweep(+1.0)      # pial-ward arm
    lines = []
    for i in range(N):
        arm_pial = pts_pial[i, :n_pial[i]]
        arm_wm   = pts_wm[i, :n_wm[i]].flip(0)
        lines.append(torch.cat([arm_wm, seeds[i:i + 1], arm_pial], dim=0).cpu().numpy())
    return lines


def streamline_lengths(lines, spacing) -> np.ndarray:
    """Physical arc length of each streamline."""
    h = np.asarray(spacing, dtype=np.float32)
    return np.array([np.linalg.norm(np.diff(p, axis=0) * h, axis=1).sum() for p in lines], dtype=np.float32)


# -------------------------------------------------------------------------
# Statistics
# -------------------------------------------------------------------------

def pial_adjacent_thickness_stats(T_w2p, masks, vel, spacing, datum: str = "upwind"):
    """
    Mean, SD and values of T_w2p at region voxels adjacent to the outside mask,
    plus the pial-side datum shift (half the local upwind step, or h/2 for
    datum="voxel"; see solve_thickness_field).  Gyral-weighted: the pial
    surface oversamples gyral crowns.
    """
    struct   = np.ones((3,) * T_w2p.ndim, dtype=bool)
    outside_adj = torch.as_tensor(ndimage.binary_dilation(masks.outside.cpu().numpy(), structure=struct),
                                  device=T_w2p.device)
    pial_adj = outside_adj & masks.region
    if not pial_adj.any():
        return None
    h   = torch.tensor([float(x) for x in spacing], dtype=torch.float32, device=T_w2p.device)
    v   = vel[(slice(None),) + tuple(pial_adj.nonzero(as_tuple=False).T)].abs()     # (ndim, M)
    if datum == "upwind":
        shift = 0.5 / (v / h[:, None]).sum(dim=0).clamp(min=1e-12)
    else:
        shift = 0.5 * (v * h[:, None]).sum(dim=0) / v.sum(dim=0).clamp(min=1e-12)
    vals = T_w2p[pial_adj] + shift
    return float(vals.mean()), float(vals.std(unbiased=True)), vals


def medial_thickness_stats(T_p2m, T_w2m, medial_mask):
    """Mean, SD and values of T_p2m + T_w2m on the medial band (evenly weighted across sulci and gyri)."""
    vals = T_p2m[medial_mask] + T_w2m[medial_mask]
    if vals.numel() < 2:
        return None
    return float(vals.mean()), float(vals.std(unbiased=True)), vals


def print_gradient_diagnostics(grad_field: GradientField, masks_half: MaskSet, label: str):
    """Counts of stalled and slow-convergence voxels in a half-region (printed; not drawn in 3D)."""
    g = grad_field.to_grid(grad_field.gn_vox)
    stalled = ((g < NOISE_FLOOR) & masks_half.region).sum().item()
    slow    = ((g >= NOISE_FLOOR) & (g < SLOW_THRESH) & masks_half.region).sum().item()
    n_half  = masks_half.region.sum().item()
    print(f"Gradient diagnostics [{label}]: {int(stalled)} stalled, {int(slow)} slow-convergence "
          f"of {int(n_half)} voxels ({100.0 * (stalled + slow) / max(n_half, 1):.3f}%).")


# -------------------------------------------------------------------------
# Plotting and export
# -------------------------------------------------------------------------

def _masked(arr_np, mask_np):
    return np.where(mask_np, arr_np, np.nan)


def create_avthickness_bar(ax, stats, shape, distribution_label="Thickness Distribution"):
    """Average-thickness bar and histogram inset (with Silverman KDE) from (mean, std, vals)."""
    if stats is None:
        return
    mean_t, std_t, vals = stats
    H, W = shape
    y0, x_start = 0.03 * H, 0.65 * W
    ax.plot([x_start, x_start + mean_t], [y0, y0], color="red", linewidth=3.0)
    ax.text(0.99 * W, y0 - 0.005 * H, f"average thickness ± SD = {mean_t:.3f} ± {std_t:.3f}",
            color="red", fontsize=8, va="top", ha="right")   # right-anchored: stays inside the axes
    inset = ax.inset_axes([0.79, 0.06, 0.20, 0.20])
    data  = vals.cpu().numpy()
    inset.set_facecolor((0, 0, 0, 0.30))
    inset.hist(data, bins=30, density=True, color="white", linewidth=0.2)
    inset.tick_params(axis='both', which='major', labelsize=6, colors="white")
    for x, ls in ((mean_t, "-"), (mean_t - std_t, "--"), (mean_t + std_t, "--")):
        inset.axvline(x, color="red", linestyle=ls, linewidth=1.0)
    inset.set_title(distribution_label, fontsize=7, color="white")
    if data.std() > 0:
        xs = np.linspace(data.min(), data.max(), 300)
        bw = 1.06 * data.std() * len(data) ** (-1 / 5)
        kde = np.exp(-0.5 * ((xs[:, None] - data[None, :]) / bw) ** 2).sum(1) / (len(data) * bw * np.sqrt(2 * np.pi))
        inset.plot(xs, kde, color="red", linewidth=1.5)
    for spine in inset.spines.values():
        spine.set_linewidth(0.5); spine.set_edgecolor("white")


def thickness_colour_limits(T_np, reg, percentile: float = 99.5):
    """
    Colour limits for a thickness map: (vmin, vmax, clipped).
    vmin is the minimum of T over the region; vmax is the given percentile of T
    over the region (the maximum if percentile is 100).  clipped says whether
    any region value lies above vmax.  Display only: the field is not altered.
    """
    vals = T_np[reg]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None, None, False
    vmax = float(vals.max()) if percentile >= 100 else float(np.percentile(vals, percentile))
    return float(vals.min()), vmax, bool(vals.max() > vmax)


def plot_2d(potential, T_w2p, masks, lines, spacing, stats, distribution_label, tmax_percentile: float = 99.5):
    """Potential and thickness maps with streamlines (streamlines coloured by arc length on the T map)."""
    reg = masks.region.cpu().numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    im1 = ax1.imshow(_masked(potential.cpu().numpy(), reg), cmap='coolwarm', origin='lower', interpolation='nearest')
    for p in lines:
        ax1.plot(p[:, 1], p[:, 0], color='black', linewidth=1.0)
    fig.colorbar(im1, ax=ax1, label='Potential', fraction=0.046, pad=0.04)
    T_np = T_w2p.cpu().numpy()
    t_min, t_max, clipped = thickness_colour_limits(T_np, reg, tmax_percentile)
    im2 = ax2.imshow(_masked(T_np, reg), cmap='viridis', origin='lower', interpolation='nearest',
                     vmin=t_min, vmax=t_max)
    if lines:
        cmap = plt.get_cmap('viridis')
        for p, L in zip(lines, streamline_lengths(lines, spacing)):
            ax2.plot(p[:, 1], p[:, 0], color=cmap(im2.norm(L)), linewidth=1.0)
    fig.colorbar(im2, ax=ax2, label='Thickness', fraction=0.046, pad=0.04,
                 extend='max' if clipped else 'neither')
    create_avthickness_bar(ax2, stats, T_w2p.shape, distribution_label)
    for ax, title in ((ax1, 'Potential field'), (ax2, 'Thickness field')):
        ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title)
    plt.tight_layout()
    return fig


def plot_3d(potential, T_w2p, masks, spacing, stats, distribution_label, tmax_percentile: float = 99.5):
    """Three orthogonal slices through the region centroid: φ (top row) and T_w2p (bottom row)."""
    reg = masks.region.cpu().numpy()
    centre = np.round(np.argwhere(reg).mean(axis=0)).astype(int)
    phi_np, T_np = potential.cpu().numpy(), T_w2p.cpu().numpy()
    names = ("z", "y", "x")
    t_min, t_max, clipped = thickness_colour_limits(T_np, reg, tmax_percentile)
    fig = plt.figure(figsize=(14, 9))
    gs  = gridspec.GridSpec(2, 3, figure=fig)
    for row, (vol, cmap, label) in enumerate(((phi_np, 'coolwarm', 'Potential'), (T_np, 'viridis', 'Thickness'))):
        for col in range(3):
            ax  = fig.add_subplot(gs[row, col])
            sl  = [slice(None)] * 3
            sl[col] = centre[col]
            img = _masked(vol[tuple(sl)], reg[tuple(sl)])
            keep = [a for a in range(3) if a != col]              # remaining axes (row, col) of the image
            lims = dict(vmin=t_min, vmax=t_max) if row == 1 else {}   # one scale for the three T slices
            im = ax.imshow(img, cmap=cmap, origin='lower', interpolation='nearest',
                           aspect=float(spacing[keep[0]]) / float(spacing[keep[1]]), **lims)
            ax.set_title(f"{label}, {names[col]} = {centre[col]}", fontsize=10)
            ax.axis('off')
            if col == 2:
                fig.colorbar(im, ax=ax, label=label, fraction=0.046, pad=0.04,
                             extend='max' if (row == 1 and clipped) else 'neither')
            if row == 1 and col == 0:
                create_avthickness_bar(ax, stats, img.shape, distribution_label)
    plt.tight_layout()
    return fig


def write_ply(path, verts_phys: np.ndarray, faces: np.ndarray, scalar: np.ndarray, name="thickness"):
    """ASCII PLY of a triangle mesh with one per-vertex scalar."""
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(verts_phys)}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write(f"property float {name}\n")
        f.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
        np.savetxt(f, np.column_stack([verts_phys, scalar]), fmt="%.6g")
        np.savetxt(f, np.column_stack([np.full(len(faces), 3), faces]), fmt="%d")


# -------------------------------------------------------------------------
# Main orchestration
# -------------------------------------------------------------------------

def run_pipeline(masks: MaskSet, spacing, n_gradients: int = 32, precond="jacobi", omega=1.0,
                 min_component: int = 100, want_streamlines: bool = True, datum: str = "upwind"):
    """
    Everything from region cleaning to streamlines, returned as a dict.  Kept
    separate from argument parsing and plotting so it can be timed and tested.
    """
    masks = masks._replace(region=remove_isolated_region_voxels(
        masks.region, masks.inner, masks.outside, min_size=min_component))
    cleaned, n_corr = remove_corridor_voxels(masks.region, masks.inner, masks.outside)
    if n_corr > 0:
        masks = masks._replace(region=cleaned)
        print(f"Corridor removal: {n_corr} voxel(s) eliminated "
              f"({int(masks.region.sum())} region voxels remain).")
    print(f"Grid {tuple(masks.region.shape)}, spacing {tuple(spacing)}: "
          f"inner {int(masks.inner.sum())}, region {int(masks.region.sum())}, "
          f"outside {int(masks.outside.sum())} voxels.")

    potential, iters, op = solve_laplace(masks.inside, masks.outside, spacing=spacing,
                                         precond=precond, omega=omega)
    print(f"Laplace solver converged in {iters} iterations.")

    grad_field  = compute_gradient_field(potential, op, spacing)
    medial_mask = medial_band(potential, masks.region)
    print(f"Medial band: {int(medial_mask.sum())} voxels "
          f"({100.0 * medial_mask.sum().item() / max(masks.region.sum().item(), 1):.1f}% of region).")

    pial_half = ((potential <= 0.0) & masks.region) | medial_mask
    wm_half   = ((potential >= 0.0) & masks.region) | medial_mask
    masks_p2m = masks._replace(region=pial_half)
    masks_w2m = masks._replace(region=wm_half)

    T_w2p, vel = solve_thickness_field(potential, masks,     grad_field, spacing, inward=False, label="full", datum=datum)
    T_p2m, _   = solve_thickness_field(potential, masks_p2m, grad_field, spacing, inward=True,  label="p2m ", datum=datum)
    T_w2m, _   = solve_thickness_field(potential, masks_w2m, grad_field, spacing, inward=False, label="w2m ", datum=datum)

    print_gradient_diagnostics(grad_field, masks_p2m, "pial→medial")
    print_gradient_diagnostics(grad_field, masks_w2m, "WM→medial")

    surface_pts, surface_faces = medial_surface(potential)
    lines = []
    if want_streamlines and n_gradients > 0:
        seeds = pick_seeds(surface_pts, masks.region, n_gradients)
        lines = compute_streamlines(seeds, vel, masks.region)

    return dict(masks=masks, potential=potential, grad_field=grad_field, medial_mask=medial_mask,
                T_w2p=T_w2p, T_p2m=T_p2m, T_w2m=T_w2m, vel=vel, lines=lines,
                surface_pts=surface_pts, surface_faces=surface_faces, laplace_iters=iters)


def main():
    parser = argparse.ArgumentParser(description="Laplace cortical thickness via transport equation (2D / 3D)")
    parser.add_argument('mask1', help="first mask (.csv 2D, .npy/.npz, .nii/.nii.gz)")
    parser.add_argument('mask2', help="second mask")
    parser.add_argument('--spacing', type=float, nargs='+', default=None,
                        help="voxel spacing per axis, grid order (default: NIfTI header or 1)")
    parser.add_argument('--n_gradients', type=int, default=32, help="number of illustrative streamlines")
    parser.add_argument('--medial_thickness', action=argparse.BooleanOptionalAction, default=True,
                        help="report the medial-band distribution (default) or the pial-adjacent one")
    parser.add_argument('--min_component', type=int, default=100, help="smallest region component kept")
    parser.add_argument('--datum', default='upwind', choices=['upwind', 'voxel'],
                        help="boundary datum shift: half the local upwind step (default) or half a voxel (2D v3.8)")
    parser.add_argument('--precond', default='jacobi', choices=['jacobi', 'ssor'])
    parser.add_argument('--omega', type=float, default=1.0)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
    parser.add_argument('--no_plot', action='store_true', help="skip the matplotlib figure")
    parser.add_argument('--tmax_percentile', type=float, default=99.5,
                        help="cap the thickness colour scale at this percentile of T over the region "
                             "(display only; 100 = full range)")
    parser.add_argument('--export', default=None, metavar='PREFIX',
                        help="write PREFIX_fields.npz, PREFIX.png and (3D) PREFIX_medial.ply")
    args = parser.parse_args()
    device = torch.device(args.device)
    if not 0.0 < args.tmax_percentile <= 100.0:
        parser.error("--tmax_percentile must be in (0, 100]")

    M1, sp1 = load_mask(args.mask1, device)
    M2, sp2 = load_mask(args.mask2, device)
    outer, inner = determine_inner_outer(M1, M2)
    masks = build_regions(outer, inner)
    ndim  = masks.region.ndim
    spacing = tuple(args.spacing) if args.spacing else (sp1 or sp2 or (1.0,) * ndim)
    if len(spacing) != ndim:
        raise ValueError(f"--spacing needs {ndim} values, got {len(spacing)}")

    out = run_pipeline(masks, spacing, n_gradients=args.n_gradients, precond=args.precond,
                       omega=args.omega, min_component=args.min_component,
                       want_streamlines=not args.no_plot or args.export is not None, datum=args.datum)
    masks, potential = out['masks'], out['potential']
    T_w2p, T_p2m, T_w2m, medial_mask = out['T_w2p'], out['T_p2m'], out['T_w2m'], out['medial_mask']

    pial_stats   = pial_adjacent_thickness_stats(T_w2p, masks, out['vel'], spacing, args.datum)
    medial_stats = medial_thickness_stats(T_p2m, T_w2m, medial_mask)
    if pial_stats:
        print(f"Pial-adjacent thickness ± SD = {pial_stats[0]:.3f} ± {pial_stats[1]:.3f}")
    if medial_stats:
        print(f"Medial thickness ± SD        = {medial_stats[0]:.3f} ± {medial_stats[1]:.3f}")
    if args.medial_thickness and medial_stats:
        stats, dist_label = medial_stats, "Medial Thickness Distribution"
    else:
        stats, dist_label = pial_stats, "Thickness Distribution"

    if args.export:
        prefix = Path(args.export)
        np.savez_compressed(f"{prefix}_fields.npz", potential=potential.cpu().numpy(),
                            T_w2p=T_w2p.cpu().numpy(), T_p2m=T_p2m.cpu().numpy(), T_w2m=T_w2m.cpu().numpy(),
                            region=masks.region.cpu().numpy(), medial_mask=medial_mask.cpu().numpy(),
                            spacing=np.asarray(spacing))
        if ndim == 3 and out['surface_faces'] is not None and len(out['surface_pts']):
            # Each marching-cubes vertex rounds to the nearer of the two voxels
            # it sits between, i.e. to a medial-band voxel; read T_p2m + T_w2m there.
            vox  = _clamp_coords(torch.as_tensor(out['surface_pts']).round().long(), masks.region.shape)
            T_tot = (T_p2m + T_w2m).cpu()[tuple(vox.T)].numpy()
            write_ply(f"{prefix}_medial.ply", out['surface_pts'] * np.asarray(spacing, dtype=np.float32),
                      out['surface_faces'], T_tot)
        print(f"Exported {prefix}_fields.npz" + (f", {prefix}_medial.ply" if ndim == 3 else ""))

    if not args.no_plot or args.export:
        if ndim == 2:
            fig = plot_2d(potential, T_w2p, masks, out['lines'], spacing, stats, dist_label, args.tmax_percentile)
        else:
            fig = plot_3d(potential, T_w2p, masks, spacing, stats, dist_label, args.tmax_percentile)
        if args.export:
            fig.savefig(f"{args.export}.png", dpi=150)
        if not args.no_plot:
            plt.show()


if __name__ == "__main__":
    main()
