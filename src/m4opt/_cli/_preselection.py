"""Joint preselection of candidate fields for ``schedule-network``.

The preselection picks, across all missions of a network, the fields passed
to the MILP. It is a greedy selection on

.. math::

    g(t) = N(t) + \\beta \\, \\bigl(N_\\mathrm{hole}(t) - H_\\mathrm{created}(t)\\bigr)

where :math:`N(t)` is the probability of the pixels of tile :math:`t` that are
not covered yet, :math:`N_\\mathrm{hole}(t)` the part of it that falls in a
hole of the current coverage, and :math:`H_\\mathrm{created}(t)` the
probability of the holes that adding :math:`t` would create. Holes are the
uncovered pixels of the morphological closure of the covered area, with a
radius of half the width of the smallest candidate. :math:`\\beta` is
``BETA_PER_WEIGHT * overlap_weight``; ``overlap_weight = 0`` is the plain
greedy on new probability.

Only HEALPix pixel indices (NESTED ordering) and pixel probabilities are used,
so the selection can be benchmarked without missions (``benchmarks/overlap``).
"""

import heapq
import time

import healpy as hp
import numpy as np

__all__ = ["BETA_PER_WEIGHT", "coverage_diagnostics", "hole_radius", "preselect"]

#: Hole term weight for ``overlap_weight = 1``, tuned in ``benchmarks/overlap``.
BETA_PER_WEIGHT = 0.375

#: Closure radius, as a fraction of the width of the smallest candidate.
HOLE_RADIUS_FRACTION = 0.5


class _Morphology:
    """Morphology on the pixel graph of a NESTED HEALPix grid (8 neighbours).

    ``mask`` and ``mark`` are scratch buffers, left all False / unused between
    calls.
    """

    def __init__(self, nside, npix):
        self.nside = nside
        self.mask = np.zeros(npix, dtype=bool)
        self.mark = np.zeros(npix, dtype=np.int32)

    def neighbours(self, idx):
        nb = hp.get_all_neighbours(self.nside, idx, nest=True).ravel()
        return nb[nb >= 0]

    def unique(self, idx):
        """Distinct values of ``idx`` (unordered), in O(n) without sorting."""
        idx = np.asarray(idx, dtype=np.int64)
        pos = np.arange(len(idx), dtype=np.int32)
        self.mark[idx] = pos
        return idx[self.mark[idx] == pos]

    def dilate(self, idx, r, layers=False):
        """Return the pixels within ``r`` steps of ``idx``, ordered by distance.

        With ``layers=True``, also return ``sizes`` such that
        ``res[:sizes[k]]`` is the dilation by ``k``.
        """
        mask = self.mask
        frontier = self.unique(idx)
        mask[frontier] = True
        out = [frontier]
        for _ in range(r):
            nb = self.neighbours(frontier)
            nb = self.unique(nb[~mask[nb]])
            if nb.size == 0:
                break
            mask[nb] = True
            out.append(nb)
            frontier = nb
        res = np.concatenate(out)
        mask[res] = False
        if not layers:
            return res
        sizes = np.cumsum([len(o) for o in out])
        return res, np.concatenate([sizes, np.full(r + 1 - len(sizes), sizes[-1])])

    def closure(self, idx, r):
        """Morphological closing: dilation, then erosion, by ``r``."""
        dil = self.dilate(idx, r)
        if r <= 0 or dil.size == 0:
            return dil
        mask = self.mask
        mask[dil] = True
        nb = self.neighbours(dil)
        shell = self.unique(nb[~mask[nb]])  # outside pixels next to the dilation
        mask[dil] = False
        # The erosion removes the pixels within r steps of the outside.
        removed = self.dilate(shell, r)
        mask[removed] = True
        res = dil[~mask[dil]]
        mask[removed] = False
        return res


def hole_radius(fps, fraction=HOLE_RADIUS_FRACTION):
    """Closure radius in pixels: ``fraction`` of the smallest candidate width."""
    widths = [np.sqrt(len(fp)) for fl in fps.values() for fp in fl]
    return max(1, round(fraction * min(widths))) if widths else 1


class HoleAwareGreedy:
    """Greedy selection on the hole-aware gain (see the module docstring).

    The gain is not monotone (a pixel becomes a hole when its neighbours get
    covered), so the lazy-greedy shortcut does not apply. Instead:

    - the heap holds the bound ``N + beta N_hole`` (exact since the penalty is
      non-negative); after each pick, the bound of every candidate touching
      the region where coverage or holes changed is recomputed;
    - the exact gain (one local closure) is only computed for candidates whose
      bound exceeds the best exact gain found for the current pick, and is
      cached until a pick lands close enough to change it.

    The result is the exact greedy selection for this gain.
    """

    def __init__(self, pix_prob, fps, nside, beta, radius_px):
        self.p = np.asarray(pix_prob, dtype=float)
        self.beta = beta
        self.r = radius_px
        self.morph = _Morphology(nside, len(self.p))
        self.counts = np.zeros(len(self.p), dtype=np.int32)
        self.hole = np.zeros(len(self.p), dtype=bool)
        # Candidates numbered globally; pixel -> candidates as a sorted index.
        self.keys = [(name, i) for name, fl in fps.items() for i in range(len(fl))]
        self.fp = [np.asarray(fps[name][i]) for name, i in self.keys]
        pix = np.concatenate(self.fp)
        cid = np.repeat(np.arange(len(self.fp)), [len(fp) for fp in self.fp])
        order = np.argsort(pix, kind="stable")
        self.pix_sorted, self.cid_sorted = pix[order], cid[order]

    def touching(self, region):
        """Return the candidates with at least one pixel in ``region``."""
        lo = np.searchsorted(self.pix_sorted, region, "left")
        n = np.searchsorted(self.pix_sorted, region, "right") - lo
        idx = np.repeat(lo - np.cumsum(n) + n, n) + np.arange(n.sum())
        return np.unique(self.cid_sorted[idx])

    def bound(self, c):
        """``N + beta N_hole``, an upper bound of the gain."""
        fp = self.fp[c]
        p, new = self.p[fp], self.counts[fp] == 0
        return p[new].sum() + self.beta * p[new & self.hole[fp]].sum()

    def exact(self, c):
        """``bound - beta H_created``."""
        fp, r, morph = self.fp[c], self.r, self.morph
        # New holes lie within 2r of the tile and depend on coverage within 4r.
        local, sizes = morph.dilate(fp, 4 * r, layers=True)
        window = local[: sizes[2 * r]]
        is_tile = np.arange(len(local)) < len(fp)  # dilate lists fp first
        closed = morph.closure(local[(self.counts[local] > 0) | is_tile], r)
        mask = morph.mask
        mask[closed] = True
        in_closure = window[mask[window]]
        mask[closed] = False
        mask[fp] = True
        created = in_closure[
            (self.counts[in_closure] == 0) & ~mask[in_closure] & ~self.hole[in_closure]
        ]
        mask[fp] = False
        return self.bound(c) - self.beta * self.p[created].sum()

    def _add(self, c):
        """Cover tile ``c``; return the region where holes may have changed."""
        fp, r, morph = self.fp[c], self.r, self.morph
        self.counts[fp] += 1
        local, sizes = morph.dilate(fp, 4 * r, layers=True)
        window = local[: sizes[2 * r]]
        closed = morph.closure(local[self.counts[local] > 0], r)
        inside = np.zeros(len(self.p), dtype=bool)
        inside[closed] = True
        self.hole[window] = inside[window] & (self.counts[window] == 0)
        return window

    def run(self, max_fields):
        """Select up to ``max_fields[name]`` candidates of each mission.

        Returns
        -------
        selected : dict
            Mission name -> candidate indices, in selection order.
        new_mass : dict
            Mission name -> new probability brought by each pick.
        """
        names = list(max_fields)
        selected = {n: [] for n in names}
        new_mass = {n: [] for n in names}
        full = {n for n in names if max_fields[n] <= 0}
        stamp = np.zeros(len(self.keys), dtype=np.int64)  # -1 once selected
        heap = [(-self.bound(c), 0, c) for c in range(len(self.keys))]
        heapq.heapify(heap)
        cache = {}
        version = 0
        while heap and len(full) < len(names):
            # Pop bounds until none can beat the best exact gain.
            best, best_c, popped = -np.inf, None, []
            while heap:
                neg_bound, st, c = heap[0]
                if st != stamp[c] or self.keys[c][0] in full:
                    heapq.heappop(heap)
                    continue
                if -neg_bound <= best:
                    break
                popped.append(heapq.heappop(heap))
                if c not in cache:
                    cache[c] = self.exact(c)
                if cache[c] > best:
                    best, best_c = cache[c], c
            if best_c is None or best <= 0:
                break
            for item in popped:
                if item[2] != best_c:
                    heapq.heappush(heap, item)

            name, i = self.keys[best_c]
            fp = self.fp[best_c]
            selected[name].append(i)
            new_mass[name].append(float(self.p[fp][self.counts[fp] == 0].sum()))
            window = self._add(best_c)
            version += 1
            stamp[best_c] = -1
            # An exact gain depends on dilate(fp_c, 4r); the pick changed
            # dilate(fp, 2r).
            for c in self.touching(self.morph.dilate(fp, 6 * self.r)):
                cache.pop(c, None)
            for c in self.touching(window):
                if stamp[c] >= 0 and self.keys[c][0] not in full:
                    stamp[c] = version
                    heapq.heappush(heap, (-self.bound(c), version, c))
            if len(selected[name]) >= max_fields[name]:
                full.add(name)
        return selected, new_mass


def preselect(pix_prob, fps, max_fields, nside, overlap_weight):
    """Jointly preselect candidate fields of several missions.

    Parameters
    ----------
    pix_prob : array
        Probability of each NESTED HEALPix pixel.
    fps : dict
        Mission name -> list of footprints (arrays of pixel indices).
    max_fields : dict
        Mission name -> maximum number of fields to preselect.
    nside : int
        HEALPix resolution of ``pix_prob``.
    overlap_weight : float
        Weight of the hole term; 0 is the plain greedy on new probability.

    Returns
    -------
    selected : dict
        Mission name -> sorted list of selected candidate indices.
    info : dict
        ``runtime_s`` and ``new_mass`` (new probability of each pick, in
        selection order).
    """
    t0 = time.perf_counter()
    if not any(len(fl) for fl in fps.values()):
        return {n: [] for n in fps}, {
            "runtime_s": 0.0,
            "new_mass": {n: [] for n in fps},
        }
    greedy = HoleAwareGreedy(
        pix_prob, fps, nside, BETA_PER_WEIGHT * overlap_weight, hole_radius(fps)
    )
    selected, new_mass = greedy.run(max_fields)
    info = {"runtime_s": time.perf_counter() - t0, "new_mass": new_mass}
    return {n: sorted(s) for n, s in selected.items()}, info


def coverage_diagnostics(pix_prob, fps, selected, nside, radius_px, new_mass=None):
    """Coverage and hole diagnostics of a selection.

    Holes are the uncovered pixels of the closure (radius ``radius_px``) of
    the covered area. They are *reachable* if some candidate contains them,
    *structural* otherwise.

    Parameters
    ----------
    pix_prob : array
        Probability of each NESTED HEALPix pixel.
    fps : dict
        Mission name -> list of candidate footprints.
    selected : dict
        Mission name -> selected candidate indices.
    nside : int
        HEALPix resolution.
    radius_px : int
        Closure radius in pixels.
    new_mass : dict, optional
        Mission name -> new probability of each pick. If given, also report
        ``hole_mass_worth``: the reachable holes that an unselected candidate
        could fill while bringing more new probability than the weakest pick
        of its mission.

    Returns
    -------
    dict
        Probability masses and pixel counts.
    """
    p = np.asarray(pix_prob, dtype=float)
    counts = np.zeros(len(p), dtype=np.int32)
    reachable = np.zeros(len(p), dtype=bool)
    for name, fl in fps.items():
        for fp in fl:
            reachable[fp] = True
        for i in selected[name]:
            counts[fl[i]] += 1
    covered = counts > 0
    hole = np.zeros(len(p), dtype=bool)
    hole[_Morphology(nside, len(p)).closure(np.flatnonzero(covered), radius_px)] = True
    hole &= ~covered
    out = {
        "p_union": float(p[covered].sum()),
        "p_redundant": float((p * np.maximum(counts - 1, 0)).sum()),
        "hole_mass_reachable": float(p[hole & reachable].sum()),
        "hole_mass_structural": float(p[hole & ~reachable].sum()),
        "hole_npix_reachable": int((hole & reachable).sum()),
        "hole_npix_structural": int((hole & ~reachable).sum()),
        "n_selected": {k: len(v) for k, v in selected.items()},
    }
    if new_mass is not None:
        worth = np.zeros(len(p), dtype=bool)
        for name, fl in fps.items():
            if not new_mass[name]:
                continue
            threshold = min(new_mass[name])
            chosen = set(selected[name])
            for i, fp in enumerate(fl):
                in_hole = hole[fp] & reachable[fp]
                if (
                    i not in chosen
                    and in_hole.any()
                    and p[fp][~covered[fp]].sum() >= threshold
                ):
                    worth[fp[in_hole]] = True
        out["hole_mass_worth"] = float(p[worth].sum())
    return out
