"""
prpd_correction.py  --  single self-contained function

Usage
-----
    from prpd_correction import prpd_correction

    prpd_corrected = prpd_correction(prpd=prpd, waveform=wf)

    # with optional tuning parameters:
    prpd_corrected = prpd_correction(
        prpd=prpd, waveform=wf,
        n_iter=10, seed=0
    )

prpd            : ndarray, shape (n, 2)   columns = [amplitude(signed), phase_deg]
waveform        : ndarray, shape (n, m)   n captured waveforms, m samples each
prpd_corrected  : ndarray, shape (n, 2)   same shape/order as prpd, with the
                                          amplitude sign corrected using
                                          waveform-shape-based polarity
                                          clustering (phase column unchanged).
                                          The two shape clusters are ALWAYS
                                          opposite sign; the overall +/-
                                          orientation is chosen to minimize
                                          sign mismatches against the original
                                          prpd data (a single global choice,
                                          not a per-cluster vote).
"""

import numpy as np


def prpd_correction(prpd: np.ndarray, waveform: np.ndarray,
                    n_iter: int = 10, seed: int = 0) -> np.ndarray:
    """Correct PRPD amplitude signs using waveform-shape-based polarity clustering.

    The recorded sign in prpd[:, 0] can be wrong for some rows. This function
    determines each waveform's polarity purely from its full SHAPE (robust to
    unknown time shift, unknown sign, and noise), which always produces two
    clusters that are exact opposites of each other. The original prpd[:, 0]
    sign does NOT influence the clustering at all.

    The original data IS used for exactly one purpose afterwards: deciding
    the overall ORIENTATION of the result. Since the two clusters are already
    locked as opposites, there are only two possible global sign assignments
    (cluster 0=+1/cluster 1=-1, or cluster 0=-1/cluster 1=+1). Both are
    evaluated, and whichever one produces FEWER sign mismatches against the
    original prpd[:, 0] (summed over the whole dataset) is selected. This is
    a single global decision, not a per-cluster vote -- so a handful of
    mislabeled rows in the original data cannot flip an entire cluster's
    sign the way a per-cluster majority vote could.

    Parameters
    ----------
    prpd : ndarray, shape (n, 2)
        Column 0: recorded amplitude (signed) -- its magnitude is discarded
        and recomputed from the waveform; its sign is used only to choose
        between the two possible global orientations described above.
        Column 1: phase angle in degrees [0, 360) of the 50 Hz system
        voltage at capture time.
    waveform : ndarray, shape (n, m)
        n captured waveforms, m samples each. Row i corresponds to prpd row i.
    n_iter : int, optional
        Max refinement iterations for the iterative template-matching
        clustering (default 10). The loop exits early once labels converge.
    seed : int, optional
        Random seed used only to pick the initial template waveform
        (default 0). Affects which cluster is labeled 0 vs 1 -- harmless,
        since the final orientation is resolved against the original data
        regardless of this arbitrary labeling.

    Returns
    -------
    prpd_corrected : ndarray, shape (n, 2)
        Same shape and row order as `prpd`. Column 1 (phase) is copied
        unchanged. Column 0 (amplitude) is sign-corrected:
        prpd_corrected[i, 0] = sign_i * max(abs(waveform[i, :]))
        where sign_i comes from the waveform's shape-based polarity cluster,
        oriented globally to minimize sign mismatches against the original
        data (see above). Every input row produces exactly one output row --
        low-confidence / ambiguous waveforms still receive the algorithm's
        best-guess sign rather than being dropped.

    Raises
    ------
    ValueError
        If `prpd` is not shape (n, 2), if `waveform` is not 2-dimensional,
        or if prpd.shape[0] != waveform.shape[0] (the two arrays must
        correspond row-by-row to the same set of waveforms).
    """

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------
    prpd = np.asarray(prpd)
    waveform = np.asarray(waveform)

    if prpd.ndim != 2 or prpd.shape[1] != 2:
        raise ValueError(
            f"`prpd` must have shape (n, 2), got shape {prpd.shape}."
        )
    if waveform.ndim != 2:
        raise ValueError(
            f"`waveform` must have shape (n, m), got shape {waveform.shape}."
        )
    if prpd.shape[0] != waveform.shape[0]:
        raise ValueError(
            f"`prpd` has {prpd.shape[0]} rows but `waveform` has "
            f"{waveform.shape[0]} rows. They must match 1:1 -- row i of "
            f"`waveform` must correspond to row i of `prpd`."
        )

    n, m = waveform.shape

    # ------------------------------------------------------------------
    # Nested helper functions
    # ------------------------------------------------------------------
    def _preprocess(x):
        """Mean-center and L2-normalize a single waveform, so only its
        *shape* (not DC offset or amplitude) drives the comparison."""
        x = x - np.mean(x)
        norm = np.linalg.norm(x)
        if norm > 1e-12:
            x = x / norm
        return x

    def _best_shift_and_sign(x, ref):
        """Find the circular shift and sign (+1/-1) of `x` that best matches
        `ref`, via FFT-based cross-correlation (checks both x and -x)."""
        L = len(x)
        X = np.fft.rfft(x, n=2 * L)
        R = np.fft.rfft(ref, n=2 * L)
        corr = np.fft.irfft(X * np.conj(R), n=2 * L)

        pos_peak = np.max(corr)
        neg_peak = np.max(-corr)

        if pos_peak >= neg_peak:
            return pos_peak, 1, int(np.argmax(corr))
        else:
            return neg_peak, -1, int(np.argmax(-corr))

    def _realign(x, shift):
        """Apply the circular shift found by _best_shift_and_sign."""
        return np.roll(x, -shift)

    def _cluster_polarity(wf, n_iter, seed):
        """Iterative template-matching clustering into two polarity groups.
        Returns (polarity, scores) where polarity is {0,1} per waveform
        (arbitrary cluster labels) and scores is the match confidence."""
        wf_proc = np.array([_preprocess(w) for w in wf])
        n_local = wf_proc.shape[0]

        rng = np.random.default_rng(seed)
        template = wf_proc[rng.integers(n_local)].copy()
        signs = np.ones(n_local, dtype=int)
        scores = np.zeros(n_local)
        shifts = np.zeros(n_local, dtype=int)

        for it in range(n_iter):
            new_signs = np.zeros(n_local, dtype=int)
            new_shifts = np.zeros(n_local, dtype=int)
            new_scores = np.zeros(n_local)

            for i in range(n_local):
                score, sign, shift = _best_shift_and_sign(wf_proc[i], template)
                new_signs[i] = sign
                new_shifts[i] = shift
                new_scores[i] = score

            aligned = np.array([
                _realign(wf_proc[i] * new_signs[i], new_shifts[i])
                for i in range(n_local)
            ])
            template = _preprocess(aligned.mean(axis=0))

            n_changed = int(np.sum(new_signs != signs)) if it > 0 else n_local
            signs, shifts, scores = new_signs, new_shifts, new_scores
            if it > 0 and n_changed == 0:
                break

        polarity = (signs == -1).astype(int)
        return polarity, scores

    # ------------------------------------------------------------------
    # Main computation
    # ------------------------------------------------------------------
    polarity, scores = _cluster_polarity(waveform, n_iter=n_iter, seed=seed)

    # The two clusters are opposite polarity by construction (see
    # _cluster_polarity / _best_shift_and_sign), so there are exactly two
    # possible GLOBAL sign assignments:
    #   Option A: cluster 0 -> +1, cluster 1 -> -1
    #   Option B: cluster 0 -> -1, cluster 1 -> +1
    # We pick whichever option minimizes the total number of rows whose
    # corrected sign disagrees with the originally recorded prpd[:, 0] sign.
    # This uses the original data only as a tiebreaker for which absolute
    # polarity is "+" -- it does NOT influence the clustering itself, and
    # a few mislabeled original rows can no longer flip an entire cluster's
    # sign the way the old per-cluster majority vote could.
    max_abs = np.max(np.abs(waveform), axis=1)
    original_sign = np.sign(prpd[:, 0])

    sign_option_a = np.where(polarity == 0, 1, -1)
    sign_option_b = np.where(polarity == 0, -1, 1)

    mismatches_a = int(np.sum(np.sign(sign_option_a) != original_sign))
    mismatches_b = int(np.sum(np.sign(sign_option_b) != original_sign))

    sign_per_row = sign_option_a if mismatches_a <= mismatches_b else sign_option_b

    prpd_corrected = np.empty_like(prpd, dtype=float)
    prpd_corrected[:, 1] = prpd[:, 1]                 # phase unchanged
    prpd_corrected[:, 0] = sign_per_row * max_abs      # corrected amplitude

    return prpd_corrected
