#lhq_202600827

# ~ lhq@hongqun-HP-ZBook-Studio-15-6-inch-G8-Mobile-Workstation-PC:~/pdv64/workspace64$ source ~/tf214_conv/bin/activate
# ~ (tf214_conv) lhq@hongqun-HP-ZBook-Studio-15-6-inch-G8-Mobile-Workstation-PC:~/pdv64/workspace64$

# Auto trigger level: "alternate_mode"
# resample_for_prpd: "no_of_cluster" (no-of-cluster): 0: resample_for_prpd(); 1: resample_for_prpd_envelope() #lhq_20260301

# ~ (tf214_conv) lhq@hongqun-HP-ZBook-Studio-15-6-inch-G8-Mobile-Workstation-PC:~/pdv64/workspace64$ ./gobloblinux64 -v
# ~ Build Version: PD-NTU-Y4 2025-06-04T02:44:29+0000
# ~ (tf214_conv) lhq@hongqun-HP-ZBook-Studio-15-6-inch-G8-Mobile-Workstation-PC:~/pdv64/workspace64$ 

# ~ (tf214_conv) lhq@hongqun-HP-ZBook-Studio-15-6-inch-G8-Mobile-Workstation-PC:~/pdv64/workspace64$ ./pdvdaq -v
	# ~ Version: pdvdaq25014x8c_v4ca_ETH_2026-8-3
	# ~ Version notes Pdvigil DAQ program for:
	# ~ - Hardware model: Ax8c_B260301+D25014v260301
	# ~ - IP core version: v4ca_2026-8-3
	# ~ - SBC model: Raspberry Pi
	# ~ - OS: Brookworm 64-bit
# ~ (tf214_conv) lhq@hongqun-HP-ZBook-Studio-15-6-inch-G8-Mobile-Workstation-PC:~/pdv64/workspace64$ 

# kmeans_n_win_ampl_clustering() is implemented
# prpd_correction() is implemented
# 
# #ai000-#ai015 are used to denote functions in lhq_ai_TF_pkg.py
# #pkg000-#pkg032 are used to denote the functions in pdv_pkg.py

# pdv_pkg import csv_txt_array_write, csv_txt_array_read from lhq_ai_TF_pkg.py


import warnings
import numpy as np

from scipy.signal import welch, get_window
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics import pairwise_distances_argmin_min
from sklearn.decomposition import PCA
from typing import Tuple
import matplotlib.pyplot as plt

from scipy import signal, stats
from sklearn.preprocessing import StandardScaler

import traceback   # at the top of your file, with your other imports
from prpd_correction_pkg import prpd_correction #ai008

import json
from pathlib import Path
import os
import re

import sys

home_user = "home/lhq/pdv64" # This line may meed to change according to OEM

sys.path.append(f'/{home_user}/workspace64')
from pdv_config import resample_level        # This line is only used when 'lhq_ai_TF_pkg.py' runs locally
from pdv_config import no_of_cluster	        #lhq_20260302: 0: resample_for_prpd(); 1: resample_for_prpd_envelope() #lhq_20260301
from pdv_config import calibration_factor    #lhq_20260302: resample_for_prpd_envelope(waveform, prpd, threshold_fraction=0.3) --- threshold_fraction

# class_labels is from TF model training from Ubuntu
class_labels=['Internal', 'Noise', 'Shc']
version = 'v20260109'
# ai_dir = f"/{home_user}/workspace64/pd_prediction_pkg"


from scipy.signal import find_peaks
def _get_envelope_indices(waveform_data):
    """
    TO BE USED FOR "resample_for_prpd_envelope(waveform, prpd, threshold_fraction=0.3)"
    Returns peak_indices and valley_indices using find_peaks on both
    the signal and its negation, with edge points always included so
    the envelope anchors at both ends.
    """
    n = len(waveform_data)
    local_max = np.max(np.abs(waveform_data))
    prominence = local_max * 0.01 if local_max > 0 else 0.0

    raw_peaks, _ = find_peaks(waveform_data, prominence=prominence)
    peak_indices = np.unique(np.concatenate(([0], raw_peaks, [n - 1])))

    raw_valleys, _ = find_peaks(-waveform_data, prominence=prominence)
    valley_indices = np.unique(np.concatenate(([0], raw_valleys, [n - 1])))

    return peak_indices, valley_indices
def _find_initial_major_rise_x(x_indices, y_values, threshold_fraction=0.3):
    """
    Find the x-position (interpolated midpoint) of the FIRST upward step
    in y_values (sampled at x_indices) that exceeds threshold_fraction of
    the total positive range of the polyline.

    Returns the midpoint sample index of that first major rising step,
    or None if no such step is found.
    """
    if len(y_values) < 2:
        return None

    diffs = np.diff(y_values)
    total_rise = np.max(y_values) - np.min(y_values)
    if total_rise <= 0:
        return None

    threshold = threshold_fraction * total_rise

    for i, d in enumerate(diffs):
        if d >= threshold:
            return (x_indices[i] + x_indices[i + 1]) / 2.0

    return None
def _compute_sign(waveform_data, threshold_fraction=0.3):
    """
    Determines the sign for a single waveform's prpd peak value.

    Logic mirrors the circular indicator in the GUI:
      - 'red'   indicator  →  positive sign  (+1)
      - 'green' indicator  →  negative sign  (-1)
      - 'gray'  indicator  →  positive sign  (+1, fallback)

    The indicator colour is determined by comparing the initial major rise
    of the amber polyline (flipped valley envelope) vs the red polyline
    (peak envelope):
      - Amber leads red  →  green indicator  →  negative sign
      - Amber lags red   →  red indicator    →  positive sign
    """
    peak_indices, valley_indices = _get_envelope_indices(waveform_data)

    if len(peak_indices) < 2 or len(valley_indices) < 2:
        return +1  # gray fallback

    # Red polyline: peak envelope
    peak_values = waveform_data[peak_indices]
    mid_red = _find_initial_major_rise_x(peak_indices, peak_values,
                                         threshold_fraction)

    # Amber polyline: vertically flipped valley envelope
    amber_values = -waveform_data[valley_indices]
    mid_amber = _find_initial_major_rise_x(valley_indices, amber_values,
                                           threshold_fraction)

    if mid_red is None or mid_amber is None:
        return +1  # gray fallback

    # Amber leads red  →  green indicator  →  negative sign
    # Amber lags red   →  red indicator    →  positive sign
    return -1 if mid_amber < mid_red else +1
    
def resample_for_prpd_envelope( #ai002
                        waveform, 
                        prpd, 
                        threshold_fraction=0.3):
    try:
        #
        """
        Recomputes prpd[:,0] (peak amplitude with sign) for each waveform.

        Parameters
        ----------
        waveform : np.ndarray, shape (n, 256)
            n waveforms each with 256 samples.
        prpd : np.ndarray, shape (n, 2) or (n, 3)
            prpd[:,0]  peak value   (will be overwritten)
            prpd[:,1]  phase angle  (unchanged)
            prpd[:,2]  optional, ignored and unchanged
        threshold_fraction : float, optional
            Fraction of polyline range used to detect the initial major rise.
            Default is 0.3 (30%). Increase to require a larger rise before
            triggering; decrease to be more sensitive.

        Returns
        -------
        prpd_out : np.ndarray, same shape as prpd
            Copy of prpd with prpd_out[:,0] updated:
              amplitude = max(abs(waveform[i,:]))
              sign      = +1 if red indicator (amber lags red)
                          -1 if green indicator (amber leads red)
        """
        if waveform.shape[0] != prpd.shape[0]:
            raise ValueError(
                f"waveform and prpd must have the same number of rows. "
                f"Got waveform: {waveform.shape[0]}, prpd: {prpd.shape[0]}."
            )

        prpd_out = prpd.copy().astype(float)

        for i in range(waveform.shape[0]):
            w = waveform[i, :]
            amplitude = np.max(np.abs(w))
            sign = _compute_sign(w, threshold_fraction=threshold_fraction)
            prpd_out[i, 0] = sign * amplitude

        return prpd_out
    except Exception as e:
        # Re-raise with a function identifier, keeping the original error
        raise RuntimeError(
            f"[e-> resample_for_prpd_envelope() #ai002]:"
            f"{type(e).__name__}: {e}"
        ) from e  


# 4444444444444444444444444444444444444444444444444444444444444444444444444444444444444444
# lhq_20260812
##import numpy as np
##import matplotlib.pyplot as plt
##from sklearn.metrics import silhouette_score
##from sklearn.cluster import KMeans

def kmeans_n_win_ampl_clustering_ra( #ai006a
    waveform,                       # shape (n, m): n waveforms, m samples each
    prpd,                           # shape (n, 2): [peak_amplitude, phase_angle]
    n_win=100,                      # window size for waveform_win extraction
    n_of_c=0,                       # 0=auto-optimize, 1=single cluster, >=2=fixed
    n_max=6,                        # Maximum clusters when auto-optimizing (n_of_c=0)
    fft_normal=True,                # Normalize FFT features by row max before clustering
    fft_feature_percentage=0.5,     # FFT weight (0~1); CDF weight = 1 - this
    save_cluster=True,              # Save per-cluster prpd.csv / waveform.csv
    save_image=True,                # Save PRPD plots and waveform_win CSV
    output_dir=".",                 # Output directory
    file_base_name="lhqdata"        # Base filename (without suffixes)
):
    try:
        #
        """
        K-means clustering of PD waveforms using combined FFT + CDF amplitude features,
        with rows RE-ARRANGED (grouped) by cluster ID in the returned arrays.

        The feature vector for each waveform is:
            clustering_feature = concat(
                cdf_sample         * (1 - fft_feature_percentage),   # shape (n, n_win/2)
                fft_mag_normalized * fft_feature_percentage           # shape (n, n_win/2)
            )  -> shape (n, n_win)

        Parameters
        ----------
        waveform               : np.ndarray, shape (n, m)
        prpd                   : np.ndarray, shape (n, 2)  [peak_amplitude, phase_angle]
        n_win                  : int    window length for RMS-max extraction and FFT
        n_of_c                 : int    0=auto, 1=single cluster, >=2 fixed
        n_max                  : int    upper bound on k when n_of_c=0
        fft_normal             : bool   normalise FFT magnitude rows by row-max
        fft_feature_percentage : float  weight of FFT block in clustering_feature (0-1)
        save_cluster           : bool   write per-cluster CSV files
        save_image             : bool   write PRPD PNGs and waveform_win CSV
        output_dir             : str    destination folder
        file_base_name         : str    prefix for all output files

        Returns
        -------
        ci               : np.ndarray, shape (n,)
                               cluster label per waveform, IN RE-ARRANGED ORDER,
                               i.e. ci = [0,0,...,0, 1,1,...,1, 2,...] and is
                               row-aligned with waveform_ra / prpd_ra.
        ci_closest       : np.ndarray, shape (actual_n_cluster, 2)
                               col 0 = cluster ID
                               col 1 = row index IN waveform_ra / prpd_ra of the
                                       waveform closest to that cluster's centre
                                       (measured in clustering_feature space).
        actual_n_cluster : int   final number of clusters
        waveform_ra      : np.ndarray, shape (n, m)
                               waveform rows re-arranged so cluster 0 rows come
                               first, then cluster 1, then cluster 2, ...
                               Within each cluster the original relative order
                               is preserved (stable sort).
        prpd_ra          : np.ndarray, shape (n, 2)
                               prpd rows re-arranged with EXACTLY the same row
                               permutation as waveform_ra, so waveform_ra[i, :]
                               and prpd_ra[i, :] always describe the same pulse.
        """

        # =====================================================================
        # Nested helper — save a 2-D numpy array to a tab-delimited CSV file
        # =====================================================================
        def _save_csv(array, path, delimiter='\t'):
            """Save a 2-D numpy array to a tab-delimited CSV file."""
            np.savetxt(path, array, delimiter=delimiter)

        print("=" * 70)
        print("Starting PD Waveform Clustering (FFT + CDF Amplitude Features, RA)")
        print("=" * 70)

        # =========================================================================
        # Validation
        # =========================================================================
        n, m = waveform.shape
        print(f"\n  Input : {n} waveforms x {m} samples")
        print(f"  n_win : {n_win}  |  n_of_c : {n_of_c}  |  n_max : {n_max}")
        print(f"  fft_feature_percentage : {fft_feature_percentage:.2f}  "
              f"(CDF weight : {1 - fft_feature_percentage:.2f})")

        if n_win > m:
            raise ValueError(f"n_win ({n_win}) cannot exceed waveform length ({m})")
        if not (0.0 <= fft_feature_percentage <= 1.0):
            raise ValueError("fft_feature_percentage must be in [0, 1]")

        half = n_win // 2   # shorthand used throughout

        # =========================================================================
        # Step 1 — CDF Amplitude Features
        # =========================================================================
        print("\n[Step 1] CDF Amplitude Feature Extraction...")

        # 1.1  DC removal then absolute value
        dc = np.mean(waveform, axis=1, keepdims=True)
        abs_waveform = np.abs(waveform - dc)                            # (n, m)

        # 1.2  Global max normalisation — divide every row by the single largest
        #      value in the entire abs_waveform array.  Values are still in [0, 1]
        #      but most rows will only reach up to row_max[i]/global_max < 1,
        #      so each waveform's CDF x-axis naturally reflects its relative
        #      amplitude level within the dataset.
        global_max = float(np.max(abs_waveform))
        if global_max == 0:
            global_max = 1.0                                             # avoid /0
        normal_abs_waveform = abs_waveform / global_max                 # (n, m)
        print(f"  \u2713 Global max for normalisation: {global_max:.6g}")

        # 1.3  Inverse-CDF (quantile) sampling at n_win/2 equally-spaced
        #      probability levels on the y-axis.
        #      y_query  : equally-spaced probabilities in [0, 1]  (fixed grid)
        #      cdf_sample[i, j] : the amplitude at which waveform i reaches
        #                         cumulative probability y_query[j]
        #      i.e. the j-th quantile of the amplitude distribution of row i.
        #      Because global normalisation is used, these quantile amplitudes are
        #      directly comparable across rows and capture relative signal strength.
        y_query    = np.linspace(0.0, 1.0, half)                       # (half,)
        cdf_sample = np.zeros((n, half))                                # (n, half)

        for i in range(n):
            sorted_row = np.sort(normal_abs_waveform[i, :])             # ascending amplitudes
            y_ecdf     = np.arange(1, m + 1) / m                       # corresponding probabilities
            # Swap x/y vs. forward CDF: interpolate amplitude as a function of probability
            cdf_sample[i, :] = np.interp(y_query, y_ecdf, sorted_row)

        print(f"  \u2713 Inverse-CDF (quantile) features extracted: shape {cdf_sample.shape}")

        # =========================================================================
        # Step 2 — Extract Max-RMS Window
        # =========================================================================
        print("\n[Step 2] Extracting Max-RMS Windows...")

        # DC-removed waveform for window extraction
        waveform_dc = waveform - dc                                     # (n, m)
        waveform_win = np.zeros((n, n_win))
        step = 4

        for i in range(n):
            max_rms = -np.inf
            best_start = 0
            # Bug-fixed range: range(0, m - n_win + 1, step)
            for start in range(0, m - n_win + 1, step):
                window = waveform_dc[i, start:start + n_win]
                rms = np.sqrt(np.mean(window ** 2))
                if rms > max_rms:
                    max_rms = rms
                    best_start = start
            waveform_win[i, :] = waveform_dc[i, best_start:best_start + n_win]
            if (i + 1) % 100 == 0:
                print(f"    Processed {i + 1}/{n} waveforms...")

        print(f"  \u2713 waveform_win extracted: shape {waveform_win.shape}")

        # =========================================================================
        # Step 3 — FFT Features
        # =========================================================================
        print("\n[Step 3] FFT Feature Extraction...")

        # 3.1  Row-wise FFT
        fft_result = np.fft.fft(waveform_win, axis=1)                  # (n, n_win)

        # 3.2  Positive-frequency magnitude (indices 1 ... half, DC excluded)
        fft_mag = np.abs(fft_result[:, 1:half + 1])                    # (n, half)

        # 3.3  Row-max normalisation
        if fft_normal:
            row_fft_max = np.max(fft_mag, axis=1, keepdims=True)
            row_fft_max = np.where(row_fft_max == 0, 1.0, row_fft_max)
            fft_mag = fft_mag / row_fft_max
            print(f"  \u2713 FFT features normalised (row max): shape {fft_mag.shape}")
        else:
            print(f"  \u2717 FFT normalisation disabled: shape {fft_mag.shape}")

        # =========================================================================
        # Step 4 — Weighted Concatenation
        # =========================================================================
        print("\n[Step 4] Building Weighted Clustering Feature Vector...")

        fft_weight = fft_feature_percentage
        cdf_weight = 1.0 - fft_feature_percentage

        clustering_feature = np.concatenate(
            [cdf_sample * cdf_weight,
             fft_mag    * fft_weight],
            axis=1
        )                                                               # (n, n_win)

        print(f"  \u2713 clustering_feature shape: {clustering_feature.shape}")
        print(f"    CDF block  weight : {cdf_weight:.2f}  ->  cols   0 ... {half - 1}")
        print(f"    FFT block  weight : {fft_weight:.2f}  ->  cols {half} ... {n_win - 1}")

        # =========================================================================
        # Step 5 — K-means Clustering
        # =========================================================================
        print("\n[Step 5] K-means Clustering...")

        if n_of_c == 1:
            # Single cluster — no KMeans needed
            actual_n_cluster = 1
            ci = np.zeros(n, dtype=int)
            kmeans = None
            print("  \u2713 Single-cluster mode (all waveforms -> cluster 0)")

        else:
            if n_of_c == 0:
                # Auto-optimise using silhouette score
                print(f"  Auto-optimising k = 2 ... {n_max}...")
                best_k, best_score = 2, -1.0
                for k in range(2, n_max + 1):
                    km_tmp = KMeans(n_clusters=k, init='k-means++',
                                    n_init=10, random_state=42)
                    labels_tmp = km_tmp.fit_predict(clustering_feature)
                    score = silhouette_score(clustering_feature, labels_tmp)
                    print(f"    k={k}: silhouette = {score:.4f}")
                    if score > best_score:
                        best_score = score
                        best_k = k
                actual_n_cluster = best_k
                print(f"  \u2713 Optimal k = {actual_n_cluster}  (score = {best_score:.4f})")

            else:
                # Fixed number of clusters
                actual_n_cluster = n_of_c
                print(f"  Fixed k = {actual_n_cluster}")

            kmeans = KMeans(n_clusters=actual_n_cluster, init='k-means++',
                            n_init=10, random_state=42)
            ci = kmeans.fit_predict(clustering_feature)
            print("  \u2713 Clustering complete")

        # Cluster distribution summary
        print("\n  Cluster distribution:")
        for k in range(actual_n_cluster):
            cnt = int(np.sum(ci == k))
            print(f"    Cluster {k}: {cnt} waveforms ({100 * cnt / n:.1f} %)")

        # 5.2  Find closest waveform to each cluster centre
        #      (index refers to the ORIGINAL waveform order at this point;
        #       it will be remapped to the re-arranged order in Step 6)
        print("\n  Finding representative waveforms (closest to centre)...")
        ci_closest = np.zeros((actual_n_cluster, 2), dtype=int)

        for k in range(actual_n_cluster):
            if actual_n_cluster == 1:
                center = np.mean(clustering_feature, axis=0)
                dists  = np.linalg.norm(clustering_feature - center, axis=1)
                best   = int(np.argmin(dists))
            else:
                center  = kmeans.cluster_centers_[k]
                members = np.where(ci == k)[0]
                dists   = np.linalg.norm(
                              clustering_feature[members] - center, axis=1)
                best    = int(members[np.argmin(dists)])

            ci_closest[k, 0] = k
            ci_closest[k, 1] = best
            print(f"    Cluster {k}: representative waveform index (original order) = {best}")

        # =========================================================================
        # Step 6 — Re-arrange Rows by Cluster ID
        # =========================================================================
        # Group all rows so that cluster 0 rows come first, then cluster 1,
        # then cluster 2, and so on.  A STABLE sort is used, so within each
        # cluster the original relative row order is preserved.
        #
        # waveform, prpd and waveform_win are all re-ordered with the SAME
        # permutation (sort_idx), so waveform_ra[i, :], prpd_ra[i, :] and
        # waveform_win_ra[i, :] always describe the same pulse -> row aligned.
        # =========================================================================
        print("\n[Step 6] Re-arranging rows by cluster ID...")

        sort_idx = np.argsort(ci, kind='stable')            # (n,) permutation: new row i comes from old row sort_idx[i]

        waveform_ra     = waveform[sort_idx, :]             # (n, m)  grouped by cluster
        prpd_ra         = prpd[sort_idx, :]                 # (n, 2)  grouped by cluster, row-aligned with waveform_ra
        waveform_win_ra = waveform_win[sort_idx, :]         # (n, n_win) same permutation (used for CSV save)
        ci              = ci[sort_idx]                      # now sorted: [0,0,...,0, 1,1,...,1, ...]

        # Remap ci_closest[:, 1] from ORIGINAL row index -> NEW row index in
        # the re-arranged arrays.  new_pos[old_index] = new_index.
        new_pos = np.empty(n, dtype=int)
        new_pos[sort_idx] = np.arange(n)
        ci_closest[:, 1] = new_pos[ci_closest[:, 1]]

        print(f"  \u2713 Rows re-arranged: cluster blocks are now contiguous")
        for k in range(actual_n_cluster):
            rows = np.where(ci == k)[0]
            print(f"    Cluster {k}: rows {rows[0]} ... {rows[-1]}  "
                  f"| representative row (re-arranged) = {int(ci_closest[k, 1])}")

        if save_image:
            _save_csv(waveform_win_ra,
                      f"{output_dir}/{file_base_name}_waveform_win.csv")
            print(f"  \u2713 waveform_win (re-arranged order) saved to CSV")

        # =========================================================================
        # Step 7 — Save Cluster Data (from re-arranged arrays)
        # =========================================================================
        if save_cluster:
            print("\n[Step 7] Saving cluster CSV files...")
            for k in range(actual_n_cluster):
                mask = (ci == k)      # contiguous block in the re-arranged arrays
                _save_csv(waveform_ra[mask, :],
                          f"{output_dir}/{file_base_name}_c{k}_waveform.csv")
                _save_csv(prpd_ra[mask, :],
                          f"{output_dir}/{file_base_name}_c{k}_prpd.csv")
                print(f"  \u2713 Cluster {k}: {int(np.sum(mask))} waveforms saved")

        # =========================================================================
        # Step 8 — Visualisation (from re-arranged arrays)
        # =========================================================================
        if save_image:
            print("\n[Step 8] Creating PRPD visualisations...")

            ymax = np.max(np.abs(prpd_ra[:, 0]))
            ymin = -ymax
            x_lim = [0, 360]
            y_lim = [ymin, ymax]
            colors = plt.cm.tab10(np.linspace(0, 1, 10))

            # Overall PRPD (all clusters, colour-coded)
            plt.figure(figsize=(10, 6), dpi=150)
            sc = plt.scatter(prpd_ra[:, 1], prpd_ra[:, 0], c=ci, cmap='tab10',
                             s=20, alpha=0.6, edgecolors='k', linewidth=0.3)
            cbar = plt.colorbar(sc, label='Cluster ID')
            if actual_n_cluster <= 10:
                cbar.set_ticks(range(actual_n_cluster))
            plt.xlim(x_lim);  plt.ylim(y_lim)
            plt.xlabel('Phase Angle (degrees)', fontsize=12)
            plt.ylabel('Peak Amplitude',        fontsize=12)
            plt.title('Clustered PRPD Pattern (All Clusters)',
                      fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3);  plt.tight_layout()
            plt.savefig(f'{output_dir}/{file_base_name}_overall_prpd.png',
                        dpi=150, bbox_inches='tight')
            plt.close()
            print("  \u2713 Overall PRPD plot saved")

            # Per-cluster PRPD plots
            for k in range(actual_n_cluster):
                mask = (ci == k)
                plt.figure(figsize=(10, 6), dpi=150)
                plt.scatter(prpd_ra[mask, 1], prpd_ra[mask, 0],
                            color=colors[k % 10], s=30, alpha=0.6,
                            edgecolors='k', linewidth=0.3)
                plt.xlim(x_lim);  plt.ylim(y_lim)
                plt.xlabel('Phase Angle (degrees)', fontsize=12)
                plt.ylabel('Peak Amplitude',        fontsize=12)
                plt.title(f'PRPD Pattern — Cluster {k}',
                          fontsize=14, fontweight='bold')
                plt.grid(True, alpha=0.3);  plt.tight_layout()
                plt.savefig(
                    f'{output_dir}/{file_base_name}_c{k}_prpd_cluster.png',
                    dpi=150, bbox_inches='tight')
                plt.close()

            print(f"  \u2713 {actual_n_cluster} individual cluster PRPD plots saved")

            # -----------------------------------------------------------------
            # CDF plots — representative waveform of each cluster
            # -----------------------------------------------------------------
            # The plots display the traditional forward CDF:
            #   x-axis = normalised amplitude (global_max scale), range [0, <=1]
            #   y-axis = cumulative probability,                  range [0,  1]
            # This is the CDF curve from which the inverse-CDF features in
            # Step 1 were derived, so the visual is fully consistent with the
            # clustering features.
            #
            # NOTE: ci_closest[k, 1] now indexes into the RE-ARRANGED arrays,
            #       so waveform_ra is used here.
            def _cdf_of_waveform(wav):
                """Return (sorted_w, y_ecdf) — the raw empirical CDF points.

                By returning the actual sorted amplitude values as x, each curve
                ends at its own row_peak / global_max rather than at 1.0.
                This means waveforms with lower peaks will have shorter x-ranges,
                correctly reflecting their amplitude relative to the dataset maximum.
                """
                dc_i     = np.mean(wav)
                abs_w    = np.abs(wav - dc_i)
                norm_w   = abs_w / global_max          # global normalise -> values in [0, row_peak/global_max]
                sorted_w = np.sort(norm_w)             # x: amplitude values in ascending order
                y_ecdf   = np.arange(1, len(sorted_w) + 1) / len(sorted_w)  # y: cumulative probability
                return sorted_w, y_ecdf

            # --- 1. Overlay: all cluster representatives on one figure ----------
            print("\n  Plotting CDF overlay (all cluster representatives)...")
            plt.figure(figsize=(10, 6), dpi=150)
            for k in range(actual_n_cluster):
                rep_idx = int(ci_closest[k, 1])        # row index in waveform_ra
                xq, cdf_vals = _cdf_of_waveform(waveform_ra[rep_idx, :])
                plt.plot(xq, cdf_vals,
                         color=colors[k % 10],
                         linewidth=2,
                         label=f"Cluster {k}  (ra row #{rep_idx})")

            plt.xlabel('Normalised Amplitude (abs, DC-removed, max-scaled)',
                       fontsize=12)
            plt.ylabel('Cumulative Probability', fontsize=12)
            plt.title('CDF of Cluster Representative Waveforms (Overlay)',
                      fontsize=14, fontweight='bold')
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f'{output_dir}/{file_base_name}_cdf_overlay.png',
                        dpi=150, bbox_inches='tight')
            plt.close()
            print("  \u2713 CDF overlay plot saved")

            # --- 2. Individual CDF plot per cluster ------------------------------
            print("  Plotting individual CDF per cluster...")
            for k in range(actual_n_cluster):
                rep_idx = int(ci_closest[k, 1])        # row index in waveform_ra
                xq, cdf_vals = _cdf_of_waveform(waveform_ra[rep_idx, :])

                plt.figure(figsize=(8, 5), dpi=150)
                plt.plot(xq, cdf_vals,
                         color=colors[k % 10],
                         linewidth=2)
                plt.xlabel('Normalised Amplitude (abs, DC-removed, max-scaled)',
                           fontsize=12)
                plt.ylabel('Cumulative Probability', fontsize=12)
                plt.title(
                    f'CDF — Cluster {k}  (representative ra row #{rep_idx})',
                    fontsize=14, fontweight='bold')
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(
                    f'{output_dir}/{file_base_name}_c{k}_cdf.png',
                    dpi=150, bbox_inches='tight')
                plt.close()

            print(f"  \u2713 {actual_n_cluster} individual CDF plots saved")

        print("\n" + "=" * 70)
        print("Clustering Complete!")
        print("=" * 70)

        return (
                    ci, 
                    ci_closest, 
                    actual_n_cluster,
                    waveform_ra,
                    prpd_ra
               )
	
    except Exception as e:
        # Re-raise with a function identifier, keeping the original error
        raise RuntimeError(
            f"[e-> kmeans_n_win_ampl_clustering_ra() #ai007]:"
            f"{type(e).__name__}: {e}"
        ) from e

# 4444444444444444444444444444444444444444444444444444444444444444444444444444444444444444

         
# ~ # 3333333333333333333333333333333333333333333333333333333333333333333333333333333333333333
# ~ # lhq_20260421
# ~ ##import numpy as np
# ~ ##import matplotlib.pyplot as plt
# ~ ##from sklearn.metrics import silhouette_score
# ~ ##from sklearn.cluster import KMeans

# ~ def kmeans_n_win_ampl_clustering( #ai006
    # ~ waveform,                       # shape (n, m): n waveforms, m samples each
    # ~ prpd,                           # shape (n, 2): [peak_amplitude, phase_angle]
    # ~ n_win=100,                      # window size for waveform_win extraction
    # ~ n_of_c=0,                       # 0=auto-optimize, 1=single cluster, ≥2=fixed
    # ~ n_max=6,                        # Maximum clusters when auto-optimizing (n_of_c=0)
    # ~ fft_normal=True,                # Normalize FFT features by row max before clustering
    # ~ fft_feature_percentage=0.5,     # FFT weight (0~1); CDF weight = 1 - this
    # ~ save_cluster=True,              # Save per-cluster prpd.csv / waveform.csv
    # ~ save_image=True,                # Save PRPD plots and waveform_win CSV
    # ~ output_dir=".",                 # Output directory
    # ~ file_base_name="lhqdata"        # Base filename (without suffixes)
# ~ ):
    # ~ try:
        # ~ #
        # ~ """
        # ~ K-means clustering of PD waveforms using combined FFT + CDF amplitude features.

        # ~ The feature vector for each waveform is:
            # ~ clustering_feature = concat(
                # ~ cdf_sample         * (1 - fft_feature_percentage),   # shape (n, n_win/2)
                # ~ fft_mag_normalized * fft_feature_percentage           # shape (n, n_win/2)
            # ~ )  -> shape (n, n_win)

        # ~ Parameters
        # ~ ----------
        # ~ waveform               : np.ndarray, shape (n, m)
        # ~ prpd                   : np.ndarray, shape (n, 2)  [peak_amplitude, phase_angle]
        # ~ n_win                  : int    window length for RMS-max extraction and FFT
        # ~ n_of_c                 : int    0=auto, 1=single cluster, >=2 fixed
        # ~ n_max                  : int    upper bound on k when n_of_c=0
        # ~ fft_normal             : bool   normalise FFT magnitude rows by row-max
        # ~ fft_feature_percentage : float  weight of FFT block in clustering_feature (0–1)
        # ~ save_cluster           : bool   write per-cluster CSV files
        # ~ save_image             : bool   write PRPD PNGs and waveform_win CSV
        # ~ output_dir             : str    destination folder
        # ~ file_base_name         : str    prefix for all output files

        # ~ Returns
        # ~ -------
        # ~ ci               : np.ndarray, shape (n,)            cluster label per waveform
        # ~ ci_closest       : np.ndarray, shape (actual_n_cluster, 2)
                               # ~ col 0 = cluster ID, col 1 = waveform index nearest center
        # ~ actual_n_cluster : int                               final number of clusters
        # ~ """

        # ~ print("=" * 70)
        # ~ print("Starting PD Waveform Clustering (FFT + CDF Amplitude Features)")
        # ~ print("=" * 70)

        # ~ # =========================================================================
        # ~ # Validation
        # ~ # =========================================================================
        # ~ n, m = waveform.shape
        # ~ print(f"\n  Input : {n} waveforms × {m} samples")
        # ~ print(f"  n_win : {n_win}  |  n_of_c : {n_of_c}  |  n_max : {n_max}")
        # ~ print(f"  fft_feature_percentage : {fft_feature_percentage:.2f}  "
              # ~ f"(CDF weight : {1 - fft_feature_percentage:.2f})")

        # ~ if n_win > m:
            # ~ raise ValueError(f"n_win ({n_win}) cannot exceed waveform length ({m})")
        # ~ if not (0.0 <= fft_feature_percentage <= 1.0):
            # ~ raise ValueError("fft_feature_percentage must be in [0, 1]")

        # ~ half = n_win // 2   # shorthand used throughout

        # ~ # =========================================================================
        # ~ # Step 1 — CDF Amplitude Features
        # ~ # =========================================================================
        # ~ print("\n[Step 1] CDF Amplitude Feature Extraction...")

        # ~ # 1.1  DC removal then absolute value
        # ~ dc = np.mean(waveform, axis=1, keepdims=True)
        # ~ abs_waveform = np.abs(waveform - dc)                            # (n, m)

        # ~ # 1.2  Global max normalisation — divide every row by the single largest
        # ~ #      value in the entire abs_waveform array.  Values are still ∈ [0, 1]
        # ~ #      but most rows will only reach up to row_max[i]/global_max < 1,
        # ~ #      so each waveform's CDF x-axis naturally reflects its relative
        # ~ #      amplitude level within the dataset.
        # ~ global_max = float(np.max(abs_waveform))
        # ~ if global_max == 0:
            # ~ global_max = 1.0                                             # avoid /0
        # ~ normal_abs_waveform = abs_waveform / global_max                 # (n, m)
        # ~ print(f"  ✓ Global max for normalisation: {global_max:.6g}")

        # ~ # 1.3  Inverse-CDF (quantile) sampling at n_win/2 equally-spaced
        # ~ #      probability levels on the y-axis.
        # ~ #      y_query  : 50 equally-spaced probabilities in [0, 1]  (fixed grid)
        # ~ #      cdf_sample[i, j] : the amplitude at which waveform i reaches
        # ~ #                         cumulative probability y_query[j]
        # ~ #      i.e. the j-th quantile of the amplitude distribution of row i.
        # ~ #      Because global normalisation is used, these quantile amplitudes are
        # ~ #      directly comparable across rows and capture relative signal strength.
        # ~ y_query    = np.linspace(0.0, 1.0, half)                       # (half,)
        # ~ cdf_sample = np.zeros((n, half))                                # (n, half)

        # ~ for i in range(n):
            # ~ sorted_row = np.sort(normal_abs_waveform[i, :])             # ascending amplitudes
            # ~ y_ecdf     = np.arange(1, m + 1) / m                       # corresponding probabilities
            # ~ # Swap x/y vs. forward CDF: interpolate amplitude as a function of probability
            # ~ cdf_sample[i, :] = np.interp(y_query, y_ecdf, sorted_row)

        # ~ print(f"  ✓ Inverse-CDF (quantile) features extracted: shape {cdf_sample.shape}")

        # ~ # =========================================================================
        # ~ # Step 2 — Extract Max-RMS Window
        # ~ # =========================================================================
        # ~ print("\n[Step 2] Extracting Max-RMS Windows...")

        # ~ # DC-removed waveform for window extraction
        # ~ waveform_dc = waveform - dc                                     # (n, m)
        # ~ waveform_win = np.zeros((n, n_win))
        # ~ step = 4

        # ~ for i in range(n):
            # ~ max_rms = -np.inf
            # ~ best_start = 0
            # ~ # Bug-fixed range: range(0, m - n_win + 1, step)
            # ~ for start in range(0, m - n_win + 1, step):
                # ~ window = waveform_dc[i, start:start + n_win]
                # ~ rms = np.sqrt(np.mean(window ** 2))
                # ~ if rms > max_rms:
                    # ~ max_rms = rms
                    # ~ best_start = start
            # ~ waveform_win[i, :] = waveform_dc[i, best_start:best_start + n_win]
            # ~ if (i + 1) % 100 == 0:
                # ~ print(f"    Processed {i + 1}/{n} waveforms...")

        # ~ print(f"  ✓ waveform_win extracted: shape {waveform_win.shape}")

        # ~ if save_image:
            # ~ _save_csv(waveform_win,
                      # ~ f"{output_dir}/{file_base_name}_waveform_win.csv")
            # ~ print(f"  ✓ waveform_win saved to CSV")

        # ~ # =========================================================================
        # ~ # Step 3 — FFT Features
        # ~ # =========================================================================
        # ~ print("\n[Step 3] FFT Feature Extraction...")

        # ~ # 3.1  Row-wise FFT
        # ~ fft_result = np.fft.fft(waveform_win, axis=1)                  # (n, n_win)

        # ~ # 3.2  Positive-frequency magnitude (indices 1 … half, DC excluded)
        # ~ fft_mag = np.abs(fft_result[:, 1:half + 1])                    # (n, half)

        # ~ # 3.3  Row-max normalisation (per spec; existing code used L2 — fixed here)
        # ~ if fft_normal:
            # ~ row_fft_max = np.max(fft_mag, axis=1, keepdims=True)
            # ~ row_fft_max = np.where(row_fft_max == 0, 1.0, row_fft_max)
            # ~ fft_mag = fft_mag / row_fft_max
            # ~ print(f"  ✓ FFT features normalised (row max): shape {fft_mag.shape}")
        # ~ else:
            # ~ print(f"  ✗ FFT normalisation disabled: shape {fft_mag.shape}")

        # ~ # =========================================================================
        # ~ # Step 4 — Weighted Concatenation
        # ~ # =========================================================================
        # ~ print("\n[Step 4] Building Weighted Clustering Feature Vector...")

        # ~ fft_weight = fft_feature_percentage
        # ~ cdf_weight = 1.0 - fft_feature_percentage

        # ~ clustering_feature = np.concatenate(
            # ~ [cdf_sample * cdf_weight,
             # ~ fft_mag    * fft_weight],
            # ~ axis=1
        # ~ )                                                               # (n, n_win)

        # ~ print(f"  ✓ clustering_feature shape: {clustering_feature.shape}")
        # ~ print(f"    CDF block  weight : {cdf_weight:.2f}  →  cols   0 … {half - 1}")
        # ~ print(f"    FFT block  weight : {fft_weight:.2f}  →  cols {half} … {n_win - 1}")

        # ~ # =========================================================================
        # ~ # Step 5 — K-means Clustering
        # ~ # =========================================================================
        # ~ print("\n[Step 5] K-means Clustering...")

        # ~ if n_of_c == 1:
            # ~ # Single cluster — no KMeans needed
            # ~ actual_n_cluster = 1
            # ~ ci = np.zeros(n, dtype=int)
            # ~ print("  ✓ Single-cluster mode (all waveforms → cluster 0)")

        # ~ else:
            # ~ if n_of_c == 0:
                # ~ # Auto-optimise using silhouette score
                # ~ print(f"  Auto-optimising k = 2 … {n_max}...")
                # ~ best_k, best_score = 2, -1.0
                # ~ for k in range(2, n_max + 1):
                    # ~ km_tmp = KMeans(n_clusters=k, init='k-means++',
                                    # ~ n_init=10, random_state=42)
                    # ~ labels_tmp = km_tmp.fit_predict(clustering_feature)
                    # ~ score = silhouette_score(clustering_feature, labels_tmp)
                    # ~ print(f"    k={k}: silhouette = {score:.4f}")
                    # ~ if score > best_score:
                        # ~ best_score = score
                        # ~ best_k = k
                # ~ actual_n_cluster = best_k
                # ~ print(f"  ✓ Optimal k = {actual_n_cluster}  (score = {best_score:.4f})")

            # ~ else:
                # ~ # Fixed number of clusters
                # ~ actual_n_cluster = n_of_c
                # ~ print(f"  Fixed k = {actual_n_cluster}")

            # ~ kmeans = KMeans(n_clusters=actual_n_cluster, init='k-means++',
                            # ~ n_init=10, random_state=42)
            # ~ ci = kmeans.fit_predict(clustering_feature)
            # ~ print("  ✓ Clustering complete")

        # ~ # Cluster distribution summary
        # ~ print("\n  Cluster distribution:")
        # ~ for k in range(actual_n_cluster):
            # ~ cnt = int(np.sum(ci == k))
            # ~ print(f"    Cluster {k}: {cnt} waveforms ({100 * cnt / n:.1f} %)")

        # ~ # 5.2  Find closest waveform to each cluster centre
        # ~ print("\n  Finding representative waveforms (closest to centre)...")
        # ~ ci_closest = np.zeros((actual_n_cluster, 2), dtype=int)

        # ~ for k in range(actual_n_cluster):
            # ~ if actual_n_cluster == 1:
                # ~ center = np.mean(clustering_feature, axis=0)
                # ~ dists  = np.linalg.norm(clustering_feature - center, axis=1)
                # ~ best   = int(np.argmin(dists))
            # ~ else:
                # ~ center  = kmeans.cluster_centers_[k]
                # ~ members = np.where(ci == k)[0]
                # ~ dists   = np.linalg.norm(
                              # ~ clustering_feature[members] - center, axis=1)
                # ~ best    = int(members[np.argmin(dists)])

            # ~ ci_closest[k, 0] = k
            # ~ ci_closest[k, 1] = best
            # ~ print(f"    Cluster {k}: representative waveform index = {best}")

        # ~ # =========================================================================
        # ~ # Step 6 — Save Cluster Data
        # ~ # =========================================================================
        # ~ if save_cluster:
            # ~ print("\n[Step 6] Saving cluster CSV files...")
            # ~ for k in range(actual_n_cluster):
                # ~ mask = (ci == k)
                # ~ _save_csv(waveform[mask, :],
                          # ~ f"{output_dir}/{file_base_name}_c{k}_waveform.csv")
                # ~ _save_csv(prpd[mask, :],
                          # ~ f"{output_dir}/{file_base_name}_c{k}_prpd.csv")
                # ~ print(f"  ✓ Cluster {k}: {int(np.sum(mask))} waveforms saved")

        # ~ # =========================================================================
        # ~ # Step 7 — Visualisation
        # ~ # =========================================================================
        # ~ if save_image:
            # ~ print("\n[Step 7] Creating PRPD visualisations...")

            # ~ ymax = np.max(np.abs(prpd[:, 0]))
            # ~ ymin = -ymax
            # ~ x_lim = [0, 360]
            # ~ y_lim = [ymin, ymax]
            # ~ colors = plt.cm.tab10(np.linspace(0, 1, 10))

            # ~ # Overall PRPD (all clusters, colour-coded)
            # ~ plt.figure(figsize=(10, 6), dpi=150)
            # ~ sc = plt.scatter(prpd[:, 1], prpd[:, 0], c=ci, cmap='tab10',
                             # ~ s=20, alpha=0.6, edgecolors='k', linewidth=0.3)
            # ~ cbar = plt.colorbar(sc, label='Cluster ID')
            # ~ if actual_n_cluster <= 10:
                # ~ cbar.set_ticks(range(actual_n_cluster))
            # ~ plt.xlim(x_lim);  plt.ylim(y_lim)
            # ~ plt.xlabel('Phase Angle (degrees)', fontsize=12)
            # ~ plt.ylabel('Peak Amplitude',        fontsize=12)
            # ~ plt.title('Clustered PRPD Pattern (All Clusters)',
                      # ~ fontsize=14, fontweight='bold')
            # ~ plt.grid(True, alpha=0.3);  plt.tight_layout()
            # ~ plt.savefig(f'{output_dir}/{file_base_name}_overall_prpd.png',
                        # ~ dpi=150, bbox_inches='tight')
            # ~ plt.close()
            # ~ print("  ✓ Overall PRPD plot saved")

            # ~ # Per-cluster PRPD plots
            # ~ for k in range(actual_n_cluster):
                # ~ mask = (ci == k)
                # ~ plt.figure(figsize=(10, 6), dpi=150)
                # ~ plt.scatter(prpd[mask, 1], prpd[mask, 0],
                            # ~ color=colors[k % 10], s=30, alpha=0.6,
                            # ~ edgecolors='k', linewidth=0.3)
                # ~ plt.xlim(x_lim);  plt.ylim(y_lim)
                # ~ plt.xlabel('Phase Angle (degrees)', fontsize=12)
                # ~ plt.ylabel('Peak Amplitude',        fontsize=12)
                # ~ plt.title(f'PRPD Pattern — Cluster {k}',
                          # ~ fontsize=14, fontweight='bold')
                # ~ plt.grid(True, alpha=0.3);  plt.tight_layout()
                # ~ plt.savefig(
                    # ~ f'{output_dir}/{file_base_name}_c{k}_prpd_cluster.png',
                    # ~ dpi=150, bbox_inches='tight')
                # ~ plt.close()

            # ~ print(f"  ✓ {actual_n_cluster} individual cluster PRPD plots saved")

            # ~ # -----------------------------------------------------------------
            # ~ # CDF plots — representative waveform of each cluster
            # ~ # -----------------------------------------------------------------
            # ~ # The plots display the traditional forward CDF:
            # ~ #   x-axis = normalised amplitude (global_max scale), range [0, <=1]
            # ~ #   y-axis = cumulative probability,                  range [0,  1]
            # ~ # This is the CDF curve from which the inverse-CDF features in
            # ~ # Step 1 were derived, so the visual is fully consistent with the
            # ~ # clustering features.
            # ~ def _cdf_of_waveform(wav):
                # ~ """Return (sorted_w, y_ecdf) — the raw empirical CDF points.

                # ~ By returning the actual sorted amplitude values as x, each curve
                # ~ ends at its own row_peak / global_max rather than at 1.0.
                # ~ This means waveforms with lower peaks will have shorter x-ranges,
                # ~ correctly reflecting their amplitude relative to the dataset maximum.
                # ~ """
                # ~ dc_i     = np.mean(wav)
                # ~ abs_w    = np.abs(wav - dc_i)
                # ~ norm_w   = abs_w / global_max          # global normalise → values ∈ [0, row_peak/global_max]
                # ~ sorted_w = np.sort(norm_w)             # x: amplitude values in ascending order
                # ~ y_ecdf   = np.arange(1, len(sorted_w) + 1) / len(sorted_w)  # y: cumulative probability
                # ~ return sorted_w, y_ecdf

            # ~ # --- 1. Overlay: all cluster representatives on one figure ----------
            # ~ print("\n  Plotting CDF overlay (all cluster representatives)...")
            # ~ plt.figure(figsize=(10, 6), dpi=150)
            # ~ for k in range(actual_n_cluster):
                # ~ rep_idx = int(ci_closest[k, 1])
                # ~ xq, cdf_vals = _cdf_of_waveform(waveform[rep_idx, :])
                # ~ plt.plot(xq, cdf_vals,
                         # ~ color=colors[k % 10],
                         # ~ linewidth=2,
                         # ~ label=f"Cluster {k}  (waveform #{rep_idx})")

            # ~ plt.xlabel('Normalised Amplitude (abs, DC-removed, max-scaled)',
                       # ~ fontsize=12)
            # ~ plt.ylabel('Cumulative Probability', fontsize=12)
            # ~ plt.title('CDF of Cluster Representative Waveforms (Overlay)',
                      # ~ fontsize=14, fontweight='bold')
            # ~ plt.legend(fontsize=10)
            # ~ plt.grid(True, alpha=0.3)
            # ~ plt.tight_layout()
            # ~ plt.savefig(f'{output_dir}/{file_base_name}_cdf_overlay.png',
                        # ~ dpi=150, bbox_inches='tight')
            # ~ plt.close()
            # ~ print("  ✓ CDF overlay plot saved")

            # ~ # --- 2. Individual CDF plot per cluster ------------------------------
            # ~ print("  Plotting individual CDF per cluster...")
            # ~ for k in range(actual_n_cluster):
                # ~ rep_idx = int(ci_closest[k, 1])
                # ~ xq, cdf_vals = _cdf_of_waveform(waveform[rep_idx, :])

                # ~ plt.figure(figsize=(8, 5), dpi=150)
                # ~ plt.plot(xq, cdf_vals,
                         # ~ color=colors[k % 10],
                         # ~ linewidth=2)
                # ~ plt.xlabel('Normalised Amplitude (abs, DC-removed, max-scaled)',
                           # ~ fontsize=12)
                # ~ plt.ylabel('Cumulative Probability', fontsize=12)
                # ~ plt.title(
                    # ~ f'CDF — Cluster {k}  (representative waveform #{rep_idx})',
                    # ~ fontsize=14, fontweight='bold')
                # ~ plt.grid(True, alpha=0.3)
                # ~ plt.tight_layout()
                # ~ plt.savefig(
                    # ~ f'{output_dir}/{file_base_name}_c{k}_cdf.png',
                    # ~ dpi=150, bbox_inches='tight')
                # ~ plt.close()

            # ~ print(f"  ✓ {actual_n_cluster} individual CDF plots saved")

        # ~ print("\n" + "=" * 70)
        # ~ print("Clustering Complete!")
        # ~ print("=" * 70)

        # ~ return (
					# ~ ci, 
					# ~ ci_closest, 
					# ~ actual_n_cluster
				# ~ )
	
    # ~ except Exception as e:
        # ~ # Re-raise with a function identifier, keeping the original error
        # ~ raise RuntimeError(
            # ~ f"[e-> kmeans_n_win_ampl_clustering() #ai006]:"
            # ~ f"{type(e).__name__}: {e}"
        # ~ ) from e

# ~ # =============================================================================
# ~ # Helper
# ~ # =============================================================================
# ~ def _save_csv(array, path, delimiter='\t'):
    # ~ """Save a 2-D numpy array to a tab-delimited CSV file."""
    # ~ np.savetxt(path, array, delimiter=delimiter)

# ~ # 3333333333333333333333333333333333333333333333333333333333333333333333333333333333333333

def kmeans_n_win_clustering( #ai005
        waveform,           # shape (n, m): n waveforms, m samples each
        prpd,               # shape (n, 2): [peak_amplitude, phase_angle]
        n_win=100,          # window size for waveform_win extraction
        n_of_c=0,           # Target clusters: 0=auto-optimize, 1=single cluster, n≥2=fixed
        n_max=6,            # Maximum clusters when auto-optimizing (n_of_c=0)
        fft_normal=True,    # Normalize FFT features before clustering
        save_cluster=True,  # Ture: Save cluster prpd.csv/waveform.csv
        save_image=True,    # Ture: Save image and waveform_win[] of shape (n, 100)
        output_dir = ".",   # output directory
        file_base_name="lhqdata" # filename without prpd.csv/waveform.csv
    ):
    try:
        #
        """
        Returns:
            ci: Cluster indices, shape (n,) - cluster label for each waveform
            ci_closest: shape (actual_n_cluster, 2) where:
                ci_closest[:, 0] = cluster ID
                ci_closest[:, 1] = waveform index closest to cluster center
            actual_n_cluster: Final number of clusters
        """
        
        print("=" * 70)
        print("Starting PD Waveform Clustering")
        print("=" * 70)
        
        # ========================================================================
        # Step 1: Preprocessing
        # ========================================================================
        print("\n[Step 2] Preprocessing...")
        
        # 1.1 Input Validation
        n, m = waveform.shape
        print(f"  Input waveforms: {n} waveforms, {m} samples each")
        print(f"  Window size: {n_win}")
        
        if n_win > m:
            raise ValueError(f"n_win ({n_win}) cannot exceed waveform length ({m})")
        
        # 1.2 Remove DC Offset
        waveform_dc_removed = waveform - np.mean(waveform, axis=1, keepdims=True)
        print(f"  ✓ DC offset removed")
        
        # 1.3 Extract Maximum RMS Window
        print(f"  Extracting max RMS windows...")
        #############################################################################################################
        # Remove dc again from waveform_win0[] after it is obtained from waveform_dc_removed[], to form waveform[]
         
        # ~ waveform_win0 = np.zeros((n, n_win))
        
        # ~ for i in range(n):
            # ~ max_rms = -np.inf
            # ~ best_start = 0
            
            # ~ # Slide window from position 0 to (m - n_win)
            # ~ for start in range(m - n_win + 1):
                # ~ window = waveform_dc_removed[i, start:start + n_win]
                # ~ rms = np.sqrt(np.mean(window ** 2))  # RMS = sqrt(mean(x^2))
                
                # ~ if rms > max_rms:
                    # ~ max_rms = rms
                    # ~ best_start = start
            
            # ~ waveform_win0[i, :] = waveform_dc_removed[i, best_start:best_start + n_win]
            
            # ~ if (i + 1) % 500 == 0:
                # ~ print(f"    Processed {i + 1}/{n} waveforms...")
        
        # ~ print(f"  ✓ Extracted waveform_win: shape {waveform_win0.shape}")
        
        # ~ waveform_win= waveform_win0 - np.mean(waveform_win0, axis=1, keepdims=True)
        
        #############################################################################################################
        # Do not remove dc again after waveform_win[] is selected from waveform_dc_removed[] 
        
        waveform_win = np.zeros((n, n_win))
        step = 4 # use a step of 4 to speed up the sliding window
        
        for i in range(n):
            max_rms = -np.inf
            best_start = 0
            
            # Slide window from position 0 to (m - n_win)
            for start in range(m - n_win + 1, step):
                window = waveform_dc_removed[i, start:start + n_win]
                rms = np.sqrt(np.mean(window ** 2))  # RMS = sqrt(mean(x^2))
                
                if rms > max_rms:
                    max_rms = rms
                    best_start = start
            
            waveform_win[i, :] = waveform_dc_removed[i, best_start:best_start + n_win]
            
            if (i + 1) % 100 == 0:
                print(f"    Processed {i + 1}/{n} waveforms...")
        
        print(f"  ✓ Extracted waveform_win: shape {waveform_win.shape}")
        
        #############################################################################################################

        if save_image:
            csv_txt_array_write( #ai004
                            file_path=f"{output_dir}/{file_base_name}_waveform_win.csv", 
                            a=waveform_win, 
                            transpose=False, 
                            df="{:.7f}", 
                            delimiter="\t"
                            )
                            
        # ========================================================================
        # Step 2: FFT Feature Extraction
        # ========================================================================
        print("\n[Step 2] FFT Feature Extraction...")
        
        # 2.1 Compute FFT
        fft_result = np.fft.fft(waveform_win, axis=1)  # shape (n, n_win)
        
        # 2.2 Extract Magnitude Spectrum (Positive Frequencies + DC)
        fft_mag = np.abs(fft_result[:, 1:n_win//2 + 1])  # shape (n, n_win//2 + 1)
        print(f"  ✓ FFT magnitude: shape {fft_mag.shape}")
        
        # 2.3 Optional Normalization
        if fft_normal:
            fft_mag = fft_mag / np.linalg.norm(fft_mag, axis=1, keepdims=True)
            #fft_mag = fft_mag / np.max(np.abs(fft_mag))
            print(f"  ✓ FFT features normalized (L2 norm)")
        else:
            print(f"  ✗ FFT normalization disabled")
        
        # ========================================================================
        # Step 3: K-means Clustering
        # ========================================================================
        print("\n[Step 3] K-means Clustering...")
        
        # 4.1 Determine Number of Clusters
        if n_of_c == 0:
            # Auto-optimization using silhouette score
            print(f"  Auto-optimizing clusters (k = 2 to {n_max})...")
            best_k = 2
            best_score = -1
            
            for k in range(2, n_max + 1):
                kmeans_temp = KMeans(n_clusters=k, init='k-means++', 
                                    n_init=10, random_state=42)
                labels_temp = kmeans_temp.fit_predict(fft_mag)
                score = silhouette_score(fft_mag, labels_temp)
                print(f"    k={k}: silhouette score = {score:.4f}")
                
                if score > best_score:
                    best_score = score
                    best_k = k
            
            actual_n_cluster = best_k
            print(f"  ✓ Optimal clusters: {actual_n_cluster} (score: {best_score:.4f})")
            
        elif n_of_c == 1:
            # Single cluster - all waveforms assigned to cluster 0
            actual_n_cluster = 1
            ci = np.zeros(n, dtype=int)
            print(f"  ✓ Single cluster mode (all waveforms → cluster 0)")
            
        else:
            # Fixed number of clusters
            actual_n_cluster = n_of_c
            print(f"  Fixed clusters: {actual_n_cluster}")
        
        # 4.2 Perform Final Clustering (skip if n_of_c = 1)
        if actual_n_cluster > 1:
            print(f"  Running K-means with k={actual_n_cluster}...")
            kmeans = KMeans(n_clusters=actual_n_cluster, init='k-means++', 
                           n_init=10, random_state=42)
            ci = kmeans.fit_predict(fft_mag)
            print(f"  ✓ Clustering complete")
        
        # Print cluster distribution
        print(f"\n  Cluster distribution:")
        for k in range(actual_n_cluster):
            count = np.sum(ci == k)
            percentage = 100 * count / n
            print(f"    Cluster {k}: {count} waveforms ({percentage:.1f}%)")
        
        # 4.3 Find Closest Waveform to Each Cluster Center
        print(f"\n  Finding representative waveforms...")
        ci_closest = np.zeros((actual_n_cluster, 2), dtype=int)
        
        for k in range(actual_n_cluster):
            if actual_n_cluster == 1:
                # For single cluster, choose waveform closest to mean
                cluster_center = np.mean(fft_mag, axis=0)
                distances = np.linalg.norm(fft_mag - cluster_center, axis=1)
                closest_global_idx = np.argmin(distances)
            else:
                cluster_center = kmeans.cluster_centers_[k]
                cluster_members = fft_mag[ci == k]
                distances = np.linalg.norm(cluster_members - cluster_center, axis=1)
                closest_idx_within_cluster = np.argmin(distances)
                closest_global_idx = np.where(ci == k)[0][closest_idx_within_cluster]
            
            ci_closest[k, 0] = k  # Cluster ID
            ci_closest[k, 1] = closest_global_idx  # Global waveform index
            print(f"    Cluster {k}: representative waveform index = {closest_global_idx}")
        
        # ========================================================================
        # Step 5: Save Cluster Data (if debugging=True)
        # ========================================================================
        if save_cluster:
            print("\n[Step 5] Saving cluster data...")
            
            for k in range(actual_n_cluster):
                mask = (ci == k)
                waveform_k = waveform[mask, :]
                prpd_k = prpd[mask, :]
                
                csv_txt_array_write(
                            file_path=f"{output_dir}/{file_base_name}_c{k}_waveform.csv", 
                            a=waveform_k, 
                            transpose=False, 
                            df="{:.7f}", 
                            delimiter="\t"
                            )

                csv_txt_array_write(
                            file_path=f"{output_dir}/{file_base_name}_c{k}_prpd.csv", 
                            a=prpd_k, 
                            transpose=False, 
                            df="{:.7f}", 
                            delimiter="\t"
                            )
                
                print(f"  ✓ Saved cluster {k} data ({np.sum(mask)} waveforms)")
        
        # ========================================================================
        # Step 6: Visualization (if debugging=True)
        # ========================================================================
        if save_image:
            print("\n[Step 6] Creating visualizations...")
            
            # 6.1 Define Consistent Axis Limits
            ymax = np.max(np.abs(prpd[:, 0]))
            ymin = -ymax
            x_limits = [0, 360]
            y_limits = [ymin, ymax]
            
            # 6.2 Overall PRPD Plot (All Clusters)
            plt.figure(figsize=(10, 6), dpi=150)
            scatter = plt.scatter(prpd[:, 1], prpd[:, 0], c=ci, cmap='tab10', 
                                s=20, alpha=0.6, edgecolors='k', linewidth=0.3)
            cbar = plt.colorbar(scatter, label='Cluster ID')
            if actual_n_cluster <= 10:
                cbar.set_ticks(range(actual_n_cluster))
            plt.xlim(x_limits)
            plt.ylim(y_limits)
            plt.xlabel('Phase Angle (degrees)', fontsize=12)
            plt.ylabel('Peak Amplitude', fontsize=12)
            plt.title('Clustered PRPD Pattern (All Clusters)', fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f'{output_dir}/{file_base_name}_overall_prpd.png', dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  ✓ Saved overall PRPD plot")
            
            # 6.3 Individual Cluster Plots
            colors = plt.cm.tab10(np.linspace(0, 1, 10))
            
            for k in range(actual_n_cluster):
                mask = (ci == k)
                
                plt.figure(figsize=(10, 6), dpi=150)
                plt.scatter(prpd[mask, 1], prpd[mask, 0], 
                           color=colors[k % 10], s=30, alpha=0.6, 
                           edgecolors='k', linewidth=0.3)
                plt.xlim(x_limits)
                plt.ylim(y_limits)
                plt.xlabel('Phase Angle (degrees)', fontsize=12)
                plt.ylabel('Peak Amplitude', fontsize=12)
                plt.title(f'PRPD Pattern - Cluster {k}', fontsize=14, fontweight='bold')
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(f'{output_dir}/{file_base_name}_c{k}_prpd_cluster.png', dpi=150, bbox_inches='tight')
                plt.close()
            
            print(f"  ✓ Saved {actual_n_cluster} individual cluster plots")
        
        print("\n" + "=" * 70)
        print("Clustering Complete!")
        print("=" * 70)
        
        return ci, ci_closest, actual_n_cluster
        #return ci, ci_closest, actual_n_cluster
    except Exception as e:
        # Re-raise with a function identifier, keeping the original error
        raise RuntimeError(
            f"[e-> kmeans_n_win_clustering() #ai005]:"
            f"{type(e).__name__}: {e}"
        ) from e    
################################################################################################################
#lhq_20260430 csv_txt_array_read_write package BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB
def csv_txt_array_read( #ai016
                file_path, 
                transpose=False, 
                left_n=0):
    try:
        #
        """
        Read a delimited text/csv file into a NumPy 2D array.

        Supports:
          - Delimiters: comma (','), tab ('\\t'), or space (' ') — auto-detected
          - Lines optionally wrapped in double quotes, e.g. "1.1,1.2,1.3"
          - Numbers in standard or scientific notation (e.g. 1.3E1, 2.5e-3)

        Parameters
        ----------
        file_path : str
            Path to the .txt or .csv file.
        transpose : bool, optional (default=False)
            If True, transpose the full array before column slicing.
        left_n : int, optional (default=0)
            Number of leftmost columns to keep after optional transpose.
            0 means keep all columns.

        Returns
        -------
        a        : np.ndarray   2D array of shape (n_of_r, n_of_c)
        n_of_r   : int          Rows in the returned array
        n_of_c   : int          Columns in the returned array
        n_of_r0  : int          Rows in the originally read array (before transpose/slice)
        n_of_c0  : int          Columns in the originally read array (before transpose/slice)

        Raises
        ------
        ValueError  If left_n exceeds the number of available columns after transpose.
        IOError     If the file cannot be opened or is empty.
        """

        # ------------------------------------------------------------------
        # Inner helper: strip surrounding double-quotes from a single line
        # ------------------------------------------------------------------
        def _strip_quotes(line):
            line = line.strip()
            if line.startswith('"') and line.endswith('"'):
                line = line[1:-1]
            return line

        # ------------------------------------------------------------------
        # Inner helper: auto-detect delimiter from the first non-empty line
        # ------------------------------------------------------------------
        def _detect_delimiter(sample_line):
            if '\t' in sample_line:
                return '\t'
            if ',' in sample_line:
                return ','
            return ' '   # fallback to space

        # ------------------------------------------------------------------
        # Inner helper: parse a single line into a list of floats
        # ------------------------------------------------------------------
        def _parse_line(line, delimiter):
            line = _strip_quotes(line)
            if delimiter == ' ':
                # split() handles multiple consecutive spaces
                parts = line.split()
            else:
                parts = line.split(delimiter)
            return [float(p.strip()) for p in parts if p.strip() != '']

        # ------------------------------------------------------------------
        # Read file
        # ------------------------------------------------------------------
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                raw_lines = f.readlines()
        except OSError as e:
            raise IOError(f"Cannot open file '{file_path}': {e} E08_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E08")

        # Filter out completely blank lines
        non_empty_lines = [ln for ln in raw_lines if ln.strip()]

        if not non_empty_lines:
            raise IOError(f"File '{file_path}' is empty or contains no data.")

        # Detect delimiter from the first content line (after quote-stripping)
        delimiter = _detect_delimiter(_strip_quotes(non_empty_lines[0]))

        # Parse every line into rows of floats
        data_rows = [_parse_line(ln, delimiter) for ln in non_empty_lines]

        # Validate that all rows have the same number of columns
        col_counts = [len(row) for row in data_rows]
        if len(set(col_counts)) != 1:
            raise ValueError(
                f"Inconsistent column counts across rows: {set(col_counts)}. "
                "All rows must have the same number of values."
            )

        # Build the full numpy array
        full_array = np.array(data_rows, dtype=float)

        # Record original dimensions (always the raw file shape)
        n_of_r0, n_of_c0 = full_array.shape

        # ------------------------------------------------------------------
        # Step 1: optional transpose
        # ------------------------------------------------------------------
        a = full_array.T if transpose else full_array

        # ------------------------------------------------------------------
        # Step 2: optional column slice
        # ------------------------------------------------------------------
        if left_n > 0:
            if left_n > a.shape[1]:
                raise ValueError(
                    f"left_n={left_n} exceeds the number of available columns "
                    f"({a.shape[1]}) after {'transposing' if transpose else 'reading'}."
                )
            a = a[:, :left_n]

        n_of_r, n_of_c = a.shape

        return a, n_of_r, n_of_c, n_of_r0, n_of_c0
        
    except Exception as e:
        # Re-raise with a function identifier, keeping the original error
        raise RuntimeError(
            f"[e-> csv_txt_array_read() #ai016]:"
            f"{type(e).__name__}: {e}"
        ) from e  


def csv_txt_array_write( #ai004
                    file_path, 
                    a, 
                    transpose=False, 
                    df="{:.7f}", 
                    delimiter=","):
    try:
        #
        """
        Write a NumPy 2D array to a delimited text/csv file.

        Parameters
        ----------
        file_path : str
            Path to the output .txt or .csv file. Parent directories are created
            automatically if they do not exist. Existing files are overwritten.
        a : np.ndarray
            2D NumPy array to write.
        transpose : bool, optional (default=False)
            If True, transpose ``a`` before writing.
        df : str, optional (default="{:.7f}")
            Python format string for each number.
            Examples:
              "{:.7f}"  → fixed-point, 7 decimal places  e.g.  3.1415927
              "{:.3f}"  → fixed-point, 3 decimal places  e.g.  3.142
              "{:.4e}"  → scientific, 4 decimal places   e.g.  3.1416e+00
              "{:.6E}"  → scientific uppercase            e.g.  3.141593E+00
              "{:.5g}"  → shortest of fixed/scientific   e.g.  3.1416
        delimiter : str, optional (default="\\t")
            Column separator written between values: "\\t", ",", or " ".

        Returns
        -------
        None

        Raises
        ------
        ValueError  If ``a`` is not a 2D NumPy array.
        ValueError  If ``df`` is not a valid Python float format string.
        ValueError  If ``delimiter`` is not one of "\\t", ",", or " ".
        IOError     If the file cannot be written.
        """

        # ------------------------------------------------------------------
        # Inner helper: validate that df is a usable float format string
        # ------------------------------------------------------------------
        def _validate_format(fmt):
            try:
                result = fmt.format(3.14159)
                float(result)   # ensure the formatted value is still numeric
            except (ValueError, KeyError, IndexError) as e:
                raise ValueError(
                    f"df='{fmt}' is not a valid Python float format string. "
                    f"Error: {e} E09_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E09"
                    "Examples of valid formats: '{:.7f}', '{:.4e}', '{:.5g}'."
                )

        # ------------------------------------------------------------------
        # Inner helper: validate delimiter choice
        # ------------------------------------------------------------------
        def _validate_delimiter(dlm):
            if dlm not in ('\t', ',', ' '):
                raise ValueError(
                    f"delimiter='{dlm}' is not supported. "
                    "Choose one of: '\\t' (tab), ',' (comma), ' ' (space)."
                )

        # ------------------------------------------------------------------
        # Validate inputs
        # ------------------------------------------------------------------
        if not isinstance(a, np.ndarray) or a.ndim != 2:
            raise ValueError(
                f"'a' must be a 2D NumPy array, "
                f"got type={type(a).__name__}"
                + (f" with ndim={a.ndim}" if isinstance(a, np.ndarray) else "") + "."
            )

        _validate_format(df)
        _validate_delimiter(delimiter)

        # ------------------------------------------------------------------
        # Step 1: optional transpose
        # ------------------------------------------------------------------
        out = a.T if transpose else a

        # ------------------------------------------------------------------
        # Step 2: format and write
        # ------------------------------------------------------------------
        try:
            # Create parent directories if needed
            parent = os.path.dirname(os.path.abspath(file_path))
            os.makedirs(parent, exist_ok=True)

            with open(file_path, 'w', encoding='utf-8') as f:
                for row in out:
                    line = delimiter.join(df.format(val) for val in row)
                    f.write(line + '\n')

        except OSError as e:
            raise IOError(f"Cannot write to file '{file_path}': {e}  E10_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E10")
    
    except Exception as e:
        # Re-raise with a function identifier, keeping the original error
        raise RuntimeError(
            f"[e-> csv_txt_array_write() #ai004]:"
            f"{type(e).__name__}: {e}"
        ) from e  
#lhq_20260430 csv_txt_array_read_write package EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE
################################################################################################################

#lhq_20251127 Added save_array_data() & read_array_data() for kmeans_n_win_clustering()
def read_array_data(
        data_path="./waveform.csv",     # data file path
        delimiter='\t',                 # delimiter='\t' or ','; use None for "any whitespace"
        transpose=False,                # False: do not transpose; True: transpose
        left_n_columns=0                # 0: return array with all columns; n: return array with left n columns
        ):
    """
    Read numerical data from a delimited text file into a NumPy array.

    Parameters:
    -----------
    data_path : str
        Path to the input .csv or .txt file containing numerical data
    delimiter : str or None, default='\t'
        Column separator character (e.g., '\t' for tab, ',' for comma).
        If None, split on any whitespace (spaces, tabs, multiple spaces, etc.).
    transpose : bool, default=False
        If True, transpose the array after reading
    left_n_columns : int, default=0
        Number of leftmost columns to keep
        - 0: Keep all columns (no column selection)
        - n > 0: Keep only the first n columns
        - If n >= total_columns: Keep all columns

    Returns:
    --------
    tuple: (nparray, n_rows, n_cols)
        nparray : numpy.ndarray
            NumPy array containing the processed numerical data
        n_rows : int
            Number of rows in the final array
        n_cols : int
            Number of columns in the final array

    Raises:
    -------
    FileNotFoundError
        If the specified file does not exist
    ValueError
        If the file contains non-numeric data, has inconsistent row lengths,
        or if left_n_columns is negative
    """

    # Validate left_n_columns parameter
    if left_n_columns < 0:
        raise ValueError("left_n_columns must be non-negative (>= 0)")

    # Check if file exists
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"File not found: {data_path}")

    try:
        # Read the file
        with open(data_path, 'r') as f:
            lines = f.readlines()

        # Remove empty lines and strip whitespace
        lines = [line.rstrip("\n\r") for line in lines if line.strip()]

        if len(lines) == 0:
            raise ValueError(f"File is empty: {data_path}")

        data_rows = []
        row_lengths = []

        for i, raw_line in enumerate(lines):
            line = raw_line.strip()

            # --- 1) Strip surrounding quotes for whole line: "...." or '....'
            if len(line) >= 2 and line[0] == line[-1] and line[0] in ("'", '"'):
                line = line[1:-1].strip()

            # --- 2) Split line into values ---
            if delimiter is None:
                # Split on any whitespace
                values = line.split()
            else:
                # First try the requested delimiter
                values = line.split(delimiter)

                # Fallback: if we got only 1 field but there are spaces/tabs inside,
                # split on generic whitespace instead (handles lines like "a b c" when delimiter='\t')
                if len(values) == 1 and (" " in values[0] or "\t" in values[0]):
                    values = values[0].split()

            row_lengths.append(len(values))

            # --- 3) Convert each value to float, stripping quotes on each token ---
            numeric_row = []
            for val in values:
                v = val.strip().strip('"').strip("'")  # remove outer spaces and quotes
                if v == "":
                    raise ValueError(
                        f"Empty numeric field found in line {i+1}: {raw_line[:80]!r}"
                    )
                try:
                    numeric_row.append(float(v))
                except ValueError as e:
                    raise ValueError(
                        f"Non-numeric data found in line {i+1}: {raw_line[:80]!r} "
                        f"(problem token: {val!r})"
                    ) from e

            data_rows.append(numeric_row)

        # --- 4) Check for inconsistent row lengths ---
        if len(set(row_lengths)) > 1:
            raise ValueError(
                f"Inconsistent row lengths detected. "
                f"Found rows with {min(row_lengths)} to {max(row_lengths)} columns. "
                f"All rows must have the same number of columns."
            )

        # Convert to NumPy array
        nparray = np.array(data_rows, dtype=float)

    except FileNotFoundError:
        raise
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Error reading file {data_path}: {str(e)}") from e

    # Apply transpose if requested
    if transpose:
        nparray = nparray.T

    # Apply column selection if requested
    if left_n_columns > 0 and left_n_columns < nparray.shape[1]:
        nparray = nparray[:, :left_n_columns]
    # If left_n_columns == 0 or left_n_columns >= nparray.shape[1], keep all columns

    # Get final dimensions
    n_rows, n_cols = nparray.shape

    return (nparray, n_rows, n_cols)

def save_array_data(    # kmeans_n_win_clustering() uses this function when debugging = True
        nparray,                        # numpyarray to be saved
        data_path="./waveform.csv",     # filename
        delimiter='\t',                 # delimiter: '\t' or ','
        transpose=False                 # False: not transpose'; True: transpose
        ):
    """
    Save a NumPy array to a delimited text file.
    
    Parameters:
    -----------
    nparray : numpy.ndarray
        NumPy array to be saved
    data_path : str, default="./waveform.csv"
        Path where the file will be saved
    delimiter : str, default='\t'
        Column separator character (e.g., '\t' for tab, ',' for comma)
    transpose : bool, default=False
        If True, transpose the array before saving
    
    Returns:
    --------
    None
    
    Raises:
    -------
    ValueError
        If nparray is not a valid NumPy array or has invalid dimensions
    PermissionError
        If the file cannot be written due to permission issues
    OSError
        If there are other file system errors
    """
    
    # Validate input
    if not isinstance(nparray, np.ndarray):
        raise ValueError("Input must be a NumPy array")
    
    if nparray.ndim != 2:
        raise ValueError(f"Array must be 2-dimensional. Got {nparray.ndim} dimensions")
    
    if nparray.size == 0:
        raise ValueError("Cannot save an empty array")
    
    # Create a copy to avoid modifying the original array
    data_to_save = nparray.copy()
    
    # Apply transpose if requested
    if transpose:
        data_to_save = data_to_save.T
    
    try:
        # Create directory if it doesn't exist
        directory = os.path.dirname(data_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        
        # Save the array to file
        np.savetxt(data_path, data_to_save, delimiter=delimiter, fmt='%.4f')
        
    except PermissionError as e:
        raise PermissionError(f"Permission denied: Cannot write to {data_path}") from e
    except OSError as e:
        raise OSError(f"Error writing file {data_path}: {str(e)}") from e
    except Exception as e:
        raise Exception(f"Unexpected error saving array to {data_path}: {str(e)}") from e

def is_shc( #ai012
            prpd
            ): # check if a prpd is SHC signal by looking at the prpd distribution pattern along phase angle
    try:
        #
        """
        Check if 50% or more of prpd[:,1] values fall into specific phase angle intervals.
        Parameters:
        prpd (np.ndarray): A numpy array of shape (n, 2)
        Returns:
        bool: True if 80% or more of the phase values fall within the given ranges, False otherwise.
        """

        if not isinstance(prpd, np.ndarray) or prpd.shape[1] != 2:
            raise ValueError("Input must be a numpy array of shape (n, 2)")

        phase_angles = prpd[:, 1]

        # Define the intervals
        mask = (
            ((phase_angles >= 0) & (phase_angles <= 5)) |
            ((phase_angles >= 175) & (phase_angles <= 185)) |
            ((phase_angles >= 355) & (phase_angles <= 360))
        )

        proportion_in_range = np.sum(mask) / len(phase_angles)
        print("proportion_in_range in is_shc() = ", proportion_in_range, "$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$")
        print("np.sum(mask) = ", np.sum(mask), "  len(phase_angles) = ", len(phase_angles))
        return proportion_in_range >= 0.5 # return True or False based on (proportion_in_range >= 0.5)
    
    except Exception as e:
        # Re-raise with a function identifier, keeping the original error
        raise RuntimeError(
            f"[e-> is_shc() #ai012]:"
            f"{type(e).__name__}: {e}"
        ) from e  
# ~ def array_read(                 # Read a numerical array from a CSV or text file.
            # ~ filepath,           # 'str': Path to the file containing the array
            # ~ transpose=False     # 'bool': If True, transpose the array before returning (default: False)
            # ~ ):
    # ~ """
    # ~ Returns:
    # ~ tuple: (arr, n, m) where:
        # ~ - arr: numpy array containing the numerical data
        # ~ - n: number of rows (after potential transpose)
        # ~ - m: number of columns (after potential transpose)
    # ~ The function supports delimiters: comma (,), space ( ), and tab (\t)
    # ~ """
    # ~ try:
        # ~ with open(filepath, 'r') as file:
            # ~ lines = file.readlines()
        
        # ~ # Remove empty lines and strip whitespace
        # ~ lines = [line.strip() for line in lines if line.strip()]
        
        # ~ if not lines:
            # ~ raise ValueError("File is empty or contains no valid data")
        
        # ~ arr = []
        # ~ m = None  # Number of columns (will be determined from first row)
        
        # ~ for i, line in enumerate(lines):
            # ~ # Split by comma, space, or tab using regex
            # ~ # This pattern splits on one or more spaces, tabs, or commas
            # ~ row_values = re.split(r'[,\s\t]+', line.strip())
            
            # ~ # Remove empty strings that might result from splitting
            # ~ row_values = [val for val in row_values if val]
            
            # ~ if not row_values:
                # ~ continue  # Skip empty rows
            
            # ~ # Convert to numbers
            # ~ try:
                # ~ numeric_row = []
                # ~ for val in row_values:
                    # ~ # Try to convert to int first, then float
                    # ~ try:
                        # ~ numeric_row.append(int(val))
                    # ~ except ValueError:
                        # ~ numeric_row.append(float(val))
                
                # ~ # Check consistency of column count
                # ~ if m is None:
                    # ~ m = len(numeric_row)
                    # ~ if m < 2:
                        # ~ raise ValueError("Each row must have at least 2 columns")
                # ~ elif len(numeric_row) != m:
                    # ~ raise ValueError(f"Inconsistent number of columns. Row {i+1} has {len(numeric_row)} columns, expected {m} E_TF_003")
                
                # ~ arr.append(numeric_row)
                
            # ~ except ValueError as e:
                # ~ raise ValueError(f"Error converting values to numbers in row {i+1}: {e} E_TF_002")
        
        # ~ n = len(arr)
        
        # ~ # Validate minimum requirements
        # ~ if n < 2:
            # ~ raise ValueError("Array must have at least 2 rows")
        # ~ if m < 2:
            # ~ raise ValueError("Array must have at least 2 columns")
        
        # ~ # Convert list to numpy array
        # ~ arr = np.array(arr)
        
        # ~ # Transpose if requested
        # ~ if transpose:
            # ~ arr = arr.T
            # ~ n, m = m, n  # Swap dimensions after transpose
        
        # ~ return arr, n, m
        
    # ~ except FileNotFoundError:
        # ~ raise FileNotFoundError(f"File '{filepath}' not found E_TF_004")
    # ~ except Exception as e:
        # ~ raise Exception(f"Error reading file '{filepath}': {e}   E_TF_001")


# ~ def array_write(                # Write a numpy array to a CSV or text file.
            # ~ arr,                # (numpy.ndarray): 2D numpy array to write to file
            # ~ filepath,           # (str): Path where the file will be saved
            # ~ transpose=False     # (bool): If True, transpose the array before writing (default: False)
            # ~ ):       
        # ~ # Transpose if requested
        # ~ if transpose:
            # ~ arr = arr.T
        
        # ~ # Check minimum size requirements
        # ~ n, m = arr.shape
        # ~ if n < 2 or m < 2:
            # ~ raise ValueError("Array must have at least 2 rows and 2 columns")
        
        # ~ with open(filepath, 'w') as file:
            # ~ for i, row in enumerate(arr):
                # ~ # Convert each element to string and join with commas
                # ~ # row_str = ','.join(str(val) for val in row) #lhq_20250802
                # ~ row_str = '\t'.join(str(val) for val in row) #lhq_20250802
                # ~ file.write(row_str)
                # ~ # Add newline except for the last row
                # ~ if i < len(arr) - 1:
                    # ~ file.write('\n')
        
        # ~ print(f"Array successfully written to '{filepath}' ({n} rows × {m} columns)")
        
    # ~ except Exception as e:
        # ~ raise Exception(f"Error writing array to file '{filepath}': {e}")           # The function writes comma-separated values by default.

    # ~ try:
        # ~ # Ensure arr is a numpy array
        # ~ if not isinstance(arr, np.ndarray):
            # ~ arr = np.array(arr)
        
        # ~ # Check if array is 2D
        # ~ if arr.ndim != 2:
            # ~ raise ValueError("Array must be 2-dimensional")
        
        # ~ # Transpose if requested
        # ~ if transpose:
            # ~ arr = arr.T
        
        # ~ # Check minimum size requirements
        # ~ n, m = arr.shape
        # ~ if n < 2 or m < 2:
            # ~ raise ValueError("Array must have at least 2 rows and 2 columns")
        
        # ~ with open(filepath, 'w') as file:
            # ~ for i, row in enumerate(arr):
                # ~ # Convert each element to string and join with commas
                # ~ # row_str = ','.join(str(val) for val in row) #lhq_20250802
                # ~ row_str = '\t'.join(str(val) for val in row) #lhq_20250802
                # ~ file.write(row_str)
                # ~ # Add newline except for the last row
                # ~ if i < len(arr) - 1:
                    # ~ file.write('\n')
        
        # ~ print(f"Array successfully written to '{filepath}' ({n} rows × {m} columns)")
        
    # ~ except Exception as e:
        # ~ raise Exception(f"Error writing array to file '{filepath}': {e}")

# For both 32x32 and 60x60

def resample_for_prpd(  #ai003   # waveform[] (n,m); prpd[]: (n,3) or (n,2)
            waveform, 
            prpd, 
            percent_trigger_level=80.0
            ): 
    try:
        #
        # Step 1: Validate input shapes
        if waveform.shape[0] != prpd.shape[0]:
            raise ValueError("Mismatch in number of waveforms and PRPD entries.")

        # Step 2: Process each waveform
        for i in range(waveform.shape[0]):
            wf = waveform[i]

            # Compute V_max, V_min, V_pk_abs, V_av_abs
            V_max = np.max(wf)
            V_min = np.min(wf)
            V_pk_abs = max(abs(V_max), abs(V_min))
            V_min_abs = min(abs(V_max), abs(V_min))

            # Calculate trigger level
            if (V_pk_abs - V_min_abs)/V_pk_abs < 0.5:
                trigger_level = V_pk_abs * 0.3
            else:
                trigger_level = V_pk_abs * (percent_trigger_level / 100.0)
                if trigger_level <= V_min_abs:
                    trigger_level = V_min_abs * (percent_trigger_level / 100.0)

            # Find first crossing and determine sign
            prpd_sign = 0
            for sample in wf:
                if abs(sample) > trigger_level:
                    prpd_sign = np.sign(sample)
                    break

            # Update peak value in prpd[:, 0]
            prpd[i, 0] = V_pk_abs * prpd_sign

        return prpd
    except Exception as e:
        # Re-raise with a function identifier, keeping the original error
        raise RuntimeError(
            f"[e-> resample_for_prpd()  #ai003]:"
            f"{type(e).__name__}: {e}"
        ) from e

# split prpd_rs[], waveform_data[] according to ci[]
# file_path: for saving slipped prpd_rs and waveform_data
# transpose=True is for array_write() prpd[]
# srray_write() waveform() is ussing default transpose=False

def prpd_waveform_splitting( #ai007                                          # split prpd_rs[], waveform_data[] according to ci[]
                            prpd,                                           # prpd to be splitted according to ci; e.g. re-sampled prpd_rs; shape of (n,2)
                            waveform,                                       # waveform to be splitted according to ci; shape of (n,m)
                            ci,                                             # claster index: 0, ..., 2,1,... 2, ...; shape of (n,); index = index.reshape(-1, 1)
                            file_basepath="C:\\git\\lhq_pd_ai_TF\\basename",    # file_basepath should be basepath without '.csv' to form file_path: for saving slipped prpd_rs and waveform_data; "/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER"
                            transpose=True,                                 # transpose=True: save (n,2) to (2,n)
                            debugging=True              # If splitted prpd[], (2,n) & waveform[] should be saved and prpd_ds[], (32x32) should be ploted and displayed; 
                            ):                          # file_basepath="/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ"; filepath: "/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ_3_prpd.csv"

    # Input validation
    if not isinstance(prpd, np.ndarray) or not isinstance(waveform, np.ndarray) or not isinstance(ci, np.ndarray):
        raise TypeError("All inputs must be numpy arrays")
    if prpd.size == 0 or waveform.size == 0 or ci.size == 0:
        raise ValueError("Input arrays cannot be empty")
    # Validate shapes
    if len(prpd.shape) != 2 or prpd.shape[1] != 2:  # len(prpd.shape) returns the number of dimensions of the array.
        raise ValueError(f"PRPD array must have shape (n, 2), got {prpd.shape}")
    if len(waveform.shape) != 2:
        raise ValueError(f"Waveform array must be 2D, got {waveform.shape}")
    if len(ci.shape) != 1:
        raise ValueError(f"Cluster index array must be 1D, got {ci.shape}")
    
    # Check if number of rows match
    n = prpd.shape[0]
    if waveform.shape[0] != n or ci.shape[0] != n:
        raise ValueError(f"All arrays must have same number of rows. "
                        f"PRPD: {prpd.shape[0]}, Waveform: {waveform.shape[0]}, CI: {ci.shape[0]}")
    
    # Get unique cluster indices and sort them
    unique_clusters = np.unique(ci)
    num_clusters = len(unique_clusters)     # number of unique clusters
    
    # Initialize output lists
    prpd_clusters = []          # prpd of a unique cluster will be an numpy array member in list prpd_clusters[]
    waveform_clusters = []      # waveform of a unique cluster will be an numpy array member in list waveform_clusters[] 
    
    # Process each cluster
    for cluster_idx in unique_clusters:
        # Find indices belonging to this cluster
        cluster_mask = (ci == cluster_idx)      # cluster_mask[] is a Boolean array of shape (n,)
        
        # Extract data for this cluster
        prpd_cluster = prpd[cluster_mask]
        waveform_cluster = waveform[cluster_mask]
        
        # Add to output lists
        prpd_clusters.append(prpd_cluster)
        waveform_clusters.append(waveform_cluster)
        
        # Generate file paths
        prpd_path = f"{file_basepath}_{cluster_idx}_prpd.csv"           # file_basepath should be basepath without '.csv' (basepath = os.path.splitext(filepath)[0]; ext = os.path.splitext(filepath)[1])
        waveform_path = f"{file_basepath}_{cluster_idx}_waveform.csv"
        
        if debugging:
            # Save to files using the provided function
            try:
                # ~ array_write(prpd_cluster, prpd_path, transpose=transpose) # transpose: True (2,n), False (n,2)
                csv_txt_array_write(
                        file_path=prpd_path, 
                        a=prpd_cluster, 
                        transpose=transpose, 
                        df="{:.7f}", 
                        delimiter="\t"
                        )
                # ~ array_write(waveform_cluster,waveform_path, transpose=False)
                csv_txt_array_write(
                        file_path=waveform_path, 
                        a=waveform_cluster, 
                        transpose=False, 
                        df="{:.7f}", 
                        delimiter="\t"
                        )    
            except Exception as e:
                print(f"Error saving cluster {cluster_idx} data: {str(e)}")
    
    return (
        num_clusters,       # number of unique clusters
        prpd_clusters,      # list of prpd[] of unique clusters
        waveform_clusters   # list of waveform[] of unique clusters
    )
    
"""
def prpd_waveform_splitting(  # ai007
                            prpd,
                            waveform,
                            ci,
                            file_basepath="C:\\git\\lhq_pd_ai_TF\\basename",
                            transpose=True,
                            debugging=True
                            ):
    try:
        #
        # Input validation
        if not isinstance(prpd, np.ndarray) or not isinstance(waveform, np.ndarray) or not isinstance(ci, np.ndarray):
            raise TypeError("All inputs must be numpy arrays")
        if prpd.size == 0 or waveform.size == 0 or ci.size == 0:
            raise ValueError("Input arrays cannot be empty")
        if len(prpd.shape) != 2 or prpd.shape[1] != 2:
            raise ValueError(f"PRPD array must have shape (n, 2), got {prpd.shape}")
        if len(waveform.shape) != 2:
            raise ValueError(f"Waveform array must be 2D, got {waveform.shape}")
        if len(ci.shape) != 1:
            raise ValueError(f"Cluster index array must be 1D, got {ci.shape}")

        n = prpd.shape[0]
        if waveform.shape[0] != n or ci.shape[0] != n:
            raise ValueError(f"All arrays must have same number of rows. "
                            f"PRPD: {prpd.shape[0]}, Waveform: {waveform.shape[0]}, CI: {ci.shape[0]}")

        unique_clusters = np.unique(ci)
        num_clusters = len(unique_clusters)

        prpd_clusters = []
        waveform_clusters = []
        ci_clusters = []          # <-- NEW: parallel list holding the cluster-index rows

        for cluster_idx in unique_clusters:
            cluster_mask = (ci == cluster_idx)

            prpd_cluster = prpd[cluster_mask]
            waveform_cluster = waveform[cluster_mask]
            ci_cluster = ci[cluster_mask]         # <-- NEW: same mask, so same order/length
            # equivalently: ci_cluster = np.full(prpd_cluster.shape[0], cluster_idx)

            prpd_clusters.append(prpd_cluster)
            waveform_clusters.append(waveform_cluster)
            ci_clusters.append(ci_cluster)        # <-- NEW

            prpd_path = f"{file_basepath}_{cluster_idx}_prpd.csv"
            waveform_path = f"{file_basepath}_{cluster_idx}_waveform.csv"

            if debugging:
                try:
                    csv_txt_array_write(file_path=prpd_path, a=prpd_cluster,
                                         transpose=transpose, df="{:.7f}", delimiter="\t")
                    csv_txt_array_write(file_path=waveform_path, a=waveform_cluster,
                                         transpose=False, df="{:.7f}", delimiter="\t")
                except Exception as e:
                    print(f"Error saving cluster {cluster_idx} data: {str(e)}")

        ci_new = np.concatenate(ci_clusters)      # <-- NEW: ready-to-use flat array, aligned with vstack output

        return (
            num_clusters,
            prpd_clusters,
            waveform_clusters,
            ci_clusters,     # <-- NEW: list version, parallel to prpd_clusters/waveform_clusters
            ci_new            # <-- NEW: pre-concatenated version, matches np.vstack(prpd_clusters) row-for-row
        )
    except Exception as e:
        # Re-raise with a function identifier, keeping the original error
        raise RuntimeError(
            f"[prpd_waveform_splitting() / #ai007] failed on file '{file_path}': "
            f"{type(e).__name__}: {e}"
        ) from e
"""

def prpd_ds_from_prpd_waveform( #ai001  # generate prpd_ds array (prpd_ds as input to TF model)
        prpd_data:np.array,     # input prpd_data[]
        waveform_data:np.array, # input waveform_data[]
        class_labels,           # class_labels=['Internal', 'Noise', 'Shc']
        file_basepath,          # file_basepath should be basepath without '.csv' to form file_path: for saving slipped prpd_rs and waveform_data; "/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER"
        n_of_c=0,               # Number of clusters. If 0, determine optimal number via silhouette analysis: int
        n_max=6,                # Maximum clusters to consider when determining optimal cluster count: int
        trigger_pct = 95.0,     # percentage used in resample_for_prpd(...percent_trigger_level...) to determine trigger level in resampline (10.0,99.0)
        time_features=True,     # Whether to include time-domain features in hybrid_waveform_clustering(): bool
        freq_weight=0.5,        # Weight for frequency-domain features (0.0-1.0) in hybrid_waveform_clustering(): float
        debugging=True          # If splitted prpd[], (2,n) & waveform[] should be saved and prpd_ds[], (32x32) should be ploted and displayed; 
        ):                      # file_basepath="/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ"; filepath: "/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ_3_prpd.csv"
			
    try:
        #
        script_dir = os.path.dirname(os.path.abspath(__file__))                     # Extract the dir of the current Python script: f"{home_user}/workspace64/pd_prediction_pkg"
        prpd_overall_path = os.path.join(script_dir, "prpd_overall.csv")            # For saving "prpd_overall.csv"
        waveform_overall_path = os.path.join(script_dir, "waveform_overall.csv")    # For saving "waveform_overall.csv"
        
        # Clustering prpd_data[] and waveform_data with kmeans_n_win_clustering() / kmeans_n_win_ampl_clustering()
        try:
            #
            (   ci,         	# Cluster index per waveform (shape (n,)): np.ndarray
                ci_closest, 	# [cluster_id, closest_waveform_index] per cluster (shape: n_clusters, 2): np.ndarray
                n_c,        	# Actual number of clusters used: int
                waveform_ra,	# re-arraged waveform[] according to ci[]
                prpd_ra			# re-arreanged prpd[] accoding to ci[]
            # ~ ) = kmeans_n_win_clustering( #ai005
                    # ~ waveform=waveform_data,     # shape (n, m): n waveforms, m samples each
                    # ~ prpd=prpd_rs,               # shape (n, 2): [peak_amplitude, phase_angle]
                    # ~ n_win=100,                  # window size for waveform_win extraction
                    # ~ n_of_c=n_of_c,              # Target clusters: 0=auto-optimize, 1=single cluster, n≥2=fixed
                    # ~ n_max=n_max,  		        # Maximum clusters when auto-optimizing (n_of_c=0)
                    # ~ fft_normal=True,            # Normalize FFT features before clustering
                    # ~ save_cluster=False,
                    # ~ save_image=False,
                    # ~ output_dir=script_dir,      # output directory
                    # ~ file_base_name="output_of_kmeans_n_clustering"
                    # ~ )
            ) = kmeans_n_win_ampl_clustering_ra( #ai006a
                    waveform=waveform_data,             # shape (n, m): n waveforms, m samples each
                    prpd=prpd_data,                     # shape (n, 2): [peak_amplitude, phase_angle]
                    n_win=100,                          # window size for waveform_win extraction
                    n_of_c=n_of_c,                      # n_of_c: 0=auto-optimize, 1=single cluster, ≥2=fixed. initially 0 to determine the best n_c
                    n_max=n_max,                        # Maximum clusters when auto-optimizing (n_of_c=0)
                    fft_normal=True,                    # Normalize FFT features by row max before clustering
                    fft_feature_percentage=0.5,         # FFT weight (0~1); CDF weight = 1 - this
                    save_cluster=False,                 # Save per-cluster prpd.csv / waveform.csv
                    save_image=False,                   # Save PRPD plots and waveform_win CSV
                    output_dir=script_dir,              # Output directory
                    file_base_name="output_of_kmeans_n_clustering"     # Base filename (without suffixes)  
                    )     
        except Exception as e:
            print("e-> kmeans_n_win_ampl_clustering() - first calling")
            traceback.print_exc()      # shows the exact file + line inside tf_pd_predict's package
            raise                      # keep this so data_upload()'s own handler still sees the failure
            
        # split prpd_rs[], waveform_data[] according to ci[]
        # file_path: for saving splitt prpd_rs and waveform_data
        # transpose=True is for array_write() prpd[]
        # srray_write() waveform() is ussing default transpose=False
        try:
            #
            (
                num_clusters,                   # number of unique clusters of all clustered waveforms
                prpd_clusters_to_be_corrected,  # splitted prpd of unique clusters in a list. This prpd may still have polarity problem
                waveform_clusters,              # splitted waveform of unique clusters in a list
            ) = prpd_waveform_splitting( #ai007
                prpd_ra,                      # Input prpd_data[] (n,2)
                waveform_ra,                  # Input waveform_data[] (n,m)
                ci,                             # Cluster index of prpd_data[]/waveform_dad[], belonging to which cluster after clustering
                file_basepath=file_basepath,    # file_basepath should be basepath without '.csv' (basepath = os.path.splitext(filepath)[0]; ext = os.path.splitext(filepath)[1])
                transpose=True,                 # transpose=True is for array_write() prpd[]
                debugging=debugging             # If splitted prpd[], (2,n) & waveform[] should be saved and prpd_ds[], (60x60) should be ploted and displayed; 
                )                               # file_basepath="/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ"; filepath: "/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ_3_prpd.csv"
        except Exception as e:
            print("e-> prpd_waveform_splitting()")
            traceback.print_exc()      # shows the exact file + line inside tf_pd_predict's package
            raise                      # keep this so data_upload()'s own handler still sees the failure

        # Correct polarity of prpd[] by analysing crresponding waveform[] for every splitted cluster
        prpd_clusters = [
            prpd_correction( #ai008
                        prpd, 
                        waveform, 
                        n_iter=10, 
                        seed=0) 
            for prpd, waveform in zip(prpd_clusters_to_be_corrected, waveform_clusters)
        ]
        
        # ~ # vstack sub prpd[]s to form a new overall prpd[]
        # ~ prpd_overall = np.vstack(prpd_clusters)
        # ~ # vstack sub waveform[]s to form a new overall waveform[]
        # ~ waveform_overall = np.vstack(waveform_clusters)
        # ~ # Please note after np.vstack(), ci[] may not still be corresponding to prpd_overall[]/waveform_overall[] 
        
        # ~ # Do second clustering to make ci_2[] be corresponding to prpd_overall_2[]/waveform_overall_2[]
        # ~ try:
            # ~ #
            # ~ (   ci_2,         # Cluster index per waveform (shape (n,)): np.ndarray
                # ~ ci_closest_2, # [cluster_id, closest_waveform_index] per cluster (shape: n_clusters, 2): np.ndarray
                # ~ n_c_2,        # Actual number of clusters used: int
            # ~ ) = kmeans_n_win_ampl_clustering( #ai006
                    # ~ waveform=waveform_overall,          # shape (n, m): n waveforms, m samples each
                    # ~ prpd=prpd_overall,                  # shape (n, 2): [peak_amplitude, phase_angle]
                    # ~ n_win=100,                          # window size for waveform_win extraction
                    # ~ n_of_c=num_clusters,                # 0=auto-optimize, 1=single cluster, ≥2=fixed. use n_c of previous clustering result
                    # ~ n_max=n_max,                        # Maximum clusters when auto-optimizing (n_of_c=0)
                    # ~ fft_normal=True,                    # Normalize FFT features by row max before clustering
                    # ~ fft_feature_percentage=0.5,         # FFT weight (0~1); CDF weight = 1 - this
                    # ~ save_cluster=False,                 # Save per-cluster prpd.csv / waveform.csv #####: normal operation -> False
                    # ~ save_image=False,                   # Save PRPD plots and waveform_win CSV     #####: normal operation -> False
                    # ~ output_dir=script_dir,              # Output directory
                    # ~ file_base_name="output_of_kmeans_n_clustering"     # Base filename (without suffixes)  
                    # ~ )  
        # ~ except Exception as e:
            # ~ print("e-> kmeans_n_win_ampl_clustering() - second calling")
            # ~ traceback.print_exc()      # shows the exact file + line inside tf_pd_predict's package
            # ~ raise                      # keep this so data_upload()'s own handler still sees the failure
            
        # ~ # Splitting again to make sure the prpd/waveform clusters are corresponding to ci_2[]        
        # ~ try:
            # ~ #
            # ~ (
                # ~ num_clusters_2,           # number of unique clusters
                # ~ prpd_clusters_2,    #prpd_clusters,          # splitted prpd of unique clusters in a list
                # ~ waveform_clusters_2       # splitted waveform of unique clusters in a list
            # ~ ) = prpd_waveform_splitting( #ai007
                # ~ prpd_overall,                        # re-sampled prpd
                # ~ waveform_overall,                  # original waveform
                # ~ ci_2,                             # Cluster index per waveform (shape: n,): np.ndarray
                # ~ file_basepath=file_basepath,    # file_basepath should be basepath without '.csv' (basepath = os.path.splitext(filepath)[0]; ext = os.path.splitext(filepath)[1])
                # ~ transpose=True,                 # transpose=True is for array_write() prpd[]
                # ~ debugging=debugging             # If splitted prpd[], (2,n) & waveform[] should be saved and prpd_ds[], (32x32) should be ploted and displayed; 
                # ~ )   
        # ~ except Exception as e:
            # ~ print("e-> prpd_waveform_spliting()")
            # ~ traceback.print_exc()      # shows the exact file + line inside tf_pd_predict's package
            # ~ raise                      # keep this so data_upload()'s own handler still sees the failure    
        
        
        # ~ # vstack sub prpd[]s to form a new overall prpd[]
        # ~ prpd_overall_2 = np.vstack(prpd_clusters_2)
        # ~ # vstack sub waveform[]s to form a new overall waveform[]
        # ~ waveform_overall_2 = np.vstack(waveform_clusters_2)
        
        # Save prpd_overall.csv for "shutil.move('prpd_overall.csv', prpd_overall_csv_path)" in data_upload() #pkg014
        csv_txt_array_write( #ai004
                            file_path=prpd_overall_path, 
                            a=prpd_ra, 
                            transpose=True, # prpd_overall[] (n,2), True means to transpose to prpd_overall.csv (2,n)
                            df="{:.7f}", 
                            delimiter="\t"
                            ) # shape (2, n)
        # Save waveform_overall.csv for "shutil.move('waveform_overall.csv', waveform_overall_csv_path)" data_upload() #pkg014                                                                
        csv_txt_array_write( #ai004
                            file_path=waveform_overall_path, 
                            a=waveform_ra, 
                            transpose=False, # waveform does not need transpose
                            df="{:.7f}", 
                            delimiter="\t"
                            ) # shape (n, m)
        
        
        # for each prpd_cluster prepare prpd_ds. This is to transition every prpd[] into a 60x60 image but in the format of a numpy_array
        # note that prpd_clusters is multi-line tuple (prpd[],)
        # class_labels=['Internal', 'Noise', 'Shc']
        
        try:
            #
            prpd_ds_array = []  # list for blured prpd_ds[] corresponding to the prpd cluster in prpd_clusters_2 list
            ds_class_id = []    # list for c_id (class id)
            
            # Loop through every cluster prpd[] in the prpd_clusters_2 list
            for split_prpd in zip(prpd_clusters):           # Note that 'split_prpd' is an one element tuple, the element is numpyarray with shape of (n,2)
                prpd_img = prpd_img_60x60( #ai009           # prpd_img[] is a 60x60 image
                                prpd=split_prpd[0],         # np_array
                                grey_scale=1                # 0: normalized grey scale; 1: binary prpd_img
                                )
                prpd_ds = blur_prpd_img_binary_avg( #ai010  # Make image blur so AI can easily recognize it
                                prpd_img=prpd_img,          # np.ndarray, 
                                blur_degree=2               # int = 1, radias is 2
                                )
                prpd_ds_array.append(prpd_ds)               # adding pepd_ds[] into prpd_ds_array
                
                # For 60x60
                c_id = tf_predict( #ai011
                                prpd_ds)    # use TF model, prpd_6060_model.tflite, to predict the class id
                
                if is_shc( #ai012
                        split_prpd[0]):     # class_labels=['Internal', 'Noise', 'Shc']/[0, 1, 2] 
                    c_id=2                  # if a split_prpd[0] is SHC pattern, assign its class ID c_id=2   
                
                ds_class_id.append(c_id)
                
        except Exception as e:
            print("e-> split_prpd in zip(prpd_clusters)")
            traceback.print_exc()      # shows the exact file + line inside tf_pd_predict's package
            raise                      # keep this so data_upload()'s own handler still sees the failure
            
        print("ds_class_id = ", ds_class_id)
        
        try:
            #
            (
                qmax_0,     # Internal
                qmax_1,     # Noise
                qmax_2,     # Shc
                qmax_a      # All
            ) = compute_qmax_by_class( #ai013       # calculate qmax based on ds_class_id or type of signals
                prpd_clusters,                      # list of splitted prpd_ds
                ds_class_id,                        # lst of class id
                top_pct=0.1                         # default top 20% of peak is used to calculate the qmax
                )
                
        except Exception as e:
            print("e-> compute_qmax_by_class()")
            traceback.print_exc()      # shows the exact file + line inside tf_pd_predict's package
            raise                      # keep this so data_upload()'s own handler still sees the failure
        
        alarm = 'grey'          # alarm default is 'grey'
        if qmax_0 > 0.0:
            alarm = 'amber'     # if qmax_0 has value, set alarm to 'amber'
        if qmax_2 > 0.0:
            alarm=alarm+'+Shc'  # if qmax_2 has value, add '+Shc' into alarm

        # predict_string = ''.join(predict_str)
        predict_string=f"{alarm}: Qmax_a={qmax_a}; Internal={qmax_0}; Noise={qmax_1}; Shc={qmax_2}"

        return (
            prpd_ds_array,      # list of prpd_ds[]
            num_clusters,       # number of clusters
            ds_class_id,        # list of class id
            ci,               	# cluster index or cluster id (from second splitting)
            ci_closest,       	# [cluster_id, closest_waveform_index] per cluster (shape: n_clusters, 2): np.ndarray 
            qmax_0,             # Internal
            qmax_1,             # Noise
            qmax_2,             # Shc
            qmax_a,             # All
            predict_string,     # string used to construct the MQTT message
            waveform_ra  		# retern the latest waveform[] for calculating the 'centroid'
        )
    except Exception as e:
        # Re-raise with a function identifier, keeping the original error
        raise RuntimeError(
            f"[e-> prpd_ds_from_prpd_waveform() #ai001]:"
            f"{type(e).__name__}: {e}"
        ) from e     

def prpd_img_60x60( #ai009       # convert a normal prpd of shape (n, 2) into a 60x60 image
        prpd: np.ndarray,       # input prpd of shape (n, 2)
        grey_scale: int = 0     # 0: grey [0.0, 1.0]; 1: binary 0.0 or 1.0
        ) -> np.ndarray:
    """
    Convert PRPD data (peak, phase) to a 60x60 PRPD image.

    Parameters
    ----------
    prpd : np.ndarray
        Array of shape (n, 2):
        - prpd[:, 0]: peak amplitude (can be positive or negative)
        - prpd[:, 1]: phase angle in degrees (expected in [0, 360])
    grey_scale : int, default=0
        - 0: normalized intensity image (counts normalized to [0, 1])
        - 1: binary image (1.0 if any point falls in the bin, else 0.0)

    Returns
    -------
    prpd_img : np.ndarray
        Array of shape (60, 60) representing the PRPD image.
    """

    # Always return float image
    prpd_img = np.zeros((60, 60), dtype=float)

    # Basic shape checks
    prpd = np.asarray(prpd)
    if prpd.ndim != 2 or prpd.shape[1] != 2:
        print("prpd.shape = ", prpd.shape)
        raise ValueError("prpd must be a 2D array of shape (n, 2).")

    n = prpd.shape[0]

    # A3: If prpd is empty, return full 0.0 image
    if n == 0:
        return prpd_img

    peaks = prpd[:, 0]
    phases = prpd[:, 1]

    # A1: Phase validation — if any phase is outside [0, 360], return all zeros
    if np.any((phases < 0) | (phases > 360)):
        return prpd_img

    # Wrap 360° to 0° (so that 360 is treated as equivalent to 0)
    phases = np.mod(phases, 360.0)

    # Step 1: peak range
    abs_peak = np.abs(peaks)
    min_abs_peak = np.min(abs_peak)
    max_abs_peak = np.max(abs_peak)

    # A2: If all peaks are identical, special pattern at rows 29 and 30
    if max_abs_peak == min_abs_peak:
        prpd_img[29, :] = 1.0
        prpd_img[30, :] = 1.0
        return prpd_img

    # General case: there is variation in |peak|
    delt_peak = max_abs_peak - min_abs_peak
    row_bin_height = delt_peak / 30.0  # 30 bins per half (positive/negative)

    # Phase bin width (60 columns)
    col_bin_width = 360.0 / 60.0  # = 6 degrees

    # Loop over all points
    for peak, phase in zip(peaks, phases):
        abs_val = abs(peak)

        # Compute row index based on |peak|
        # Map abs_val in [min_abs_peak, max_abs_peak] to 30 bins
        if row_bin_height > 0:
            k = int((abs_val - min_abs_peak) / row_bin_height)
        else:
            k = 0
        if k >= 30:
            k = 29  # clamp due to possible numerical issues

        if peak >= 0:
            # Positive peaks: rows 0..29 (0 is largest, 29 is smallest)
            row = 29 - k
        else:
            # Negative peaks: rows 30..59 (30 is smallest |neg|, 59 is largest |neg|)
            row = 30 + k

        # Compute column index from phase in [0, 360)
        col = int(phase / col_bin_width)
        if col >= 60:
            col = 59  # safety clamp, though mod 360 should prevent this

        # Fill image
        if grey_scale == 0:
            prpd_img[row, col] += 1.0
        else:
            prpd_img[row, col] = 1.0

    # Normalize for grey scale = 0
    if grey_scale == 0:
        max_val = prpd_img.max()
        if max_val > 0.0:
            prpd_img = prpd_img / max_val

    return prpd_img
    
def blur_prpd_img_binary_avg( #ai010 # make image 'blur'; this function is for the binary image; after spreading average will be made
        prpd_img: np.ndarray,       # binary image to be processed
        blur_degree: int = 1        # Spread radius for the second stage.
        ) -> np.ndarray:
    """
    Process a binary PRPD image (0.0 / 1.0) in two stages:
      1) Local density adjustment on 3x3 (or 2x3 at edges) neighborhoods.
      2) One-pass spreading with averaging (like blur_prpd_img_grey_avg),
         using only the locally adjusted image as source (no progressive spreading).

    Rules:
    - Input shape: (60, 60), values in {0.0, 1.0}.
    - Axis 1 (columns) is cyclic (0 adjacent to 59).
    - Rows 0–29 (top half) and 30–59 (bottom half) are independent.
    - Step 1 only adjusts cells whose original value is 1.0.
    - Step 2 spreads values from stronger cells to weaker ones using averaging.

    Parameters
    ----------
    prpd_img : np.ndarray
        Binary PRPD image of shape (60, 60), with values 0.0 or 1.0.
    blur_degree : int, default=1
        Spread radius for the second stage. If < 1, only local-density adjustment
        is performed and returned.

    Returns
    -------
    blurred : np.ndarray
        Smoothed PRPD image of shape (60, 60), values in [0.0, 1.0].
    """
    prpd_img = np.asarray(prpd_img, dtype=float)

    if prpd_img.shape != (60, 60):
        raise ValueError("prpd_img must be a 60x60 array.")

    # ----- Step 1: Local density adjustment -----
    adjusted = np.zeros_like(prpd_img, dtype=float)
    n_rows, n_cols = prpd_img.shape

    for i in range(n_rows):
        for j in range(n_cols):
            center_val = prpd_img[i, j]

            # Only adjust if original value is 1.0
            if center_val != 1.0:
                adjusted[i, j] = 0.0
                continue

            # Determine which half we're in and define 3x3 row limits within that half
            if i <= 29:
                # Top half
                row_start = max(0, i - 1)
                row_end   = min(29, i + 1)
                # Edge rows in this half: 0 and 29
                is_edge_row = (i == 0 or i == 29)
            else:
                # Bottom half
                row_start = max(30, i - 1)
                row_end   = min(59, i + 1)
                # Edge rows in this half: 30 and 59
                is_edge_row = (i == 30 or i == 59)

            ones_count = 0
            cell_count = 0

            # Scan neighborhood (rows within same half, columns cyclic)
            for r in range(row_start, row_end + 1):
                for dc in (-1, 0, 1):
                    c = (j + dc) % n_cols  # cyclic wrap on columns
                    ones_count += (1.0 if prpd_img[r, c] == 1.0 else 0.0)
                    cell_count += 1

            # As per spec:
            # - interior rows: 3x3 neighborhood -> 9 cells
            # - edge rows:      2x3 neighborhood -> 6 cells
            # cell_count will naturally be 9 or 6.
            if cell_count == 0:
                adjusted[i, j] = 0.0
            else:
                adjusted[i, j] = ones_count / float(cell_count)

    # If no spreading requested (or invalid blur_degree), return just the adjusted image
    if blur_degree < 1:
        return adjusted

    # ----- Step 2: One-pass spreading with averaging -----
    original = adjusted
    sum_img = original.copy()
    count_img = np.ones_like(original, dtype=float)

    for i in range(n_rows):
        for j in range(n_cols):
            source_val = original[i, j]
            if source_val <= 0.0:
                continue  # nothing to spread

            # Determine half and row limits within that half for spreading
            if i <= 29:
                row_min = max(0,  i - blur_degree)
                row_max = min(29, i + blur_degree)
            else:
                row_min = max(30, i - blur_degree)
                row_max = min(59, i + blur_degree)

            for r in range(row_min, row_max + 1):
                for dc in range(-blur_degree, blur_degree + 1):
                    c = (j + dc) % n_cols  # cyclic wrap horizontally

                    # Spread only from stronger to weaker pixels (based on original)
                    if original[r, c] < source_val:
                        sum_img[r, c]   += source_val
                        count_img[r, c] += 1.0

    blurred = sum_img / count_img
    blurred = np.clip(blurred, 0.0, 1.0)

    return blurred    
        

def compute_qmax_by_class( #ai013    # calculate qmax based on ds_class_id or type of signals
        prpd_clusters,      # list of splitted prpd_ds, e.g. prpd_clusters =  [array([[-1.636635e-02,  2.273900e+02],...,-1.636635e-02,  5.904000e+01]]),array([[-1.636635e-02,  2.628800e+02],...]),...]
        ds_class_id,        # lst of class id; e.g. ds_class_id =  [1, 1, 2, 1]
        top_pct=0.2         # default top 20% of peak is used to calculate the qmax
        ):
    '''
    prpd_clusters[] -- splitted prpd clusters
    ds_class_id[] -- array of cluster id 
    '''
    #print("001 LHQ_Debug--------------:", "type(prpd_clusters) = ", type(prpd_clusters))
    #print("004 LHQ_Debug--------------:", "type(ds_class_id) = ", type(ds_class_id))
    
    qmax_results = {}   # a dictionary
    #print("002 LHQ_Debug--------------:", "type(qmax_results) = ", type(qmax_results))
    all_combined = []   # a list
    #print("003 LHQ_Debug--------------:", "type(all_combined) = ", type(all_combined))

    # ~ print("prpd_clusters = ", prpd_clusters)
    # ~ print("ds_class_id = ", ds_class_id)

    for class_id in [0, 1, 2]:                              # through all class
        # Step 1: Select prpd[] arrays with this class_id
        selected = [cluster for cluster, cid in zip(prpd_clusters, ds_class_id) if cid == class_id]
        # 'selected' is a list of all clusters whose class ID equals the current 'class_id'
        
        # selected = [prpd_clusters[i] for i in range(len(ds_class_id)) if ds_class_id[i] == class_id]
        # 'selected' is a list of all elements from 'prpd_clusters' 
        # whose corresponding 'ds_class_id' equals the current 'class_id'
        
        if not selected:
            qmax_results[class_id] = 0.0 # None
            continue

        # Step 2: Combine vertically
        combined = np.vstack(selected)  # 'numpy.ndarray', shape (N, 2)
        #print("005 LHQ_Debug--------------:", "type(combined) = ", type(combined))
        all_combined.append(combined)   # 'list', append 'combined' to 'all_combined'
        #print("006 LHQ_Debug--------------:", "type(all_combined) = ", type(all_combined))

        # Step 3: First column values
        values = combined[:, 0]     # 'numpy.ndarray', shape (n,)
        values_abs = np.abs(values)
        #print("007 LHQ_Debug--------------:", "type(values) = ", type(values), "values.shape = ", values.shape)

        # Step 4: Top 20%
        values_sorted = np.sort(values_abs)[::-1] # [::-1] reverses it --> descending order
        top_20_count = max(1, int(len(values_sorted) * top_pct)) # 'int'
        #print("008 LHQ_Debug--------------:", "type(top_20_count) = ", type(top_20_count))
        top_20 = values_sorted[:top_20_count]       # 'numpy.ndarray'
        #print("009 LHQ_Debug--------------:", "type(top_20) = ", type(top_20))
        # Step 5: Average
        qmax_results[class_id] = round(np.mean(top_20) * 1000.0, 1) # store class_id:qmax paire in dictionary, one decimal place
    
    # print("010 LHQ_Debug--------------:", "qmax_results[class_id] = ", qmax_results)
    
    # Compute qmax_a from all combined
    if all_combined:
        total_combined = np.vstack(all_combined)
        values = total_combined[:, 0]
        values_abs = np.abs(values)
        values_sorted = np.sort(values_abs)[::-1]
        top_20_count = max(1, int(len(values_sorted) * top_pct))
        top_20 = values_sorted[:top_20_count]
        qmax_a = round(np.mean(top_20) * 1000.0, 1)
    else:
        qmax_a = 0.0 # None

    #print(f"Qmax_0={qmax_results.get(0)}, Qmax_1={qmax_results.get(1)}, Qmax_2={qmax_results.get(0)}, Qmax_a={qmax_a}")
    
    return (
        qmax_results.get(0), # Internal
        qmax_results.get(1), # Noise
        qmax_results.get(2), # Shc
        qmax_a               # All
    )

def sensor_ai_cluster_json_save( #ai015
                        path=f"/{home_user}/workspace64/pd_prediction_pkg/sensor-ai-cluster.json",    # [path = os.path.join(script_dir, filename = "sensor-ai-cluster.json")]: where to save 'sensor-ai-cluster.json'
                        alrm="amber",               # [alarm="amber",]: situational string, 'grey', 'grey+Shc', 'amber', or 'amber+Shc'
                        optimal_cluster=4,          # [optimal_cluster=4,]: finally used number of clusters   
                        cluster_index=None,         # [cluster_index=None,]: 'numpy.ndarray' shape =  (n,); ci of initial waveform[]
                        centroid=None,              # centroid of waveform_data[]; #lhq_20251010
                        default_index=None,         # [default_index=None,]: dictionary: e.g. {"0": 1416, "1": 917, "2": 211}; closest waveforms
                        pd_type=None,               # [pd_type=None,]: dictionary: e.g. {"0": "Internal", "1": "Noise", "2": "Noise"}; PD types of clusters
                        pd_qmax_be=2.55,            # [pd_qmax_be=2.55,]: pd_qmax (qmax_0) of all "Internal" clusters     
                        stats="ok",                 # [stats="ok",]: following the previous data format, meaning is not clear
                        pd_be=True,                 # [pd_be=True,]: (bool), d_be = True if qmax_0 > 0.0 else False
                        signal_qmax_be=2.24,        # [signal_qmax_be=2.24,]: signal_qmax of all clusters
                        qmax=2.57,                  # [qmax=2.57,]: qmax (qmax_1) of all "Noise" clusters
                        RepRate=50.0,               #lhq_20251009, 'RepRate' for Back-end panel 
                        version="tf60x60"        # [version="tf20250928"]: the date of TF model
                        ):
    # Save clustering result and metadata into a structured JSON file.
    
    if cluster_index is None or default_index is None or pd_type is None:
        raise ValueError("label, default_index, and pd_type must be provided.")

    # Convert numpy array to list for JSON serialization
    cluster_index_list = cluster_index.tolist() if isinstance(cluster_index, np.ndarray) else list(cluster_index)
    centroid_list = centroid.tolist() if isinstance(centroid, np.ndarray) else list(centroid)   #lhq_20251010

    # Prepare the dictionary to write
    data = {
        "alarm": alrm,                          # [alarm="amber",]: situational string, 'grey', 'grey+Shc', 'amber', or 'amber+Shc'
        "optimal cluster": optimal_cluster,     # [optimal_cluster=4,]: finally used number of clusters   
        "label": cluster_index_list,            # 'cluster_index' of function prameter has been converted into 'cluster_indec_list'; [cluster_index=None,]: 'numpy.ndarray' shape =  (n,); ci of initial waveform[];
        "centroid": centroid_list,              # list of centroid of waveform_data[]; #lhq_20251010
        "default_index": default_index,         # [default_index=None,]: dictionary: e.g. {"0": 1416, "1": 917, "2": 211}; closest waveforms
        "pd_type": pd_type,                     # [pd_type=None,]: dictionary: e.g. {"0": "Internal", "1": "Noise", "2": "Noise"}; PD types of clusters                  
        "pd_qmax_be": pd_qmax_be,               # [pd_qmax_be=2.55,]: pd_qmax (qmax_0) of all "Internal" clusters  
        "status": stats,                        # [stats="ok",]: following the previous data format, meaning is not clear
        "pd_be": pd_be,                         # [pd_be=True,]: (bool), d_be = True if qmax_0 > 0.0 else False
        "signal_qmax_be": signal_qmax_be,       # [signal_qmax_be=2.24,]: signal_qmax (qmax_a) of all clusters
        "qmax": qmax,                           # [qmax=2.57,]: qmax (qmax_1) of all "Noise" clusters
        "RepRate": RepRate,                     #lhq_20251009, 'RepRate' for Back-end panel 
        "version": version                      # [version="tf20250928"]: the date of TF model
    }

    # Save to JSON file
    try:
        with open(path, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"JSON file successfully saved to: {path}")
    except Exception as e:
        print(f"Failed to save JSON file: {e} E16_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E16")

def tf_pd_predict( #ai000           # This function is for PD prediction and 'return predict_string+"; "+version'
        prpd_data:np.array,         # input prpd[], shape (n,2)
        waveform_data:np.array,     # input waveform[]
        class_labels,               # class_labels=['Internal', 'Noise', 'Shc'] 
        file_basepath,              # file_basepath should be basepath without '.csv' to form file_path: for saving splitted prpd_rs and waveform_data; "/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER"            
        n_of_c=4,                   # Number of clusters. If 0, determine optimal number via silhouette analysis: int
        n_max=8,                    # Maximum clusters to consider when determining optimal cluster count: int
        trigger_pct = 60.0,         # percentage used in resample_for_prpd(...percent_trigger_level...) to determine trigger level in resampline (10.0,99.0)
        time_features=True,         # Whether to include time-domain features in hybrid_waveform_clustering(): bool
        freq_weight=0.5,            # Weight for frequency-domain features (0.0-1.0) in hybrid_waveform_clustering(): float
        debugging=True,             # If splitted prpd[], (2,n) & waveform[] should be saved and prpd_ds[], (32x32) should be ploted and displayed;  
        t_daq=40.0                  # lhq_20251009, t_daq is the real daq time (4 times) used to calculate the "RepRate" of panel 
        ):                          # file_basepath="/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ"; filepath: "/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ_3_prpd.csv"
    
    # ~ # Start of calculation of centroid[]
    # ~ #lhq_20251010
    # ~ Fs = 250e6                      # 250 MSPS
    # ~ Ts = 1.0 / Fs
    # ~ waveform_data = np.asarray(waveform_data)          # shape (n, m)
    # ~ n, m = waveform_data.shape

    # ~ # Positive-frequency FFT (includes DC and Nyquist); work on power spectrum
    # ~ spec = np.fft.rfft(waveform_data, axis=1)
    # ~ power = np.abs(spec)**2

    # ~ # Remove DC (bin 0)
    # ~ power[:, 0] = 0.0

    # ~ # Frequency axis in Hz for rFFT bins
    # ~ freqs = np.fft.rfftfreq(m, d=Ts)                  # shape (m//2+1,)

    # ~ # Power-weighted centroid per waveform
    # ~ num = (power * freqs).sum(axis=1)
    # ~ den = power.sum(axis=1)
    # ~ centroid_hz = np.divide(num, den, out=np.zeros_like(num), where=den > 0)

    # ~ # Convert to MHz with 2 decimals; final shape (n,)
    # ~ centroid = np.round(centroid_hz / 1e6, 2)         # MHz
    # ~ # End of calculation of centroid[]
    
    try:
        #
        (
            prpd_ds_array,      # list of prpd_ds[], blured 60x60 image of clustered prpd[]
            num_c,              # number of clusters
            ds_class_id,        # list of class id
            ci,                 # cluster index or cluster id (ci_2[] in prpd_ds_from_prpd_waveform()
            ci_closest,         # [cluster_id, closest_waveform_index] per cluster (shape: n_clusters, 2): np.ndarray 
            qmax_0,             # Internal
            qmax_1,             # Noise
            qmax_2,             # Shc
            qmax_a,             # All
            predict_string,     # string used to construct the MQTT message
            waveform_overall_2  # use the latest waveform[] for calculating the 'centroid'
        ) = prpd_ds_from_prpd_waveform( #ai001  # generate prpd_ds array (prpd_ds as input to TF model)
            prpd_data,                          # input prpd_data[]
            waveform_data,                      # input waveform_data[]
            class_labels,                       # class_labels=['Internal', 'Noise', 'Shc']
            file_basepath,                      # file_basepath should be basepath without '.csv' to form file_path: for saving slipped prpd_rs and waveform_data; "/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER"
            n_of_c=n_of_c,                      # Number of clusters. If 0, determine optimal number via silhouette analysis: int
            n_max=n_max,                        # Maximum clusters to consider when determining optimal cluster count: int
            trigger_pct = trigger_pct,          # percentage used in resample_for_prpd(...percent_trigger_level...) to determine trigger level in resampline (10.0,99.0)
            time_features=time_features,        # Whether to include time-domain features in hybrid_waveform_clustering(): bool
            freq_weight=freq_weight,            # Weight for frequency-domain features (0.0-1.0) in hybrid_waveform_clustering(): float
            debugging=debugging                 # If splitted prpd[], (2,n) & waveform[] should be saved and prpd_ds[], (32x32) should be ploted and displayed; 
        )                                       # file_basepath="/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ"; filepath: "/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ_3_prpd.csv"
    except Exception as e:
        print("e-> prpd_ds_from_prpd_waveform() #ai001")
        traceback.print_exc()      # shows the exact file + line inside tf_pd_predict's package
        raise                      # keep this so data_upload()'s own handler still sees the failure

    print("017 LHQ_Debug--------------:", " ds_class_id = ", ds_class_id)
    print("018 LHQ_Debug--------------:", " ci_closest = ", ci_closest)

    # Start of calculation of centroid[]
    #lhq_20251010
    Fs = 250e6          # 250 MSPS
    Ts = 1.0 / Fs       # 4 ns
    # ~ waveform_data = np.asarray(waveform_data)          # shape (n, m)
    
    n, m = waveform_overall_2.shape

    # Positive-frequency FFT (includes DC and Nyquist); work on power spectrum
    spec = np.fft.rfft(waveform_overall_2, axis=1)
    power = np.abs(spec)**2

    # Remove DC (bin 0)
    power[:, 0] = 0.0

    # Frequency axis in Hz for rFFT bins
    freqs = np.fft.rfftfreq(m, d=Ts)                  # shape (m//2+1,)

    # Power-weighted centroid per waveform
    num = (power * freqs).sum(axis=1)
    den = power.sum(axis=1)
    centroid_hz = np.divide(num, den, out=np.zeros_like(num), where=den > 0)

    # Convert to MHz with 2 decimals; final shape (n,)
    centroid = np.round(centroid_hz / 1e6, 2)         # MHz
    # End of calculation of centroid[]
    
    global version
    
    alarm = 'amber' if qmax_0 > 0.0 else 'grey' # if 'Internal' is in predict_string
    
    pd_be = True if qmax_0 > 0.0 else False
    
    pd_type={} # pd_type is a dictionary
    for i in range(num_c): # i is cluster index
        pd_type[f"{i}"]=class_labels[ds_class_id[i]] # find pd_type through looking up class_labels[] with ds_class_id[]
        
    print("019 LHQ_Debug--------------:", " pd_type = ", pd_type)
    
    default_index = {str(row[0]): int(row[1]) for row in ci_closest} # default_index is a dictionary. default_index == idx_typical
    print("020 LHQ_Debug--------------:", " default_index = ", default_index)
    try:
        #
        (
            new_pd_type,        # new_pd_type in order of  ordering of "Internal", "Noise", and "Shc"
            new_idx_typical,    # new_idx_typical in order of  ordering of "Internal", "Noise", and "Shc"
            new_ci,             # new_ci[] with new cluster index number but the same position index ci[]
            num_of_internal     #lhq_20251009, number of 'Internal' pulses for calculation of "RepRate"
        ) = reindex_cluster( #ai014              # Reorder clusters by class priority and remap indices consistently.
            pd_type,                            # [pd_type: Dict[str, str],]: Initial dictionary pd_type={}
            default_index,                      # [idx_typical: Dict[str, int],]: Initial dictionary idx_typical={}
            ci,                                 # [ci: np.ndarray,]: Initial ci[] (cluster index) 
            class_priority = class_labels       # [class_priority = ("Internal", "Noise", "Shc")]: 
        )
    except Exception as e:
        print("e-> reindex_cluster()")
        traceback.print_exc()      # shows the exact file + line inside tf_pd_predict's package
        raise                      # keep this so data_upload()'s own handler still sees the failure

    # Get the directory where the Python file is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    filename = "sensor-ai-cluster.json"
    # Join to form the full path
    path = os.path.join(script_dir, filename)
    
    RepRate = round(num_of_internal / t_daq, 2) # round(x, 2) limits the value to 2 decimal places.
    
    print("026 LHQ_Debug--------------:", " num_of_internal = ", num_of_internal, ", t_daq = ", t_daq,", RepRate = ", RepRate)
    try:
        #
        sensor_ai_cluster_json_save( #ai015
            path=path,                      # [path = os.path.join(script_dir, filename = "sensor-ai-cluster.json")]: where to save 'sensor-ai-cluster.json'
            alrm=alarm,                     # [alarm="amber",]: situational string, 'grey', 'grey+Shc', 'amber', or 'amber+Shc'
            optimal_cluster=num_c,          # [optimal_cluster=4,]: finally used number of clusters    
            cluster_index=new_ci,           # [cluster_index=None,]: 'numpy.ndarray' shape =  (n,); ci of initial waveform[]
            centroid=centroid,              # centroid of waveform_data[]; #lhq_20251010
            default_index=new_idx_typical,  # [default_index=None,]: dictionary: e.g. {"0": 1416, "1": 917, "2": 211}; closest waveforms
            pd_type=new_pd_type,            # [pd_type=None,]: dictionary: e.g. {"0": "Internal", "1": "Noise", "2": "Noise"}; PD types of clusters
            pd_qmax_be=qmax_0,              # [pd_qmax_be=2.55,]: pd qmax of all "Internal" clusters    
            stats="ok",                     # [stats="ok",]: following the previous data format, meaning is not clear
            pd_be=pd_be,                    # [pd_be=True,]: (bool), pd_be = True if qmax_0 > 0.0 else False
            signal_qmax_be=qmax_a,          # [signal_qmax_be=2.24,]: signal_qmax of all clusters
            qmax=qmax_1,                    # [qmax=2.57,]: qmax of all "Noise" clusters
            RepRate=RepRate,                #lhq_20251009, 'RepRate' for Back-end panel 
            version=version                 # "version": "v20250816"
        )
    except Exception as e:
        print("e-> sensor_ai_cluster_json_save()")
        traceback.print_exc()      # shows the exact file + line inside tf_pd_predict's package
        raise                      # keep this so data_upload()'s own handler still sees the failure

    return predict_string+"; "+version

from typing import Dict, Tuple
#import numpy as np

def reindex_cluster( #ai014                                  # Reorder clusters by class priority and remap indices consistently.
            pd_type: Dict[str, str],                        # [pd_type: Dict[str, str],]: Initial dictionary pd_type={}
            idx_typical: Dict[str, int],                    # [idx_typical: Dict[str, int],]: Initial dictionary idx_typical={}
            ci: np.ndarray,                                 # [ci: np.ndarray,]: Initial ci[] (cluster index) 
            class_priority = ("Internal", "Noise", "Shc")   # [class_priority = ("Internal", "Noise", "Shc")]: 
) -> Tuple[Dict[str, str], Dict[str, int], np.ndarray]:
    """
    Reorder clusters by class priority and remap indices consistently.

    Parameters
    ----------
    pd_type : dict[str, str]
        Keys: "0"..."k-1" (original cluster indices as strings).
        Values: class labels (e.g., "Internal", "Noise", "Shc").
    idx_typical : dict[str, int]
        Keys match `pd_type`. Values: typical waveform index in `waveform`.
    ci : np.ndarray of shape (n,)
        Original cluster assignment per waveform (values in 0..k-1).
    class_priority : tuple[str, ...], optional
        Ordering of classes. Defaults to ("Internal","Noise","Shc").

    Returns
    -------
    new_pd_type : dict[str, str]
        Reordered by class priority; keys reset to "0"..."k-1".
    new_idx_typical : dict[str, int]
        Reordered in lockstep with `new_pd_type`; keys reset to "0"..."k-1".
    new_ci : np.ndarray
        `ci` with cluster indices remapped to new order.
    """
    print("027 LHQ_Debug--------------:", " pd_type: Dict[str, str] = ", pd_type)
    print("028 LHQ_Debug--------------:", " idx_typical: Dict[str, int] = ", idx_typical)
    print("029 LHQ_Debug--------------:", " ci: np.ndarray = ", ci)
    print("030 LHQ_Debug--------------:", " class_priority = ", class_priority)
    
    # --- Find all cluster indices labeled 'Internal' ---
    # pd_type =  {'0': 'Noise', '1': 'Noise', '2': 'Noise', '3': 'Internal'}
    # ci =  [2 0 0 ... 1 3 1]
    internal_clusters = [int(k) for k, v in pd_type.items() if v == 'Internal']
    # --- Count how many elements in ci belong to those clusters ---
    num_of_internal = np.isin(ci, internal_clusters).sum() if internal_clusters else 0  # mask = np.isin(ci, internal_clusters); 
                                                                                        #Returns a Boolean array the same shape as ci.
                                                                                        #Each position is True if the corresponding element of ci is a member of the collection
    
    # --- Basic validation ---
    if set(pd_type.keys()) != set(idx_typical.keys()):
        raise ValueError("pd_type and idx_typical must have identical keys.")
    try:
        old_indices = sorted((int(k) for k in pd_type.keys())) # cluster id should be the key of pd_type={}; old_indices is a 'list'
    except ValueError:
        raise ValueError("All keys in pd_type/idx_typical must be integer-like strings.")
    # print("024 LHQ_Debug--------------:", "type(old_indices) = ", type(old_indices), " old_indices = ", old_indices)
    # ~ old_indices =  [0, 1, 2, 3]
    
    k = len(old_indices) # size of old_indices
    if old_indices != list(range(k)): # old_indices should be a perfect consecutive sequence from 0 to k-1
        raise ValueError("Keys must cover all cluster indices 0..k-1 without gaps.")

    # Priority map: unknown labels go after known ones (stable)
    prio_map = {lbl: i for i, lbl in enumerate(class_priority)} # enumerate(class_priority) pairs each label with its index: [("Internal", 0), ("Noise", 1), ("Shc", 2)]
    # ~ prio_map = {
        # ~ "Internal": 0,
        # ~ "Noise": 1,
        # ~ "Shc": 2
    # ~ }
    default_prio = len(class_priority) # size of class_priority=[]

    # Build a stable list of clusters in original numeric order
    clusters = []
    for old_idx in old_indices:
        key = str(old_idx)
        label = pd_type[key]
        typical = idx_typical[key]
        clusters.append((old_idx, label, typical))
    
    print("025 LHQ_Debug--------------:", " clusters[] ", clusters)
    # ~ clusters[] = [(0, 'Noise',  1195), 
                  # ~ (1, 'Noise',  1176), 
                  # ~ (2, 'Shc',    1249), 
                  # ~ (3, 'Noise',  6)]
    
    # Stable sort by (priority(label), original order)
    clusters.sort(key=lambda x: (prio_map.get(x[1], default_prio), x[0]))

    # Create mapping old_idx -> new_idx
    old_to_new = {old_idx: new_idx for new_idx, (old_idx, _, _) in enumerate(clusters)}

    # Build new dicts with reindexed string keys "0"..."k-1"
    new_pd_type = {str(new_idx): label for new_idx, (_, label, _) in enumerate(clusters)}
    new_idx_typical = {str(new_idx): typical for new_idx, (_, _, typical) in enumerate(clusters)}

    # Remap ci -> new_ci
    map_arr = np.full(k, -1, dtype=int)
    for old_idx, new_idx in old_to_new.items():
        map_arr[old_idx] = new_idx

    new_ci = map_arr[ci]  # vectorized remap

    # Safety check
    if (new_ci < 0).any():
        raise ValueError("Found unmapped indices in ci; input ci may contain out-of-range values.")
    
    return (
            new_pd_type,        # new_pd_type in order of  ordering of "Internal", "Noise", and "Shc"
            new_idx_typical,    # new_idx_typical in order of  ordering of "Internal", "Noise", and "Shc"
            new_ci,             # new_ci[] with new cluster index number but the same position index ci[]
            num_of_internal     #lhq_20251009, number of 'Internal' pulses for calculation of "RepRate"
            )

# Below is for Tensor Flow
#import numpy as np
#import tflite_runtime.interpreter as tflite
try:
    import tflite_runtime.interpreter as tflite
except ModuleNotFoundError:
    import tensorflow.lite as tflite


script_dir = os.path.dirname(os.path.abspath(__file__)) # Get the directory of 'lhq_ai_TF_pkg.py': "/home/pdv64/workspace64/pd_prediction_pkg"
# ~ model_path = os.path.join(script_dir, "prpd_model.tflite") # Construct the full TF model path: "/home/pdv64/workspace64/pd_prediction_pkg/prpd_model.tflite"
model_path = os.path.join(script_dir, "prpd_model(6060)_v2.tflite") # Construct the full TF model path: "/home/pdv64/workspace64/pd_prediction_pkg/prpd_6060_model.tflite"
interpreter = tflite.Interpreter(model_path=model_path)
interpreter.allocate_tensors()

# Get input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# For 60x60
def tf_predict( #ai011
            prpd_ds
            ) -> int:
    """
    Perform inference using the TFLite model for a given 2D prpd_ds array.
    Parameters:
        prpd_ds: A NumPy array or tuple that can be converted to shape (32, 32)
    Returns:
        int: Predicted class ID
    """
    try:
        # Ensure it's a NumPy array and float32
        sample = np.array(prpd_ds, dtype=np.float32)
        sample = sample[np.newaxis, ..., np.newaxis] / 1.1  # Shape (1, 60, 60, 1)

        interpreter.set_tensor(input_details[0]['index'], sample)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])
        predicted_class = int(np.argmax(output))
        return predicted_class

    except Exception as e:
        print(f"❌ Error during inference: {e} E15_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E15")
        return -1

def main(): 
    ####################################################################
    # for debugging
    prpd_path=f"/{home_user}/workspace64/pd_prediction_pkg/TEST_FOLDER/prpd_test.csv"
    waveform_path=f"/{home_user}/workspace64/pd_prediction_pkg/TEST_FOLDER/waveform_test.csv"
    file_basepath=f"/{home_user}/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ_TF_pkg"

    prpd_data, _, _, _, _ = csv_txt_array_read( #ai016
                                file_path=prpd_path, 
                                transpose=False, 
                                left_n=2)   # True: shape (2,n) -> shape (n, 2); False: original shape
    waveform_data, _, _, _, _ = csv_txt_array_read(     #ai016
                                file_path=waveform_path, 
                                transpose=False, 
                                left_n=0)
    
    predict_string = tf_pd_predict( #ai000                  # This function is for PD prediction and 'return predict_string+"; "+version'
                            prpd_data,                      # [prpd_data:np.array,]: input prpd[], shape (n,2)
                            waveform_data,                  # [waveform_data:np.array,]: input waveform[]
                            class_labels,                   # [class_labels,]: class_labels=['Internal', 'Noise', 'Shc'] 
                            file_basepath,                  # [file_basepath,]: file_basepath should be basepath without '.csv' to form file_path: for saving splitted prpd_rs and waveform_data; "/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER"
                            n_of_c=0,                       # [n_of_c=4,]: # Number of clusters. If 0, determine optimal number via silhouette analysis: int
                            n_max=6,                        # [n_max=8,]: # Maximum clusters to consider when determining optimal cluster count: int
                            trigger_pct = resample_level,   # [trigger_pct = 85]: percentage used in resample_for_prpd(...percent_trigger_level...) to determine trigger level in resampline (10.0,99.0)
                            time_features=True,             # [time_features=True,]: Whether to include time-domain features in hybrid_waveform_clustering(): bool
                            freq_weight=0.5,                # [freq_weight=0.5,]: Weight for frequency-domain features (0.0-1.0) in hybrid_waveform_clustering(): float
                            debugging=True,                # [debugging=True]: If splitted prpd[], (2,n) & waveform[] should be saved and prpd_ds[], (32x32) should be ploted and displayed;  
                            t_daq=20.0                      # lhq_20251009, t_daq is the real daq time (4 times) used to calculate the "RepRate" of panel 
                            )                               # file_basepath="/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ"; filepath: "/home/pdv64/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ_3_prpd.csv"

    print("predict_string = ", predict_string)
    

import time
if __name__ == "__main__":
    start = time.time()       # record start time
    main()
    end = time.time()         # record end time
    print(f"Time taken: {end - start:.3f} seconds")
