#!/usr/bin/env python3
"""Interactive Educational App: 9-Step fMRI Preprocessing Pipeline.

Launch:  streamlit run edu_app/edu_app.py --server.port 8520
"""
from __future__ import annotations
import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib import cm
import pathlib

_APP_DIR = pathlib.Path(__file__).resolve().parent
_REPO_DIR = _APP_DIR.parent

# ══════════════════════════════════════════════════════════════════════════════
# Page config
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="fMRI pipeline education", page_icon="🧠", layout="wide")

STEPS = [
    "Overview",
    "1 · Motion correction",
    "2 · Slice-timing correction",
    "3 · Distortion correction",
    "4 · Spatial normalisation",
    "5 · Spatial smoothing",
    "6 · Temporal filtering",
    "7 · Nuisance regression",
    "8 · Parcellation",
    "9 · Connectivity metric",
]

# ══════════════════════════════════════════════════════════════════════════════
# Sidebar navigation — styled buttons
# ══════════════════════════════════════════════════════════════════════════════
STEP_ICONS = ["🏠", "🔄", "⏱️", "🧲", "🧠", "🌊", "📊", "🧹", "🗺️", "🔗"]

# Initialise current step in session state
if "current_step" not in st.session_state:
    st.session_state.current_step = "Overview"

with st.sidebar:
    st.title("🧠 Pipeline steps")
    st.markdown("""
    <style>
    div[data-testid="stSidebar"] .stButton > button {
        width: 100%;
        text-align: left;
        padding: 8px 14px;
        margin: 2px 0;
        border-radius: 8px;
        border: 1px solid transparent;
        font-size: 0.92em;
        font-weight: 500;
        transition: all 0.15s;
    }
    div[data-testid="stSidebar"] .stButton > button:hover {
        border-color: #2980B9;
        background: #EBF5FB;
    }
    </style>
    """, unsafe_allow_html=True)

    for i, s in enumerate(STEPS):
        icon = STEP_ICONS[i]
        is_active = st.session_state.current_step == s
        label = f"{icon}  {s}"
        if is_active:
            label = f"▸ {icon}  **{s}**"
        if st.button(label, key=f"nav_{i}", type="primary" if is_active else "secondary"):
            st.session_state.current_step = s
            st.rerun()

    idx = STEPS.index(st.session_state.current_step)
    st.progress(idx / max(len(STEPS) - 1, 1), text=f"Step {idx}/{len(STEPS)-1}")
    st.divider()
    st.caption("An interactive guide to every preprocessing step from raw BOLD to FC matrix.")

step = st.session_state.current_step
idx = STEPS.index(step)

# Helper: prev / next buttons
def nav_buttons():
    c1, c2 = st.columns(2)
    with c1:
        if idx > 0:
            if st.button(f"← {STEPS[idx-1]}", key="nav_prev"):
                st.session_state.current_step = STEPS[idx-1]
                st.rerun()
    with c2:
        if idx < len(STEPS) - 1:
            if st.button(f"{STEPS[idx+1]} →", key="nav_next"):
                st.session_state.current_step = STEPS[idx+1]
                st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if step == "Overview":
    st.title("🧠 The fMRI preprocessing pipeline")
    st.markdown("""
    Raw fMRI data is **noisy, distorted, and misaligned**. Before we can study brain
    connectivity we need to clean it up through a series of preprocessing steps.

    This app walks you through each of the **9 steps** interactively, with
    visualisations you can play with to build intution about what each step does and why.
    """)

    # ── Pipeline flow diagram ─────────────────────────────────────────────
    fig_ov, ax_ov = plt.subplots(figsize=(14, 3.5))
    ax_ov.set_xlim(-0.5, 9.5)
    ax_ov.set_ylim(-0.8, 1.2)
    ax_ov.axis("off")

    ov_icons = ["🔄", "⏱️", "🧲", "🧠", "🌊", "📊", "🧹", "🗺️", "🔗"]
    ov_labels = ["Motion\ncorrection", "Slice-timing\ncorrection", "Distortion\ncorrection",
                 "Spatial\nnormal.", "Spatial\nsmoothing", "Temporal\nfiltering",
                 "Nuisance\nregression", "Parcellation", "Connectivity\nmetric"]
    ov_colors = ["#E74C3C", "#E67E22", "#F1C40F", "#2ECC71", "#1ABC9C",
                 "#3498DB", "#9B59B6", "#E91E63", "#795548"]

    for i in range(9):
        # Box
        rect = mpatches.FancyBboxPatch((i - 0.4, -0.35), 0.8, 1.1,
                                        boxstyle="round,pad=0.1",
                                        facecolor=ov_colors[i], edgecolor="white",
                                        linewidth=2, alpha=0.85)
        ax_ov.add_patch(rect)
        ax_ov.text(i, 0.45, f"{i+1}", ha="center", va="center",
                   fontsize=14, fontweight="bold", color="white")
        ax_ov.text(i, 0.05, ov_labels[i], ha="center", va="center",
                   fontsize=7, color="white", fontweight="bold")
        # Arrow between boxes
        if i < 8:
            ax_ov.annotate("", xy=(i + 0.55, 0.2), xytext=(i + 0.45, 0.2),
                           arrowprops=dict(arrowstyle="-|>", color="#555", lw=2))

    # Start/end labels
    ax_ov.text(-0.45, -0.65, "Raw BOLD", fontsize=9, color="#888", fontstyle="italic", ha="left")
    ax_ov.text(8.45, -0.65, "FC Matrix", fontsize=9, color="#888", fontstyle="italic", ha="right")

    fig_ov.tight_layout()
    st.pyplot(fig_ov)
    plt.close(fig_ov)

    st.subheader("The pipeline at a glance")
    step_info = [
        ("🔄", "Motion correction", "Align all volumes to a reference, the subject moved their head"),
        ("⏱️", "Slice-timing correction", "Correct for slices being acquired at different times"),
        ("🧲", "Distortion correction", "Fix geometric warping from magnetic field non-uniformity"),
        ("🧠", "Spatial normalisation", "Warp each subject's brain into a common template space"),
        ("🌊", "Spatial smoothing", "Blur slightly to boost signal-to-noise ratio"),
        ("📊", "Temporal filtering", "Remove slow drifts and high-freq noise from the time series"),
        ("🧹", "Nuisance regression", "Remove motion, white matter, and CSF confounds"),
        ("🗺️", "Parcellation", "Average voxel signals within atlas regions"),
        ("🔗", "Connectivity metric", "Compute correlations between all region pairs to get FC matrix"),
    ]
    cols = st.columns(3)
    for i, (icon, name, desc) in enumerate(step_info):
        with cols[i % 3]:
            if st.button(
                f"{icon} Step {i+1}: {name}",
                key=f"card_{i}",
                use_container_width=True,
                help=desc,
            ):
                st.session_state.current_step = STEPS[i + 1]
                st.rerun()
            st.caption(desc)

    st.info("👈 Use the sidebar or click any step above to navigate.")
    nav_buttons()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — MOTION CORRECTION
# ══════════════════════════════════════════════════════════════════════════════
elif step == "1 · Motion correction":
    st.title("🔄 Step 1: Motion correction")
    st.markdown("""
    **The problem:** During a ~10-minute scan the subject moves their head, even small
    movements of 1-2 mm shift brain structures across voxels, corrupting the time series.

    **The fix:** Pick one volume as a *reference*, then rigidly align every other volume
    to it (6 degrees of freedom: 3 translations + 3 rotations). This is what **MCFLIRT** does.
    """)

    # ── Load real brain slice (pre-extracted 96×96 .npy, <40 KB) ──────────
    @st.cache_data
    def _load_brain_slice():
        return np.load(str(_APP_DIR / "brain_slice_ref.npy"))

    brain_ref = _load_brain_slice()
    n = brain_ref.shape[0]

    # ── Rigid-body helpers ─────────────────────────────────────────────────
    from scipy.ndimage import affine_transform as _affine

    def _rigid2d(image, tx_mm, ty_mm, rot_deg):
        """Apply 2D rigid-body transform (rotate about centre, then translate)."""
        theta = np.radians(rot_deg)
        c, s = np.cos(theta), np.sin(theta)
        rot_mat = np.array([[c, -s], [s, c]])
        centre = np.array([n / 2, n / 2])
        px_per_mm = n / 10.0        # slider range ±5 mm → ±half-image
        offset_px = np.array([ty_mm * px_per_mm, tx_mm * px_per_mm])
        new_centre = rot_mat @ centre + offset_px
        aff_offset = centre - new_centre
        return _affine(image, rot_mat, offset=aff_offset, order=1)

    def _cost(ref, img, method):
        """Compute registration cost (lower = worse alignment for normcorr/MI)."""
        mask = ref > 0.05
        a, b = ref[mask], img[mask]
        if method == "normcorr":
            return 1.0 - np.corrcoef(a, b)[0, 1]
        elif method == "mutualinfo":
            h, _, _ = np.histogram2d(a.ravel(), b.ravel(), bins=30)
            h = h / (h.sum() + 1e-12)
            hx = h.sum(axis=1); hy = h.sum(axis=0)
            hx = hx[hx > 0]; hy = hy[hy > 0]; hxy = h[h > 0]
            mi = -np.sum(hxy * np.log(hxy)) + np.sum(hx * np.log(hx)) + np.sum(hy * np.log(hy))
            return -mi   # minimise negative MI
        else:
            return np.mean((a - b) ** 2)

    # ── Controls ───────────────────────────────────────────────────────────
    st.subheader("🎮 Interactive: move the brain, watch MCFLIRT correct it")
    st.caption("*Real brain slice, sub-01187, resting-state BOLD, axial z = 32, volume 0*")

    c1, c2 = st.columns([1, 1])
    with c1:
        tx = st.slider("Translation X (mm)", -5.0, 5.0, 0.0, 0.1, key="mc_tx")
        ty = st.slider("Translation Y (mm)", -5.0, 5.0, 0.0, 0.1, key="mc_ty")
        rot = st.slider("Rotation (degrees)", -10.0, 10.0, 0.0, 0.2, key="mc_rot")
    with c2:
        cost_fn = st.selectbox(
            "Cost function",
            ["normcorr", "mutualinfo", "leastsquares"],
            key="mc_cost",
        )
        st.markdown("")
        has_motion = not (tx == 0 and ty == 0 and rot == 0)
        run_btn = st.button(
            "🔍 Run MCFLIRT registration",
            key="mc_run",
            type="primary",
            disabled=not has_motion,
        )

    # Apply user-chosen misalignment
    brain_moved = _rigid2d(brain_ref, tx, ty, rot) if has_motion else brain_ref.copy()

    # ── Run the real optimiser ─────────────────────────────────────────────
    reg_key = f"reg_{tx:.1f}_{ty:.1f}_{rot:.1f}_{cost_fn}"

    if run_btn and has_motion:
        from scipy.optimize import minimize

        history = []
        # Record starting point (no correction applied yet)
        c0 = _cost(brain_ref, brain_moved, cost_fn)
        history.append({"p": [0.0, 0.0, 0.0], "c": float(c0)})

        def _objective(params):
            corrected = _rigid2d(brain_moved, params[0], params[1], params[2])
            return _cost(brain_ref, corrected, cost_fn)

        def _callback(params):
            corrected = _rigid2d(brain_moved, params[0], params[1], params[2])
            c = _cost(brain_ref, corrected, cost_fn)
            history.append({"p": list(params.copy()), "c": float(c)})

        result = minimize(
            _objective,
            x0=[0.0, 0.0, 0.0],
            method="Powell",
            callback=_callback,
            options={"maxiter": 60, "ftol": 1e-12},
        )
        # Append final solution
        history.append({"p": list(result.x), "c": float(result.fun)})
        st.session_state[reg_key] = history

    # ── Top panel: Reference / Moved / Difference ──────────────────────────
    c_before = _cost(brain_ref, brain_moved, cost_fn) if has_motion else 0.0
    fig_top, axes_top = plt.subplots(1, 3, figsize=(14, 4.5))

    axes_top[0].imshow(brain_ref.T, cmap="gray", origin="lower", vmin=0, vmax=1)
    axes_top[0].set_title("Reference volume (vol 0)", fontsize=11,
                          fontweight="bold", color="#27AE60")
    axes_top[0].axis("off")

    axes_top[1].imshow(brain_moved.T, cmap="gray", origin="lower", vmin=0, vmax=1)
    axes_top[1].set_title(
        f"Moved volume  tx={tx}  ty={ty}  rot={rot}°",
        fontsize=11, fontweight="bold", color="#E74C3C",
    )
    axes_top[1].axis("off")

    diff_before = np.abs(brain_ref - brain_moved)
    axes_top[2].imshow(diff_before.T, cmap="hot", origin="lower", vmin=0, vmax=0.3)
    axes_top[2].set_title(f"Difference  |  cost = {c_before:.6f}", fontsize=11,
                          fontweight="bold", color="#444")
    axes_top[2].axis("off")
    fig_top.tight_layout()
    st.pyplot(fig_top)
    plt.close(fig_top)

    # ── Convergence viewer ─────────────────────────────────────────────────
    if reg_key in st.session_state:
        history = st.session_state[reg_key]
        n_iters = len(history) - 1

        st.subheader("📉 Registration convergence")
        st.caption(
            f"The optimiser (Powell, like MCFLIRT) ran for **{n_iters}** iterations, "
            "adjusting tx, ty, rot at each step to minimise the cost function."
        )

        iter_idx = st.slider("Iteration", 0, n_iters, n_iters, key="mc_iter")
        p = history[iter_idx]["p"]
        corrected = _rigid2d(brain_moved, p[0], p[1], p[2])

        col_a, col_b = st.columns([2, 1])

        with col_a:
            fig_conv, ax_conv = plt.subplots(1, 3, figsize=(14, 4.5))
            ax_conv[0].imshow(brain_ref.T, cmap="gray", origin="lower", vmin=0, vmax=1)
            ax_conv[0].set_title("Reference", fontsize=11, fontweight="bold",
                                 color="#27AE60")
            ax_conv[0].axis("off")

            it_label = ("Start" if iter_idx == 0
                        else f"Iter {iter_idx}" if iter_idx < n_iters
                        else "Final")
            ax_conv[1].imshow(corrected.T, cmap="gray", origin="lower", vmin=0, vmax=1)
            ax_conv[1].set_title(f"Corrected ({it_label})", fontsize=11,
                                 fontweight="bold", color="#2980B9")
            ax_conv[1].axis("off")

            diff_iter = np.abs(brain_ref - corrected)
            ax_conv[2].imshow(diff_iter.T, cmap="hot", origin="lower", vmin=0, vmax=0.3)
            ax_conv[2].set_title(
                f"Difference  |  cost = {history[iter_idx]['c']:.6f}",
                fontsize=11, fontweight="bold",
            )
            ax_conv[2].axis("off")
            fig_conv.tight_layout()
            st.pyplot(fig_conv)
            plt.close(fig_conv)

        with col_b:
            # Cost-function trace
            costs = [h["c"] for h in history]
            fig_cost, ax_c = plt.subplots(figsize=(5, 3))
            ax_c.plot(costs, "o-", markersize=3, color="#2980B9", linewidth=1.5)
            ax_c.axvline(iter_idx, color="#E74C3C", ls="--", alpha=0.8)
            ax_c.scatter([iter_idx], [costs[iter_idx]], color="#E74C3C", s=80,
                         zorder=5)
            ax_c.set_xlabel("Iteration")
            ax_c.set_ylabel("Cost")
            ax_c.set_title("Cost function", fontsize=11, fontweight="bold")
            ax_c.grid(alpha=0.3)
            fig_cost.tight_layout()
            st.pyplot(fig_cost)
            plt.close(fig_cost)

            # Parameter convergence table
            st.markdown("**Parameters at this iteration:**")
            st.markdown(
                f"| Param | True motion | Estimated correction |\n"
                f"|-------|-------------|----------------------|\n"
                f"| tx    | {tx:+.1f} mm   | {p[0]:+.3f} mm |\n"
                f"| ty    | {ty:+.1f} mm   | {p[1]:+.3f} mm |\n"
                f"| rot   | {rot:+.1f}°    | {p[2]:+.3f}° |"
            )

            if iter_idx == n_iters:
                pct = (1 - costs[-1] / max(costs[0], 1e-12)) * 100
                st.success(
                    f"✅ Cost reduced by {pct:.1f}%\n\n"
                    f"From {costs[0]:.6f} → {costs[-1]:.6f}"
                )

    elif has_motion:
        st.info(
            "👆 Click **Run MCFLIRT registration** to watch the optimiser "
            "iteratively correct the misalignment."
        )

    # ── Real motion parameters ─────────────────────────────────────────────
    st.subheader("📈 Real motion parameters (sub-01187, ses-03)")
    par_file = str(_REPO_DIR / "results/sub-01187/ses-03/fsl_default/bold_mc.par")
    try:
        mc = np.loadtxt(par_file)
        fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 4), sharex=True)
        t = np.arange(mc.shape[0])
        for i, lab in enumerate(["Rx", "Ry", "Rz"]):
            ax1.plot(t, np.degrees(mc[:, i]), label=lab, linewidth=0.9)
        ax1.set_ylabel("Rotation (deg)")
        ax1.legend(fontsize=8, loc="upper right")
        ax1.grid(alpha=0.3)
        ax1.set_title("Real head motion during a 10-minute scan", fontsize=11)
        for i, lab in enumerate(["Tx", "Ty", "Tz"]):
            ax2.plot(t, mc[:, i + 3], label=lab, linewidth=0.9)
        ax2.set_ylabel("Translation (mm)")
        ax2.set_xlabel("Volume (TR)")
        ax2.legend(fontsize=8, loc="upper right")
        ax2.grid(alpha=0.3)
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

        # FD
        diff_mc = np.diff(mc, axis=0)
        fd = np.abs(diff_mc[:, :3] * 50).sum(axis=1) + np.abs(diff_mc[:, 3:]).sum(axis=1)
        st.metric("Mean framewise displacement", f"{fd.mean():.3f} mm")
        st.caption("FD > 0.5 mm is typically flagged as a motion spike.")
    except FileNotFoundError:
        st.info("Run the FSL pipeline for sub-01187/ses-03 to see real motion data here.")

    with st.expander("📖 Key concepts"):
        st.markdown("""
        - **6 DOF rigid-body**: 3 translations (X, Y, Z) + 3 rotations (pitch, roll, yaw)
        - **Cost function**: measures how well two volumes match. MCFLIRT minimises this iteratively.
          - *normcorr*: normalised correlation (FSL default), robust to intensity differences
          - *mutualinfo*: mutual information, works across contrasts
          - *leastsquares*: sum of squared differences, fast but sensitive to intensity changes
        - **Reference volume**: usually the middle volume (avoids bias toward start or end)
        - **Framewise Displacement (FD)**: summary of volume-to-volume head movement
        - **What it can't fix**: within-volume motion (the head moves *during* a single volume acquisition), thats called spin-history effects
        """)

    with st.expander("📚 Literature review"):
        st.markdown("""
        **Key papers**

        - Jenkinson et al. (2002) introduced MCFLIRT, the FSL motion correction tool that uses a multi-resolution optimisation with normalised correlation. It remains the most widely used MC algorithm. [doi:10.1006/nimg.2002.1132](https://doi.org/10.1006/nimg.2002.1132)
        - Power et al. (2012) showed that even small head movements (~0.2 mm FD) introduce systematic, distance-dependent artefacts in functional connectivity, and proposed framewise displacement as the standard motion summary metric. [doi:10.1016/j.neuroimage.2011.10.018](https://doi.org/10.1016/j.neuroimage.2011.10.018)
        - Friston et al. (1996) first characterised movement-related signal changes in fMRI and proposed including motion parameters as nuisance regressors, the foundation of the 6P/24P models. [doi:10.1002/mrm.1910350312](https://doi.org/10.1002/mrm.1910350312)
        - Oakes et al. (2005) compared five MC tools (AIR, AFNI 3dvolreg, FSL MCFLIRT, SPM, BrainVoyager) and found that the choice of tool and cost function produces measurably different motion estimates and downstream activation maps. [doi:10.1016/j.neuroimage.2005.05.058](https://doi.org/10.1016/j.neuroimage.2005.05.058)
        - Parkes et al. (2018) benchmarked 14 confound-regression pipelines and showed that the interaction between motion correction and denoising strategy is a major source of variability in FC estimates. [doi:10.1016/j.neuroimage.2017.12.073](https://doi.org/10.1016/j.neuroimage.2017.12.073)

        **Dimensions to vary in our analysis**

        | Dimension | Variants | Rationale |
        |---|---|---|
        | Reference volume | mid (default), mean, first | Oakes (2005) showed ref choice affects convergence |
        | Cost function | normcorr, mutualinfo, leastsq | Jenkinson (2002), different tissue contrast handling |
        | Tool | MCFLIRT, SPM Realign, AFNI 3dvolreg | Oakes (2005); cross-ecosystem comparison |
        """)

    nav_buttons()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — SLICE-TIMING CORRECTION
# ══════════════════════════════════════════════════════════════════════════════
elif step == "2 · Slice-timing correction":
    st.title("⏱️ Step 2: Slice-timing correction")
    st.markdown("""
    ### The problem

    A 3D brain volume isn't acquired all at once. The scanner collects one *slice* at a time
    (or a few slices with multiband). Each slice is captured at a slightly different time
    within the TR. If TR = 2 s and you have 64 slices, the last slice is acquired ~2 seconds
    after the first, yet downstream analysis treats the whole volume as if every voxel was
    measured at the same instant.

    This matters because fMRI measures a *time-varying* signal. The BOLD haemodynamic
    response oscillates at roughly 0.01-0.1 Hz (one cycle every 10-100 seconds). If the
    signal changes even slightly within one TR, slices acquired at different times will see
    different values of the same underlying neural event. When you then correlate voxels
    across slices (connectivity analysis) or fit a model across the brain (GLM), those timing
    offsets look like real signal differences.

    ### How much does it matter?

    A useful rule of thumb: compute **TR × f**, where f is the signal frequency of interest.
    This gives the fraction of a full cycle that elapses during one volume acquisition.

    - TR × f ≈ 0.02 (e.g., 2 s × 0.01 Hz): signal barely changes within a TR so STC has little effect
    - TR × f ≈ 0.1 (e.g., 2 s × 0.05 Hz): ~10% of a cycle so there is a modest but real benefit from STC
    - TR × f ≈ 0.3 (e.g., 3 s × 0.1 Hz): ~30% of a cycle so STC is essential

    For **event-related designs**, STC tends to matter more: the BOLD response to a brief
    stimulus has sharper transients (faster on/off ramps), pushing the effective frequency
    content higher. For **resting-state**, the slow fluctuations are more forgiving, but STC
    still improves cross-slice correlations.

    ### The fix

    Interpolate each voxel's time series so that every slice is shifted to a common
    **reference time** (typically mid-TR). This is equivalent to estimating: "what would
    this voxel's value have been if it were sampled at the reference time instead of its
    actual acquisition time?"

    The interpolation is done along the time axis (across volumes), not spatially. Common
    methods include sinc interpolation (FSL's `slicetimer`), cubic spline, or Fourier-based
    phase shifting (SPM). All of them introduce a tiny amount of temporal blurring.
    """)

    st.subheader("🎮 Interactive: slice acquisition timing")

    c1, c2 = st.columns([1, 1])
    with c1:
        tr = st.slider("TR (seconds)", 0.5, 4.0, 2.0, 0.1, key="stc_tr")
        n_slices = st.slider("Number of slices", 8, 96, 64, 4, key="stc_nslices")
        acq_order = st.selectbox("Acquisition order",
                                 ["Interleaved (odd-first)", "Sequential (bottom-up)", "Sequential (top-down)"],
                                 key="stc_order")
    with c2:
        signal_freq = st.slider("Neural signal frequency (Hz)", 0.01, 0.15, 0.05, 0.01, key="stc_freq")
        apply_stc = st.checkbox("Apply STC", value=False, key="stc_apply")
        # Only offer MB factors that evenly divide the slice count (as real scanners do)
        valid_mb = [m for m in range(1, 9) if n_slices % m == 0]
        mb_factor = st.selectbox("Multiband factor", valid_mb, index=0, key="stc_mb",
                                 help="Multiband acquires N slices simultaneously which reduces timing spread. "
                                      "Only factors that evenly divide the slice count are shown.")

    # Compute slice times — all n_slices slices exist, but MB groups share the same time
    n_groups = n_slices // mb_factor  # number of sequential acquisition steps
    slice_dt = tr / n_groups

    # Build acquisition order for groups
    if "Interleaved" in acq_order:
        group_order = list(range(0, n_groups, 2)) + list(range(1, n_groups, 2))
    elif "bottom-up" in acq_order:
        group_order = list(range(n_groups))
    else:
        group_order = list(range(n_groups - 1, -1, -1))

    # Assign times: slices within the same MB group get the same acquisition time
    # MB groups are evenly spaced through the slice stack
    slice_times = np.zeros(n_slices)
    group_times = np.zeros(n_groups)
    for acq_idx, grp in enumerate(group_order):
        group_times[grp] = acq_idx * slice_dt

    for s in range(n_slices):
        grp = s % n_groups  # which group this slice belongs to
        slice_times[s] = group_times[grp]

    ref_time = tr / 2  # Reference = mid-TR

    # Show slice timing diagram
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    # Panel 1: Slice timing bars
    ax = axes[0]
    colours = cm.viridis(slice_times / tr)
    for i in range(min(n_slices, 40)):  # cap display at 40 for readability
        ax.barh(i, slice_times[i], height=0.8, color=colours[i], edgecolor="black", linewidth=0.3)
    ax.axvline(ref_time, color="red", linestyle="--", linewidth=1.5, label=f"Reference (t={ref_time:.2f}s)")
    ax.set_xlabel("Time within TR (seconds)")
    ax.set_ylabel("Slice index")
    ax.set_title("When each slice is acquired", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.set_xlim(0, tr)

    # Panel 2: Signal sampling at different slices
    ax2 = axes[1]
    # Show enough time to see at least one full cycle (period = 1/signal_freq)
    period = 1.0 / signal_freq
    n_trs_shown = max(3, int(np.ceil(period / tr)) + 1)  # enough TRs to cover ≥1 full cycle
    t_end = n_trs_shown * tr
    t_fine = np.linspace(0, t_end, 1000)
    true_signal = np.sin(2 * np.pi * signal_freq * t_fine)
    ax2.plot(t_fine, true_signal, "k-", linewidth=1, alpha=0.4, label="True neural signal")

    # Shade TR windows
    for k in range(n_trs_shown):
        ax2.axvspan(k * tr, (k + 1) * tr, alpha=0.05 if k % 2 == 0 else 0.10,
                    color="gray")

    # Show 5 example slices sampling at different times across all TRs
    example_slices = np.linspace(0, n_slices - 1, 5, dtype=int)
    colours_ex = ["#E74C3C", "#E67E22", "#F1C40F", "#27AE60", "#2980B9"]
    for j, si in enumerate(example_slices):
        t_sample = slice_times[si]
        # Samples at each TR
        t_pts = np.array([t_sample + k * tr for k in range(n_trs_shown)])
        sig_pts = np.sin(2 * np.pi * signal_freq * t_pts)
        ax2.scatter(t_pts, sig_pts, color=colours_ex[j], s=40, zorder=5,
                    label=f"Slice {si} (Δt={t_sample:.3f}s)")
        if apply_stc:
            # Show corrected samples (at reference time)
            t_corr = np.array([ref_time + k * tr for k in range(n_trs_shown)])
            sig_corr = np.sin(2 * np.pi * signal_freq * t_corr)
            ax2.scatter(t_corr, sig_corr,
                        color=colours_ex[j], s=40, zorder=5, marker="x", linewidths=2)

    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylabel("Signal amplitude")
    ax2.set_title(f"Slices sample at different times (period = {period:.1f}s)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=7, loc="upper right")
    ax2.grid(alpha=0.3)

    # Panel 3: Pairwise correlation matrix between slices
    ax3 = axes[2]
    n_disp = min(n_slices, 40)
    # Correlation between slice i and slice j: cos(2*pi*f*(t_i - t_j))
    if apply_stc:
        # After STC all slices are aligned so we get perfect correlation
        corr_matrix = np.ones((n_disp, n_disp))
        title3 = "After STC: all slices aligned"
    else:
        corr_matrix = np.zeros((n_disp, n_disp))
        for i in range(n_disp):
            for j in range(n_disp):
                corr_matrix[i, j] = np.cos(2 * np.pi * signal_freq * (slice_times[i] - slice_times[j]))
        title3 = "Pairwise correlation between slices"
    mean_corr = corr_matrix.mean()
    im = ax3.imshow(corr_matrix, cmap="RdYlGn", vmin=0.5, vmax=1.0,
                    aspect="equal", origin="lower")
    ax3.set_xlabel("Slice index")
    ax3.set_ylabel("Slice index")
    ax3.set_title(f"{title3}\nMean correlation: {mean_corr:.4f}", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax3, label="Correlation", shrink=0.8)

    fig.suptitle(
        f"TR={tr:.1f}s | {n_slices} slices | MB{mb_factor} → {n_groups} timing groups | "
        f"Max timing spread: {slice_times.max() - slice_times.min():.3f}s",
        fontsize=11, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    timing_spread = slice_times.max() - slice_times.min()
    worst_corr = np.cos(2 * np.pi * signal_freq * timing_spread)
    tr_f_ratio = tr * signal_freq

    st.markdown(f"""
    ---
    ### Summary for current settings

    | Metric | Value |
    |--------|-------|
    | Timing spread | {timing_spread:.3f} s |
    | TR × f | {tr_f_ratio:.3f} ({tr_f_ratio*100:.1f}% of a cycle per volume) |
    | Worst-case pairwise correlation | {worst_corr:.4f} |
    | Mean pairwise correlation | {mean_corr:.4f} |
    {"| **After STC** | All pairwise correlations = 1.0 ✅ |" if apply_stc else ""}

    {"" if mb_factor == 1 else f"With MB{mb_factor}, the {n_slices} slices are acquired in {n_groups} groups of {mb_factor}, slices within each group are measured simultaneously, reducing the timing spread from {tr:.1f} s to {timing_spread:.3f} s."}
    """)

    with st.expander("📖 Key concepts"):
        st.markdown("""
        **Acquisition orders**

        - **Sequential (bottom-up / top-down):** Slices acquired in spatial order (0, 1, 2, ...).
          Simple but adjacent slices are acquired close in time, which can cause RF crosstalk, the
          excitation pulse for one slice partially excites its neighbours, reducing signal.
        - **Interleaved (odd-first):** Slices 0, 2, 4, ... then 1, 3, 5, ... Avoids crosstalk
          between adjacent slices by spacing them apart in time. This is the most common order.
          The trade-off: the timing offsets between spatially adjacent slices are now large
          (roughly half a TR), which can create edge artifacts if STC isn't applied.

        **Multiband (simultaneous multi-slice)**

        The scanner excites and reads out N slices at once using specially designed RF pulses.
        The coil array's spatial sensitivity is used to separate the overlapping signals
        (similar to how parallel imaging works in-plane). This reduces the number of sequential
        acquisition steps by a factor of N, shrinking the timing spread proportionally.

        - MB1 (no multiband): timing spread ≈ TR
        - MB4 with 64 slices: 16 time steps , spread ≈ TR × (15/16)
        - MB8 with 64 slices: 8 time steps , spread ≈ TR × (7/8)

        In practice, multiband is usually paired with a shorter TR (since all slices are acquired
        faster, you can start the next volume sooner). A typical 7T protocol might use MB6,
        64 slices, TR = 0.8 s, the timing spread is only ~0.7 s and STC becomes almost unnecessary.

        **Reference time**

        STC shifts every slice's time series to a common reference. Choosing mid-TR minimises
        the maximum interpolation distance (no slice needs to be shifted by more than half a TR).
        Some pipelines let you choose a specific reference slice instead. The choice matters
        if your task model is specified in terms of absolute event onset times, the model needs
        to know which time point corresponds to the reference.

        **Interpolation methods**

        - **Sinc interpolation** (FSL `slicetimer`): Theoretically optimal for bandlimited signals.
          Uses a windowed sinc kernel to shift the time series. Can produce small ringing artifacts.
        - **Fourier phase shifting** (SPM): Applies a phase shift in the frequency domain, which
          is equivalent to a fractional-sample delay. Exact for periodic signals, can wrap edge effects.
        - **Cubic spline**: Smooth, minimal ringing, but slightly less accurate than sinc for
          typical fMRI sampling rates.
        All methods introduce a small amount of temporal smoothing, which is why very short TRs
        (where the timing spread is already small) sometimes skip STC entirely.

        **When to skip STC**

        - **Fast TR (< 1 s):** The timing spread is small enough that the signal barely changes
          within one volume. The interpolation blurring may cost more than the correction gains.
        - **High multiband:** Similar reasoning, if MB6+ compresses the timing spread to < 0.5 s.
        - **After motion correction that includes STC:** Some modern pipelines (e.g., fMRIPrep)
          combine motion correction and STC in a single interpolation step to avoid double blurring.
        - **Resting-state with very slow fluctuations (< 0.02 Hz):** The signal is so slow that
          timing offsets within a TR are negligible.

        **Caveats**

        - STC assumes the signal is smoothly varying in time. If there are sharp spikes
          (motion artifacts, scanner glitches), interpolation can smear them across time points.
          This is why motion correction is typically done *before* or *jointly with* STC.
        - STC does not correct for the fact that different slices experience different T1
          recovery times (this is a separate, usually negligible, effect).
        - Getting the slice timing information wrong (e.g., using sequential order when the
          scanner used interleaved) will make things *worse*, not better. Always verify the
          acquisition order from the DICOM headers or BIDS JSON sidecar.

        **WAND dataset**

        - **3T:** TR = 2.0 s, 64 slices, multiband not documented , timing spread up to ~2 s
        - **7T:** TR = 1.5 s, 96 slices, multiband not documented , timing spread up to ~1.5 s
        """)

    with st.expander("📚 Literature review"):
        st.markdown("""
        **Key papers**

        - Sladky et al. (2011) showed that skipping STC in block designs has minor effects, but for event-related and resting-state analyses the timing offsets between interleaved slices produce measurable artefacts in activation and connectivity maps. [doi:10.1016/j.neuroimage.2011.06.078](https://doi.org/10.1016/j.neuroimage.2011.06.078)
        - Parker et al. (2017) demonstrated that the benefit of STC depends on TR, slice order, and interpolation method, and that STC interacts with motion correction in non-trivial ways (order matters). [doi:10.1016/j.media.2016.08.006](https://doi.org/10.1016/j.media.2016.08.006)
        - Henson et al. (1999) showed that Fourier-based phase shifting (as used in SPM) and sinc interpolation (as used in FSL) give very similar results for typical fMRI sampling rates, but diverge for short TRs where edge effects dominate. [PMID:10600421]
        - Power et al. (2012) noted that STC can interact with motion spikes: interpolating through a spike smears the artefact across time, motivating the "MC before STC" convention. [doi:10.1016/j.neuroimage.2011.10.018](https://doi.org/10.1016/j.neuroimage.2011.10.018)
        - Ugurbil et al. (2013) documented the HCP acquisition protocol with multiband factor 8 and sub-second TR, where the timing spread across slices is so compressed that STC becomes negligible. [doi:10.1016/j.neuroimage.2013.05.012](https://doi.org/10.1016/j.neuroimage.2013.05.012)

        **Dimensions to vary in our analysis**

        | Dimension | Variants | Rationale |
        |---|---|---|
        | Apply STC? | yes (default), skip entirely | Sladky (2011); especially relevant at short TRs |
        | Reference slice | mid (default), first, last | Parker (2017); affects interpolation distance |
        | Order relative to MC | MC then STC (default), STC then MC | Parker (2017); interaction with motion spikes |
        | Interpolation | sinc (FSL), Fourier (SPM), spline, linear | Henson (1999); accuracy vs ringing tradeoff |
        | Tool | FSL slicetimer (default), SPM STC | cross-ecosystem comparison |
        """)

    nav_buttons()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — DISTORTION CORRECTION
# ══════════════════════════════════════════════════════════════════════════════
elif step == "3 · Distortion correction":
    st.title("🧲 Step 3: Susceptibility distortion correction (SDC)")
    st.markdown("""
    The main magnetic field (B₀) isn't perfectly uniform inside the head.
    Near air-tissue boundaries (sinuses, ear canals), local field deviations cause EPI
    voxels to be placed at the **wrong spatial position**, so the brain appears geometrically
    warped.

    To fix this we measure the field non-uniformity (via a fieldmap) and shift each voxel
    back to its correct position. FSL uses **FUGUE** (with a phase-difference fieldmap)
    or **TOPUP** (with blip-reversed EPIs).
    """)

    GYROMAGNETIC_RATIO = 42.577  # MHz/T for hydrogen

    # ── Sidebar-style controls ────────────────────────────────────────────
    st.subheader("🎮 Interactive: magnetic field & spin precession")

    c1, c2 = st.columns([1, 1])
    with c1:
        sdc_grid_size = st.slider("Grid size (N × N atoms)", 3, 8, 5, key="sdc_grid")
        b0 = st.slider("B₀ strength (T)", 0.5, 7.0, 3.0, 0.1, key="sdc_b0")
        distortion = st.slider("ΔB₀ distortion", 0.0, 1.0, 0.0, 0.01, key="sdc_dist")
    with c2:
        pattern = st.selectbox("Distortion pattern",
            ["Sinus (bottom-left hotspot)", "Left-right gradient", "Centre bulge", "Random patches"],
            key="sdc_pattern")
        autoplay_sdc = st.checkbox("▶ Autoplay", value=False, key="sdc_autoplay")
        show_te = st.checkbox("Show TE / Phase-Difference Fieldmap", value=False, key="sdc_show_te")
        if show_te:
            te1 = st.slider("TE₁ (ms)", 0.0, 20.0, 4.9, 0.1, key="sdc_te1")
            te2 = st.slider("TE₂ (ms)", 0.0, 20.0, 7.4, 0.1, key="sdc_te2")

    # Autoplay logic
    if "sdc_auto_t" not in st.session_state:
        st.session_state.sdc_auto_t = 0.0
    if autoplay_sdc:
        st.session_state.sdc_auto_t += 0.15
        if st.session_state.sdc_auto_t > 20.0:
            st.session_state.sdc_auto_t = 0.0
        time_ms = st.session_state.sdc_auto_t
    else:
        time_ms = st.slider("Time (ms)", 0.0, 20.0, 0.0, 0.1, key="sdc_time")

    # ── Physics computations ──────────────────────────────────────────────
    grid_n = sdc_grid_size

    def _make_b0_field(n, b0_val, dist, pat):
        fld = np.full((n, n), b0_val)
        if dist == 0:
            return fld
        y, x = np.mgrid[0:n, 0:n] / max(n - 1, 1)
        if pat == "Sinus (bottom-left hotspot)":
            dev = np.exp(-((x - 0.15)**2 + (y - 0.85)**2) / 0.08)
        elif pat == "Left-right gradient":
            dev = x - 0.5
        elif pat == "Centre bulge":
            dev = np.exp(-((x - 0.5)**2 + (y - 0.5)**2) / 0.15)
        elif pat == "Random patches":
            rng = np.random.RandomState(42)
            dev = np.zeros((n, n))
            for _ in range(3):
                cx, cy = rng.uniform(0.2, 0.8, 2)
                dev += rng.choice([-1, 1]) * np.exp(-((x - cx)**2 + (y - cy)**2) / 0.06)
        else:
            dev = np.zeros((n, n))
        max_delta = dist * 0.20 * b0_val
        if dev.max() != dev.min():
            dev = (dev - dev.min()) / (dev.max() - dev.min()) * 2 - 1
        fld += max_delta * dev
        return fld

    def _compute_phases(fld, t_ms_val):
        freq_scale = 0.5
        return 2 * np.pi * freq_scale * fld * t_ms_val

    field = _make_b0_field(grid_n, b0, distortion, pattern)
    phases = _compute_phases(field, time_ms)
    deviation = field - b0

    # ── Main figure: Spins + ΔB₀ map + Info panel ─────────────────────────
    fig_main = plt.figure(figsize=(18, 7))
    gs = fig_main.add_gridspec(1, 3, width_ratios=[1.1, 1, 0.85], wspace=0.3)

    # Panel 1: Spin grid
    ax_spin = fig_main.add_subplot(gs[0])
    ax_spin.set_xlim(-0.5, grid_n - 0.5)
    ax_spin.set_ylim(-0.5, grid_n - 0.5)
    ax_spin.set_aspect("equal")
    ax_spin.set_title("Hydrogen spins (top view)", fontsize=12, fontweight="bold")
    ax_spin.set_xlabel("x position")
    ax_spin.set_ylabel("y position")
    norm = Normalize(vmin=field.min() - 1e-10, vmax=field.max() + 1e-10)
    cmap = cm.coolwarm
    for iy in range(grid_n):
        for ix in range(grid_n):
            local_b = field[iy, ix]
            phase = phases[iy, ix]
            colour = cmap(norm(local_b))
            circle = plt.Circle((ix, grid_n - 1 - iy), 0.35, facecolor=colour,
                                edgecolor="black", linewidth=1.2, alpha=0.7)
            ax_spin.add_patch(circle)
            arrow_len = 0.3
            dx, dy = arrow_len * np.cos(phase), arrow_len * np.sin(phase)
            ax_spin.annotate("", xy=(ix + dx, grid_n - 1 - iy + dy),
                             xytext=(ix, grid_n - 1 - iy),
                             arrowprops=dict(arrowstyle="->", color="black",
                                             lw=1.8, mutation_scale=12))
            ax_spin.text(ix, grid_n - 1 - iy - 0.15, "H", ha="center", va="center",
                         fontsize=6, color="white", fontweight="bold")
    ax_spin.grid(alpha=0.15)
    sm = cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    cbar1 = plt.colorbar(sm, ax=ax_spin, shrink=0.7, pad=0.02)
    cbar1.set_label("Local B₀ (T)", fontsize=9)

    # Panel 2: ΔB₀ field map
    ax_field = fig_main.add_subplot(gs[1])
    vmax_d = max(abs(deviation.min()), abs(deviation.max()), 0.001)
    im_f = ax_field.imshow(deviation, cmap="RdBu_r", vmin=-vmax_d, vmax=vmax_d,
                           origin="upper", interpolation="nearest",
                           extent=[-0.5, grid_n - 0.5, -0.5, grid_n - 0.5])
    ax_field.set_title("ΔB₀ field map", fontsize=12, fontweight="bold")
    ax_field.set_xlabel("x position")
    ax_field.set_ylabel("y position")
    cbar2 = plt.colorbar(im_f, ax=ax_field, shrink=0.7, pad=0.02)
    cbar2.set_label("ΔB₀ (T)", fontsize=9)
    for iy in range(grid_n):
        for ix in range(grid_n):
            val = deviation[iy, ix]
            ax_field.text(ix, grid_n - 1 - iy, f"{val:+.3f}",
                          ha="center", va="center", fontsize=7,
                          color="black" if abs(val) < vmax_d * 0.6 else "white")

    # Panel 3: Info panel
    ax_info = fig_main.add_subplot(gs[2])
    ax_info.axis("off")
    ax_info.set_xlim(0, 1)
    ax_info.set_ylim(0, 1)
    freq_at_b0 = GYROMAGNETIC_RATIO * b0

    lines = [
        ("How MRI spins work", 0.95, 13, "bold"),
        ("", 0.91, 10, "normal"),
        ("Each circle = one hydrogen atom (H)", 0.87, 9, "normal"),
        ("Arrow = spin direction (phase angle)", 0.83, 9, "normal"),
        ("Colour = local magnetic field strength", 0.79, 9, "normal"),
        ("", 0.75, 10, "normal"),
        ("Key physics:", 0.71, 11, "bold"),
        (f"  B₀ = {b0:.1f} T", 0.67, 9, "normal"),
        (f"  Larmor freq = {freq_at_b0:.1f} MHz", 0.63, 9, "normal"),
        (f"  Time = {time_ms:.1f} ms", 0.59, 9, "normal"),
        ("", 0.55, 10, "normal"),
    ]
    if field.max() - field.min() > 1e-10:
        delta_T = field.max() - field.min()
        lines += [
            ("!! Non-uniform field!", 0.51, 10, "bold"),
            (f"  Max ΔB₀ = {delta_T:.4f} T", 0.47, 9, "normal"),
            ("  Spins precess at DIFFERENT rates", 0.43, 9, "normal"),
            ("  → Phase decoherence over time", 0.39, 9, "normal"),
            ("  → Geometric distortion in EPI", 0.35, 9, "normal"),
            ("", 0.31, 10, "normal"),
            ("This is what a fieldmap measures", 0.27, 9, "normal"),
            ("and what FUGUE corrects!", 0.23, 9, "normal"),
            ("(Effect exaggerated for visibility)", 0.19, 8, "normal"),
        ]
    else:
        lines += [
            ("✅ Perfectly uniform field", 0.51, 10, "bold"),
            ("  All spins precess at the SAME rate", 0.47, 9, "normal"),
            ("  → Arrows stay in sync", 0.43, 9, "normal"),
            ("  → No geometric distortion", 0.39, 9, "normal"),
            ("", 0.35, 10, "normal"),
            ("Try increasing the ΔB₀ slider", 0.31, 9, "normal"),
            ("to see what happens!", 0.27, 9, "normal"),
        ]
    for text, y_pos, size, weight in lines:
        ax_info.text(0.05, y_pos, text, fontsize=size, fontweight=weight,
                     transform=ax_info.transAxes, va="top", family="monospace")

    fig_main.suptitle(
        f"t = {time_ms:.1f} ms  |  B₀ = {b0:.1f} T  |  "
        f"ΔB₀ distortion = {distortion:.0%}",
        fontsize=13, fontweight="bold", y=1.02
    )
    fig_main.tight_layout()
    st.pyplot(fig_main, bbox_inches="tight")
    plt.close(fig_main)

    if autoplay_sdc:
        st.markdown(f"**Time: {time_ms:.1f} ms**")
        import time as _time
        _time.sleep(0.05)
        st.rerun()

    # ── EPI Voxel Shifting: 4-panel view ──────────────────────────────────
    if distortion > 0:
        st.divider()
        st.subheader("📍 EPI voxel shifting: where atoms are vs where the scanner thinks they are")
        st.markdown(
            "The scanner infers position from frequency. Where ΔB₀ ≠ 0, the frequency is wrong, "
            "so voxels get placed at the **wrong position** along the phase-encode direction (↕). "
            "Drag the ΔB₀ slider to see the effect."
        )

        # Tissue pattern
        tissue = np.zeros((grid_n, grid_n), dtype=int)
        yg, xg = np.mgrid[0:grid_n, 0:grid_n]
        cx, cy = (grid_n - 1) / 2, (grid_n - 1) / 2
        radius = np.sqrt((xg - cx)**2 + (yg - cy)**2)
        max_r = np.sqrt(cx**2 + cy**2)
        tissue[radius < max_r * 0.9] = 1   # CSF
        tissue[radius < max_r * 0.75] = 2  # Grey matter
        tissue[radius < max_r * 0.5] = 3   # White matter
        tc = {0: "#1a1a2e", 1: "#16537e", 2: "#7B7D7D", 3: "#F0F0F0"}
        tl = {0: "Outside", 1: "CSF", 2: "Grey matter", 3: "White matter"}

        # Voxel shifts
        if abs(deviation).max() > 1e-10:
            shift_voxels = deviation / abs(deviation).max() * 2.0 * distortion
        else:
            shift_voxels = deviation * 0

        fig_epi, axes_epi = plt.subplots(1, 4, figsize=(20, 5.5))

        # Panel 1: True brain
        ax_true = axes_epi[0]
        ax_true.set_xlim(-0.8, grid_n - 0.2)
        ax_true.set_ylim(-0.8, grid_n - 0.2)
        ax_true.set_aspect("equal")
        ax_true.set_title("Reality\n(where atoms are)", fontsize=11, fontweight="bold", color="#27AE60")
        for iy in range(grid_n):
            for ix in range(grid_n):
                t = tissue[iy, ix]
                rect = mpatches.FancyBboxPatch(
                    (ix - 0.4, (grid_n - 1 - iy) - 0.4), 0.8, 0.8,
                    boxstyle="round,pad=0.05", facecolor=tc[t], edgecolor="black",
                    linewidth=0.8, alpha=0.85)
                ax_true.add_patch(rect)
        ax_true.set_xlabel("x (frequency-encode →)")
        ax_true.set_ylabel("y (phase-encode ↑)")
        ax_true.grid(alpha=0.15)
        ax_true.annotate("PE direction", xy=(grid_n - 0.5, grid_n * 0.8),
                         xytext=(grid_n - 0.5, grid_n * 0.2),
                         arrowprops=dict(arrowstyle="->", color="#E74C3C", lw=2),
                         fontsize=8, color="#E74C3C", ha="center", va="bottom")

        # Panel 2: Distorted (scanner's image)
        ax_dist = axes_epi[1]
        ax_dist.set_xlim(-0.8, grid_n - 0.2)
        ax_dist.set_ylim(-0.8 - 2.5, grid_n - 0.2 + 2.5)
        ax_dist.set_aspect("equal")
        ax_dist.set_title("Scanner's image\n(distorted, voxels shifted along PE)",
                          fontsize=11, fontweight="bold", color="#E74C3C")
        for iy in range(grid_n):
            for ix in range(grid_n):
                t = tissue[iy, ix]
                dy_s = shift_voxels[iy, ix]
                true_y = grid_n - 1 - iy
                shifted_y = true_y + dy_s
                # Ghost of true position
                ghost = mpatches.FancyBboxPatch(
                    (ix - 0.4, true_y - 0.4), 0.8, 0.8,
                    boxstyle="round,pad=0.05", facecolor="none", edgecolor="#cccccc",
                    linewidth=0.5, linestyle="--", alpha=0.4)
                ax_dist.add_patch(ghost)
                # Shifted voxel
                rect = mpatches.FancyBboxPatch(
                    (ix - 0.4, shifted_y - 0.4), 0.8, 0.8,
                    boxstyle="round,pad=0.05", facecolor=tc[t], edgecolor="black",
                    linewidth=0.8, alpha=0.85)
                ax_dist.add_patch(rect)
                if abs(dy_s) > 0.05:
                    ax_dist.annotate("", xy=(ix, shifted_y), xytext=(ix, true_y),
                                     arrowprops=dict(arrowstyle="->", color="#E74C3C",
                                                     lw=0.8, alpha=0.5))
        ax_dist.set_xlabel("x (frequency-encode →)")
        ax_dist.set_ylabel("y (phase-encode ↑)")
        ax_dist.grid(alpha=0.15)

        # Panel 3: After FUGUE correction
        ax_corr = axes_epi[2]
        ax_corr.set_xlim(-0.8, grid_n - 0.2)
        ax_corr.set_ylim(-0.8, grid_n - 0.2)
        ax_corr.set_aspect("equal")
        ax_corr.set_title("After FUGUE correction\n(fieldmap tells us how to undo shifts)",
                          fontsize=11, fontweight="bold", color="#2980B9")
        for iy in range(grid_n):
            for ix in range(grid_n):
                t = tissue[iy, ix]
                rect = mpatches.FancyBboxPatch(
                    (ix - 0.4, (grid_n - 1 - iy) - 0.4), 0.8, 0.8,
                    boxstyle="round,pad=0.05", facecolor=tc[t], edgecolor="#2980B9",
                    linewidth=1.2, alpha=0.85)
                ax_corr.add_patch(rect)
        ax_corr.set_xlabel("x (frequency-encode →)")
        ax_corr.set_ylabel("y (phase-encode ↑)")
        ax_corr.grid(alpha=0.15)

        # Panel 4: Shift map
        ax_smap = axes_epi[3]
        vmax_s = max(abs(shift_voxels.min()), abs(shift_voxels.max()), 0.01)
        im_s = ax_smap.imshow(shift_voxels, cmap="RdBu_r", vmin=-vmax_s, vmax=vmax_s,
                              origin="upper", interpolation="nearest",
                              extent=[-0.5, grid_n - 0.5, -0.5, grid_n - 0.5])
        ax_smap.set_title("Voxel shift map\n(how far each voxel moves in PE)",
                          fontsize=11, fontweight="bold")
        ax_smap.set_xlabel("x")
        ax_smap.set_ylabel("y")
        cbar_s = plt.colorbar(im_s, ax=ax_smap, shrink=0.8)
        cbar_s.set_label("Shift (voxels)", fontsize=9)
        for iy in range(grid_n):
            for ix in range(grid_n):
                val = shift_voxels[iy, ix]
                ax_smap.text(ix, grid_n - 1 - iy, f"{val:+.2f}",
                             ha="center", va="center", fontsize=7,
                             color="black" if abs(val) < vmax_s * 0.6 else "white")

        # Tissue legend
        legend_patches = [mpatches.Patch(facecolor=tc[k], edgecolor="black",
                                         label=tl[k]) for k in [3, 2, 1, 0]]
        fig_epi.legend(handles=legend_patches, loc="lower center", ncol=4,
                       fontsize=9, frameon=True, title="Tissue type")
        fig_epi.suptitle(
            "ΔB₀ causes the scanner to place voxels at the WRONG position along the "
            "phase-encode axis. FUGUE uses the fieldmap to reverse this.",
            fontsize=11, style="italic", y=1.02
        )
        fig_epi.tight_layout(rect=[0, 0.06, 1, 1])
        st.pyplot(fig_epi, bbox_inches="tight")
        plt.close(fig_epi)

        with st.expander("📖 How to read the EPI voxel shifting panels"):
            st.markdown("""
            - **Left (green)**: The true brain, where hydrogen atoms physically sit in space. A regular grid.
            - **Middle-left (red)**: What the scanner reconstructs. Each voxel is shifted **up or down** (phase-encode direction) by an amount proportional to the local ΔB₀. Dashed outlines show where it *should* be. Red arrows show the displacement.
            - **Middle-right (blue)**: After FUGUE applies the fieldmap, each voxel is shifted back to its correct position. The grid is regular again.
            - **Right**: The shift map, how many voxels each position is displaced. This is what FUGUE computes from the fieldmap.

            **Key insight**: The distortion only affects the **phase-encode direction** (vertical), not the frequency-encode direction (horizontal). This is because the phase-encode bandwidth is much lower in EPI, so small frequency errors from ΔB₀ translate into larger positional errors.
            """)

    # ── Phase-difference fieldmap visualisation ───────────────────────────
    if show_te:
        st.divider()
        st.subheader("📐 Phase-difference fieldmap (what the scanner measures)")
        st.markdown(
            f"Measuring phase at **TE₁ = {te1:.1f} ms** and **TE₂ = {te2:.1f} ms**, "
            f"then computing the difference."
        )

        phase_at_te1 = _compute_phases(field, te1)
        phase_at_te2 = _compute_phases(field, te2)
        phase_diff = phase_at_te2 - phase_at_te1

        fig_te, axes_te = plt.subplots(1, 4, figsize=(18, 4.5))

        im_te1 = axes_te[0].imshow(phase_at_te1 % (2 * np.pi), cmap="hsv",
                                   vmin=0, vmax=2 * np.pi,
                                   origin="upper", interpolation="nearest")
        axes_te[0].set_title(f"Phase @ TE₁={te1:.1f}ms", fontsize=10, fontweight="bold")
        plt.colorbar(im_te1, ax=axes_te[0], shrink=0.8, label="Phase (rad)")

        im_te2 = axes_te[1].imshow(phase_at_te2 % (2 * np.pi), cmap="hsv",
                                   vmin=0, vmax=2 * np.pi,
                                   origin="upper", interpolation="nearest")
        axes_te[1].set_title(f"Phase @ TE₂={te2:.1f}ms", fontsize=10, fontweight="bold")
        plt.colorbar(im_te2, ax=axes_te[1], shrink=0.8, label="Phase (rad)")

        im_pd = axes_te[2].imshow(phase_diff, cmap="RdBu_r",
                                  origin="upper", interpolation="nearest")
        axes_te[2].set_title("Δφ = Phase₂ − Phase₁", fontsize=10, fontweight="bold")
        plt.colorbar(im_pd, ax=axes_te[2], shrink=0.8, label="Δφ (rad)")

        delta_te_s = (te2 - te1) * 1e-3
        if abs(delta_te_s) > 1e-10:
            derived_field_hz = phase_diff / (2 * np.pi * delta_te_s)
        else:
            derived_field_hz = phase_diff * 0

        im_hz = axes_te[3].imshow(derived_field_hz, cmap="RdBu_r",
                                  origin="upper", interpolation="nearest")
        axes_te[3].set_title("Derived ΔB₀ (Hz)", fontsize=10, fontweight="bold")
        plt.colorbar(im_hz, ax=axes_te[3], shrink=0.8, label="Δf (Hz)")

        for ax_te in axes_te:
            ax_te.set_xticks([])
            ax_te.set_yticks([])

        fig_te.suptitle(
            "This is exactly how fsl_prepare_fieldmap computes the fieldmap from phasediff data",
            fontsize=11, style="italic", y=1.02
        )
        fig_te.tight_layout()
        st.pyplot(fig_te, bbox_inches="tight")
        plt.close(fig_te)

        with st.expander("📖 How this connects to our WAND data"):
            st.markdown(f"""
            In the WAND 3T protocol:
            - **TE₁ = 4.92 ms**, **TE₂ = 7.38 ms** , so ΔTE = 2.46 ms
            - The scanner acquires `phasediff.nii.gz` = phase₂ − phase₁
            - `fsl_prepare_fieldmap` converts Δφ → ΔB₀ in rad/s using:

            $$\\Delta B_0 = \\frac{{\\Delta\\phi}}{{\\Delta TE}}$$

            - FUGUE then converts ΔB₀ → voxel shift (mm) using the EPI readout time
            - Each voxel is shifted back → **distortion corrected EPI**

            In a **uniform field** (ΔB₀ slider = 0): all phases evolve identically → Δφ is flat → no correction needed.

            In a **non-uniform field**: different voxels accumulate different phases . Δφ varies spatially and that map tells FUGUE exactly how to unwarp.
            """)

    # ── Educational experiments ───────────────────────────────────────────
    st.divider()
    st.subheader("🎓 Try these experiments")
    col_exp1, col_exp2 = st.columns(2)
    with col_exp1:
        st.markdown("""
        **Experiment 1: Uniform field**
        1. Set **ΔB₀ = 0** (no distortion)
        2. Drag the **Time** slider (or enable Autoplay)
        3. Watch: all arrows rotate *in sync*
        4. This is healthy, no distortion

        **Experiment 2: Add distortion**
        1. Increase **ΔB₀** to 0.5 or higher
        2. Drag **Time** again
        3. Watch: arrows rotate at *different speeds*
        4. Near the "sinus" hotspot, spins get ahead/behind
        """)
    with col_exp2:
        st.markdown("""
        **Experiment 3: Compare patterns**
        1. Try each distortion pattern
        2. Notice how the field map shape changes
        3. "Sinus" mimics frontal sinus artifact
        4. "Left-right gradient" mimics shimming error

        **Experiment 4: Phase-difference fieldmap**
        1. Enable **Show TE** checkbox
        2. Set ΔB₀ > 0 and pick "Sinus" pattern
        3. Compare Phase@TE₁ vs Phase@TE₂, the difference
           encodes the field map, which is what the scanner measures
        """)

    with st.expander("📖 Key concepts"):
        st.markdown("""
        - **B₀ inhomogeneity**: The main field isn't uniform, air/tissue/bone boundaries
          cause local deviations (ΔB₀)
        - **Phase-difference fieldmap** (3T): Two gradient echoes at TE₁=4.92ms, TE₂=7.38ms.
          Phase difference ∝ ΔB₀. FUGUE uses this to compute voxel shifts.
        - **Blip-reversed EPI** (7T): Two short EPI volumes with opposite phase-encode
          directions (AP vs PA). Distortion is equal but opposite → TOPUP estimates the field.
        - **Voxel shift** = ΔB₀ × TotalReadoutTime. Only along the phase-encode direction
          (low bandwidth meaning large positional error per Hz).
        - **Pile-up & signal loss**: Where voxels compress together which looks artificially bright.
          Where they spread apart and signal drops out. Common in frontal/temporal poles.
        - **SyN-SDC** (fieldmap-free): Registers EPI directly to T1w, uses the T1w as
          "what the brain should look like" and warps the EPI to match.
        """)

    with st.expander("📚 Literature review"):
        st.markdown("""
        **Key papers**

        - Jezzard & Balaban (1995) first described the geometric distortion problem in EPI and proposed phase-difference fieldmap correction, the basis for FSL's FUGUE. [doi:10.1002/mrm.1910340111](https://doi.org/10.1002/mrm.1910340111)
        - Andersson et al. (2003) introduced TOPUP, which estimates the susceptibility field from blip-reversed (AP/PA) EPI pairs without needing a separate fieldmap acquisition. [doi:10.1016/S1053-8119(03)00336-7](https://doi.org/10.1016/S1053-8119(03)00336-7)
        - Robinson et al. (2014) documented that susceptibility distortions scale with field strength, making 7T data substantially more distorted than 3T and raising the stakes for accurate correction. [doi:10.1097/RMR.0000000000000025](https://doi.org/10.1097/RMR.0000000000000025)
        - Esteban et al. (2019, fMRIPrep) implemented SyN-SDC as a fieldmap-free fallback, registering the EPI to a T1w-derived reference. Useful when no fieldmap is available, but less accurate than TOPUP. [doi:10.1038/s41592-018-0235-4](https://doi.org/10.1038/s41592-018-0235-4)
        - Hutton et al. (2002) described SPM's fieldmap toolbox for computing voxel displacement maps from dual-echo GRE phase images, the SPM counterpart to FUGUE. [doi:10.1006/nimg.2001.1054](https://doi.org/10.1006/nimg.2001.1054)

        **Dimensions to vary in our analysis**

        | Dimension | Variants | Rationale |
        |---|---|---|
        | Apply SDC? | yes (default), skip entirely | Jezzard (1995); quantify distortion cost |
        | Tool | FUGUE (3T default), TOPUP (7T default), SyN-SDC, SPM FieldMap, AFNI 3dQwarp | cross-tool comparison; Robinson (2014) showed field-strength interaction |
        | Order relative to MC | MC then SDC (default), SDC then MC | interaction with motion-corrupted fieldmaps |
        | WAND note | 3T has phase-diff fieldmap only; 7T has both phase-diff and blip-reversed SE | asymmetry means SDC strategy naturally differs by field strength |
        """)

    nav_buttons()

# ══════════════════════════════════════════════════════════════════════════════
# STEPS 4-9: Placeholder (will be filled in next pass)
# ══════════════════════════════════════════════════════════════════════════════
elif step == "4 · Spatial normalisation":
    st.title("🧠 Step 4: Spatial normalisation")
    st.markdown("""
    Every brain is different - different size, shape, and sulcal/gyral
    patterns. To compare subjects we need all brains in the same coordinate system.

    The solution is to warp each subjects brain to match a standard template (MNI152) using
    progressively more flexible transformations: rigid (6 DOF) then affine (12 DOF) then
    nonlinear (millions of DOF). FSL uses **FLIRT** (affine) + **FNIRT** (nonlinear).
    """)

    st.subheader("🎮 Interactive: warping a brain to a template")
    st.caption("*Real data, Subject: sub-01187 BOLD axial z=32  |  Template: MNI152 T1 2mm axial z=45*")

    # ── Load real brain slices ────────────────────────────────────────────
    @st.cache_data
    def _load_norm_data():
        subject = np.load(str(_APP_DIR / "brain_slice_ref.npy"))
        template = np.load(str(_APP_DIR / "mni_slice_ref.npy"))
        return subject, template

    subject_brain, mni_template = _load_norm_data()
    n = subject_brain.shape[0]  # 96

    from scipy.ndimage import affine_transform as scipy_affine

    # ── Apply pending autofix results BEFORE sliders are created ──────────
    if "_norm_autofix_pending" in st.session_state:
        _pend = st.session_state.pop("_norm_autofix_pending")
        st.session_state["norm_sx"] = _pend["sx"]
        st.session_state["norm_sy"] = _pend["sy"]
        st.session_state["norm_rot"] = _pend["rot"]
        st.session_state["norm_shear"] = _pend["shear"]
        st.session_state["norm_tx"] = _pend["tx"]
        st.session_state["norm_ty"] = _pend["ty"]
        st.session_state["norm_stage"] = "Affine (12-DOF)"

    c1, c2 = st.columns([1, 1])
    with c1:
        scale_x = st.slider("Scale X", 0.6, 1.4, 1.0, 0.02, key="norm_sx")
        scale_y = st.slider("Scale Y", 0.6, 1.4, 1.0, 0.02, key="norm_sy")
        rot_n = st.slider("Rotation (deg)", -20.0, 20.0, 0.0, 0.5, key="norm_rot")
        shear = st.slider("Shear", -0.3, 0.3, 0.0, 0.02, key="norm_shear")
    with c2:
        tx_n = st.slider("Translation X (px)", -20.0, 20.0, 0.0, 0.5, key="norm_tx")
        ty_n = st.slider("Translation Y (px)", -20.0, 20.0, 0.0, 0.5, key="norm_ty")
        nonlinear_str = st.slider("Nonlinear warp strength", 0.0, 1.0, 0.0, 0.05, key="norm_nl",
                                  help="0 = pure affine (FLIRT). Higher = blend toward template (simulates FNIRT).")
        transformation = st.radio("Show transform stage",
                                  ["Original subject", "Rigid (6-DOF)", "Affine (12-DOF)", "Affine + Nonlinear"],
                                  horizontal=True, key="norm_stage")

    # ── Autofix: optimise affine params to match template ─────────────────
    if st.button("🔧 Autofix, find best registration", key="norm_autofix",
                 type="primary"):
        from scipy.optimize import minimize as _minimize

        def _norm_cost(params):
            _sx, _sy, _rot_deg, _sh, _tx, _ty = params
            _theta = np.radians(_rot_deg)
            _c, _s = np.cos(_theta), np.sin(_theta)
            _mat = np.array([[_sy * _c, -_s + _sh],
                             [_s + _sh, _sx * _c]])
            _ctr = np.array([n / 2, n / 2])
            _off = np.array([_ty, _tx])
            _aff_off = _ctr - _mat @ _ctr - _off
            warped = scipy_affine(subject_brain, _mat, offset=_aff_off, order=1)
            mask = mni_template > 0.05
            a, b = mni_template[mask], warped[mask]
            return 1.0 - np.corrcoef(a, b)[0, 1]

        with st.spinner("Running optimiser (like FLIRT)..."):
            res = _minimize(
                _norm_cost,
                x0=[1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                method="Powell",
                options={"maxiter": 200, "ftol": 1e-10},
            )
        best = res.x
        # Store as pending — will be applied before sliders on next rerun
        st.session_state["_norm_autofix_pending"] = {
            "sx": float(round(best[0] / 0.02) * 0.02),
            "sy": float(round(best[1] / 0.02) * 0.02),
            "rot": float(round(best[2] / 0.5) * 0.5),
            "shear": float(round(best[3] / 0.02) * 0.02),
            "tx": float(round(best[4] / 0.5) * 0.5),
            "ty": float(round(best[5] / 0.5) * 0.5),
        }
        st.session_state["norm_autofix_msg"] = (
            f"Optimiser converged in {res.nit} iterations (cost {res.fun:.6f}). "
            f"Scale X={best[0]:.3f}, Y={best[1]:.3f}, Rot={best[2]:.2f}°, "
            f"Shear={best[3]:.3f}, Tx={best[4]:.1f}, Ty={best[5]:.1f}"
        )
        st.rerun()

    if "norm_autofix_msg" in st.session_state:
        st.success(st.session_state.pop("norm_autofix_msg"))

    # Build transforms
    theta_n = np.radians(rot_n)
    cos_n, sin_n = np.cos(theta_n), np.sin(theta_n)
    center = np.array([n / 2, n / 2])

    if transformation == "Original subject":
        display = subject_brain.copy()
    elif transformation == "Rigid (6-DOF)":
        rot_mat = np.array([[cos_n, -sin_n], [sin_n, cos_n]])
        offset_px = np.array([ty_n, tx_n])
        aff_off = center - rot_mat @ center - offset_px
        display = scipy_affine(subject_brain, rot_mat, offset=aff_off, order=1)
    elif transformation == "Affine (12-DOF)":
        aff_mat = np.array([
            [scale_y * cos_n, -sin_n + shear],
            [sin_n + shear, scale_x * cos_n]
        ])
        offset_px = np.array([ty_n, tx_n])
        aff_off = center - aff_mat @ center - offset_px
        display = scipy_affine(subject_brain, aff_mat, offset=aff_off, order=1)
    else:  # Affine + Nonlinear
        aff_mat = np.array([
            [scale_y * cos_n, -sin_n + shear],
            [sin_n + shear, scale_x * cos_n]
        ])
        offset_px = np.array([ty_n, tx_n])
        aff_off = center - aff_mat @ center - offset_px
        affine_result = scipy_affine(subject_brain, aff_mat, offset=aff_off, order=1)
        # Simulate nonlinear warp by blending toward template
        display = affine_result * (1 - nonlinear_str) + mni_template * nonlinear_str

    # Compute Dice overlap on brain masks
    subj_mask = display > 0.1
    temp_mask = mni_template > 0.1
    intersection = np.sum(subj_mask & temp_mask)
    dice = 2 * intersection / (np.sum(subj_mask) + np.sum(temp_mask) + 1e-10)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    axes[0].imshow(subject_brain.T, cmap="gray", origin="lower", vmin=0, vmax=1)
    axes[0].set_title("Subject brain\n(sub-01187 BOLD)", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(mni_template.T, cmap="gray", origin="lower", vmin=0, vmax=1)
    axes[1].set_title("MNI152 template\n(target)", fontsize=11, fontweight="bold", color="#2980B9")
    axes[1].axis("off")

    axes[2].imshow(display.T, cmap="gray", origin="lower", vmin=0, vmax=1)
    axes[2].set_title(f"Transformed subject\n({transformation})", fontsize=11, fontweight="bold",
                      color="#27AE60")
    axes[2].axis("off")

    # Overlay: template in red channel, transformed subject in green
    overlay = np.zeros((n, n, 3))
    overlay[:, :, 0] = np.clip(mni_template.T, 0, 1)
    overlay[:, :, 1] = np.clip(display.T, 0, 1)
    overlay[:, :, 2] = np.clip(mni_template.T * 0.5, 0, 1)
    axes[3].imshow(overlay, origin="lower")
    axes[3].set_title(f"Overlay (Dice = {dice:.3f})\nRed=MNI, green=subject",
                      fontsize=11, fontweight="bold")
    axes[3].axis("off")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Dice gauge
    st.metric("Dice overlap", f"{dice:.3f}",
              delta=f"{'Good' if dice > 0.85 else 'Moderate' if dice > 0.7 else 'Poor'}")

    st.markdown("""
    **Try this:**
    1. Start with "Original subject", note the different shape/position
    2. Switch to "Rigid", use translation/rotation to roughly align
    3. Switch to "Affine", use scale/shear for global shape matching
    4. Switch to "Affine + Nonlinear", increase warp strength to deform locally
    5. Watch the Dice score improve at each stage!
    """)

    with st.expander("📖 Key concepts"):
        st.markdown("""
        - **FLIRT** (FSL): linear registration, 6-DOF (rigid) or 12-DOF (affine). Fast, good initialisation.
        - **FNIRT** (FSL): nonlinear registration, deforms the brain with a free-form warp field (millions of parameters). Slow but accurate.
        - **MNI152**: the Montreal Neurological Institute template, average of 152 healthy brains. The standard coordinate system for group analyses.
        - **Dice overlap**: measures how well the brain masks align (0=no overlap, 1=perfect). Typical post-FNIRT Dice > 0.90.
        - **Jacobian determinant**: measures local volume change from the warp. <1 = compression, >1 = expansion. Extreme values flag bad registration.
        - **Pipeline**: BET (brain extract) then FLIRT (6-DOF EPI to T1w) then FLIRT (12-DOF T1w to MNI) then FNIRT (nonlinear T1w to MNI) then applywarp (EPI to MNI using combined transform)
        """)

    with st.expander("📚 Literature review"):
        st.markdown("""
        **Key papers**

        - Andersson et al. (2007, FNIRT TR) described FSL's nonlinear registration algorithm, which uses B-spline basis functions to warp one brain to another. Still the default in most FSL pipelines. FMRIB Technical Report TR07JA2.
        - Ashburner (2007) introduced DARTEL, the SPM diffeomorphic registration algorithm that iteratively creates a study-specific template. Produces sharper group templates than normalising directly to MNI. [doi:10.1016/j.neuroimage.2007.07.007](https://doi.org/10.1016/j.neuroimage.2007.07.007)
        - Avants et al. (2008) introduced SyN (Symmetric Normalization), the ANTs registration used by fMRIPrep. Won the 2009 Klein comparison (below). [doi:10.1016/j.media.2007.06.004](https://doi.org/10.1016/j.media.2007.06.004)
        - Klein et al. (2009) benchmarked 14 nonlinear registration algorithms on the same data. ANTs SyN, FNIRT, and DARTEL were consistently among the top performers, but none was universally best. [doi:10.1016/j.neuroimage.2008.12.037](https://doi.org/10.1016/j.neuroimage.2008.12.037)
        - Jenkinson et al. (2002) described FLIRT, the linear (affine) registration used as initialisation before nonlinear warping. [doi:10.1006/nimg.2002.1132](https://doi.org/10.1006/nimg.2002.1132)

        **Dimensions to vary in our analysis**

        | Dimension | Variants | Rationale |
        |---|---|---|
        | Tool | FNIRT (FSL default), DARTEL (SPM), ANTs SyN (fMRIPrep), SPM Old Normalise, FreeSurfer | Klein (2009); cross-ecosystem |
        | Strategy | indirect: EPI to T1w to MNI (default), direct: EPI to MNI | indirect is standard but adds one registration step |
        | Template | MNI152 6th-gen (FSL), MNI152NLin2009cAsym (fMRIPrep), study-specific (DARTEL) | template choice affects atlas alignment |
        """)

    nav_buttons()

elif step == "5 · Spatial smoothing":
    st.title("🌊 Step 5: Spatial smoothing")
    st.markdown("""
    fMRI data is noisy. Individual voxels have poor signal-to-noise ratio (SNR).

    The fix is to convolve the image with a Gaussian kernel so that nearby voxels are averaged
    together. This boosts SNR but blurs fine spatial detail. The kernel width (FWHM) controls
    the tradeoff.
    """)

    st.subheader("🎮 Interactive: smoothing an activation map")

    c1, c2 = st.columns([1, 1])
    with c1:
        fwhm = st.slider("Smoothing FWHM (mm)", 0.0, 12.0, 0.0, 0.5, key="sm_fwhm")
    with c2:
        noise_level = st.slider("Noise level", 0.0, 1.0, 0.3, 0.05, key="sm_noise")
        show_profile = st.checkbox("Show line profile", value=True, key="sm_profile")

    from scipy.ndimage import gaussian_filter

    n = 100
    rng = np.random.RandomState(42)

    # Create activation map: a few "active" clusters on a background
    yy, xx = np.mgrid[0:n, 0:n] / n
    activation = np.zeros((n, n))

    # Cluster 1: visual cortex (bottom center)
    activation += 1.5 * np.exp(-((xx - 0.5)**2 + (yy - 0.8)**2) / 0.005)
    # Cluster 2: motor cortex (top center)
    activation += 1.2 * np.exp(-((xx - 0.5)**2 + (yy - 0.2)**2) / 0.008)
    # Cluster 3: small activation (left)
    activation += 0.8 * np.exp(-((xx - 0.25)**2 + (yy - 0.5)**2) / 0.003)
    # Cluster 4: small (right)
    activation += 0.7 * np.exp(-((xx - 0.75)**2 + (yy - 0.45)**2) / 0.002)

    # Add noise
    noisy = activation + noise_level * rng.randn(n, n)

    # Smooth
    sigma_px = (fwhm / 2.355) * (n / 50)  # FWHM → sigma in pixels (assume 2mm voxels)
    if sigma_px > 0.01:
        smoothed = gaussian_filter(noisy, sigma=sigma_px)
    else:
        smoothed = noisy.copy()

    # SNR calculation
    signal_mask = activation > 0.3
    noise_mask = activation < 0.05
    if noise_mask.any() and signal_mask.any():
        snr_noisy = noisy[signal_mask].mean() / (noisy[noise_mask].std() + 1e-10)
        snr_smooth = smoothed[signal_mask].mean() / (smoothed[noise_mask].std() + 1e-10)
    else:
        snr_noisy = snr_smooth = 0

    if show_profile:
        fig, axes = plt.subplots(2, 3, figsize=(16, 9),
                                 gridspec_kw={"height_ratios": [2, 1]})
    else:
        fig, axes_top = plt.subplots(1, 3, figsize=(16, 5))
        axes = [axes_top, None]

    ax_row = axes[0] if show_profile else axes

    ax_row[0].imshow(activation, cmap="hot", vmin=0, vmax=2)
    ax_row[0].set_title("True activation\n(no noise)", fontsize=11, fontweight="bold", color="#27AE60")
    ax_row[0].axis("off")
    if show_profile:
        ax_row[0].axhline(n // 2, color="cyan", linewidth=1, linestyle="--")

    ax_row[1].imshow(noisy, cmap="hot", vmin=0, vmax=2)
    ax_row[1].set_title(f"With noise (σ={noise_level:.2f})\nSNR={snr_noisy:.1f}",
                        fontsize=11, fontweight="bold", color="#E74C3C")
    ax_row[1].axis("off")
    if show_profile:
        ax_row[1].axhline(n // 2, color="cyan", linewidth=1, linestyle="--")

    ax_row[2].imshow(smoothed, cmap="hot", vmin=0, vmax=2)
    ax_row[2].set_title(f"Smoothed (FWHM={fwhm:.1f}mm)\nSNR={snr_smooth:.1f}",
                        fontsize=11, fontweight="bold", color="#2980B9")
    ax_row[2].axis("off")
    if show_profile:
        ax_row[2].axhline(n // 2, color="cyan", linewidth=1, linestyle="--")

    if show_profile:
        row = n // 2
        x_axis = np.arange(n)
        axes[1][0].plot(x_axis, activation[row], "g-", linewidth=1.5, label="True")
        axes[1][0].set_title("Line profile (true)", fontsize=10)
        axes[1][0].set_ylim(-0.5, 2)
        axes[1][0].grid(alpha=0.3)

        axes[1][1].plot(x_axis, noisy[row], "r-", linewidth=0.8, alpha=0.7, label="Noisy")
        axes[1][1].plot(x_axis, activation[row], "g--", linewidth=1, alpha=0.5, label="True")
        axes[1][1].set_title("Line profile (noisy)", fontsize=10)
        axes[1][1].set_ylim(-0.5, 2)
        axes[1][1].grid(alpha=0.3)
        axes[1][1].legend(fontsize=8)

        axes[1][2].plot(x_axis, smoothed[row], "b-", linewidth=1.5, label="Smoothed")
        axes[1][2].plot(x_axis, activation[row], "g--", linewidth=1, alpha=0.5, label="True")
        axes[1][2].set_title("Line profile (smoothed)", fontsize=10)
        axes[1][2].set_ylim(-0.5, 2)
        axes[1][2].grid(alpha=0.3)
        axes[1][2].legend(fontsize=8)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("SNR (noisy)", f"{snr_noisy:.1f}")
    with m2:
        st.metric("SNR (smoothed)", f"{snr_smooth:.1f}",
                  delta=f"+{snr_smooth - snr_noisy:.1f}" if snr_smooth > snr_noisy else f"{snr_smooth - snr_noisy:.1f}")
    with m3:
        st.metric("FWHM", f"{fwhm:.1f} mm")

    st.markdown("""
    **Try this:**
    1. Set noise high (0.5+), the activations disappear into noise
    2. Increase FWHM from 0 → 6 mm, watch SNR improve and noise vanish
    3. Keep increasing to 10+ mm, the two close clusters *merge* into one blob → you've lost spatial specificity
    4. The line profiles show this clearly: peaks get shorter and wider with more smoothing
    """)

    with st.expander("📖 Key concepts"):
        st.markdown("""
        - **FWHM** (Full Width at Half Maximum): the width of the Gaussian kernel. 6mm is standard for most fMRI analyses.
        - **Matched filter theorem**: smoothing is optimal when the kernel matches the size of the signal you're looking for. Neural activations are ~5-10mm so FWHM=6mm is a resonable match.
        - **SUSAN** (FSL): adaptive smoothing that respects tissue boundaries, it doesn't blur across CSF/grey matter edges, unlike a simple Gaussian. Used in our FSL default pipeline.
        - **Trade-off**: more smoothing means higher SNR but lower spatial resolution. Small activation clusters can vanish.
        - **Group analysis**: smoothing also helps with inter-subject alignment imperfections, it makes the data more "forgiving" of small registration errors.
        """)

    with st.expander("📚 Literature review"):
        st.markdown("""
        **Key papers**

        - Worsley et al. (1996) formalised the matched filter argument: smoothing is optimal when the kernel width matches the spatial extent of the signal. For typical cortical activations (~5-10 mm), FWHM = 6 mm is a resonable default. [doi:10.1002/(SICI)1097-0193(1996)4:1<58::AID-HBM4>3.0.CO;2-O](https://doi.org/10.1002/(SICI)1097-0193(1996)4:1<58::AID-HBM4>3.0.CO;2-O)
        - Smith & Brady (1997) introduced SUSAN, the FSL adaptive smoother that preserves edges by weighting neighbours based on intensity similarity, not just distance. [doi:10.1023/A:1007963824710](https://doi.org/10.1023/A:1007963824710)
        - Scheinost et al. (2014) showed that smoothing interacts with head motion: larger kernels spatially smear motion artefacts, inflating short-range FC and deflating long-range FC. [doi:10.1016/j.neuroimage.2014.03.035](https://doi.org/10.1016/j.neuroimage.2014.03.035)
        - Mikl et al. (2008) compared volumetric vs surface-based smoothing and found that surface-based smoothing avoids blurring across sulci and tissue boundaries, preserving finer functional detail. [doi:10.1016/j.neuroimage.2008.08.025](https://doi.org/10.1016/j.neuroimage.2008.08.025)
        - fMRIPrep defaults to no smoothing (FWHM = 0), arguing that smoothing should be a conscious choice at the analysis stage rather than baked into preprocessing.

        **Dimensions to vary in our analysis**

        | Dimension | Variants | Rationale |
        |---|---|---|
        | FWHM | 0 mm (fMRIPrep default), 2, 4, 6 (FSL default), 8 (SPM default) mm | Scheinost (2014); local-win/global-loss test |
        | Kernel type | Gaussian (default), SUSAN (adaptive) | Smith (1997); edge-preserving vs isotropic |
        | Domain | volume-based (default), surface-based | Mikl (2008); avoids cross-sulcal blurring |
        """)

    nav_buttons()

elif step == "6 · Temporal filtering":
    st.title("📊 Step 6: Temporal filtering")
    st.markdown("""
    The raw BOLD time series contains a mix of things:
    - **Slow drifts** (< 0.01 Hz): scanner heating, subject settling
    - **Neural signal of interest** (0.01-0.1 Hz): resting-state fluctuations
    - **High-frequency noise** (> 0.1 Hz): cardiac pulsation, respiration, thermal noise

    We apply a band-pass filter to keep only the 0.01-0.1 Hz band
    (or high-pass only at 0.01 Hz). FSL uses `fslmaths -bptf`.
    """)

    st.subheader("🎮 Interactive: filter a voxel time series")

    c1, c2 = st.columns([1, 1])
    with c1:
        low_cut = st.slider("High-pass cutoff (Hz)", 0.001, 0.05, 0.01, 0.001, key="filt_lo",
                            help="Remove frequencies below this (slow drifts)")
        high_cut = st.slider("Low-pass cutoff (Hz)", 0.05, 0.5, 0.1, 0.01, key="filt_hi",
                            help="Remove frequencies above this (fast noise)")
    with c2:
        drift_amp = st.slider("Drift amplitude", 0.0, 3.0, 1.5, 0.1, key="filt_drift")
        noise_amp = st.slider("High-freq noise amplitude", 0.0, 2.0, 0.8, 0.1, key="filt_noise")
        apply_filter = st.checkbox("Apply band-pass filter", value=False, key="filt_apply")

    # Simulate a voxel time series
    rng = np.random.RandomState(7)
    n_vols = 300
    tr_filt = 2.0
    t = np.arange(n_vols) * tr_filt
    fs = 1 / tr_filt  # sampling freq

    # Components
    neural = 0.8 * np.sin(2 * np.pi * 0.04 * t) + 0.5 * np.sin(2 * np.pi * 0.07 * t + 1.2)
    drift = drift_amp * np.sin(2 * np.pi * 0.003 * t) + drift_amp * 0.5 * np.linspace(0, 1, n_vols)
    hf_noise = noise_amp * rng.randn(n_vols)
    # Add cardiac-like at ~1 Hz (aliased)
    cardiac = 0.3 * noise_amp * np.sin(2 * np.pi * 0.18 * t)
    raw = neural + drift + hf_noise + cardiac

    # Apply filter
    from scipy.signal import butter, filtfilt
    if apply_filter:
        nyq = fs / 2
        lo = max(low_cut / nyq, 0.001)
        hi = min(high_cut / nyq, 0.999)
        if hi > lo:
            b, a = butter(3, [lo, hi], btype="band")
            filtered = filtfilt(b, a, raw)
        else:
            filtered = raw.copy()
    else:
        filtered = raw.copy()

    # FFT
    freqs = np.fft.rfftfreq(n_vols, d=tr_filt)
    fft_raw = np.abs(np.fft.rfft(raw)) / n_vols
    fft_filt = np.abs(np.fft.rfft(filtered)) / n_vols

    fig, axes = plt.subplots(2, 2, figsize=(16, 8))

    # Time series: raw components
    ax = axes[0, 0]
    ax.plot(t, drift, "r-", alpha=0.5, linewidth=0.8, label="Slow drift")
    ax.plot(t, neural, "g-", alpha=0.7, linewidth=1, label="Neural signal (0.04+0.07 Hz)")
    ax.plot(t, hf_noise + cardiac, "b-", alpha=0.3, linewidth=0.5, label="HF noise + cardiac")
    ax.set_title("Signal components", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Time series: combined
    ax = axes[0, 1]
    ax.plot(t, raw, "k-", linewidth=0.6, alpha=0.6, label="Raw (combined)")
    if apply_filter:
        ax.plot(t, filtered, "b-", linewidth=1.2, label="Filtered")
        ax.plot(t, neural, "g--", linewidth=1, alpha=0.4, label="True neural")
    ax.set_title("Raw vs filtered time series", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Frequency spectrum
    ax = axes[1, 0]
    ax.plot(freqs, fft_raw, "k-", linewidth=0.8, label="Raw spectrum")
    if apply_filter:
        ax.plot(freqs, fft_filt, "b-", linewidth=1.2, label="Filtered spectrum")
    ax.axvspan(low_cut, high_cut, alpha=0.15, color="green", label=f"Pass-band ({low_cut}-{high_cut} Hz)")
    ax.axvline(low_cut, color="green", linestyle="--", linewidth=0.8)
    ax.axvline(high_cut, color="green", linestyle="--", linewidth=0.8)
    ax.set_title("Frequency spectrum", fontsize=11, fontweight="bold")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 0.25)
    ax.grid(alpha=0.3)

    # Correlation recovery
    ax = axes[1, 1]
    if apply_filter:
        corr_raw = np.corrcoef(raw, neural)[0, 1]
        corr_filt = np.corrcoef(filtered, neural)[0, 1]
        bars = ax.bar(["Raw vs true", "Filtered vs true"], [corr_raw, corr_filt],
                      color=["#E74C3C", "#27AE60"], alpha=0.8)
        ax.set_ylim(0, 1)
        ax.set_title(f"Correlation with true neural signal", fontsize=11, fontweight="bold")
        for bar, val in zip(bars, [corr_raw, corr_filt]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{val:.3f}", ha="center", fontsize=11, fontweight="bold")
    else:
        corr_raw = np.corrcoef(raw, neural)[0, 1]
        bars = ax.bar(["Raw vs true"], [corr_raw], color=["#E74C3C"], alpha=0.8)
        ax.set_ylim(0, 1)
        ax.set_title("Correlation with true neural signal", fontsize=11, fontweight="bold")
        ax.text(bars[0].get_x() + bars[0].get_width()/2, bars[0].get_height() + 0.02,
                f"{corr_raw:.3f}", ha="center", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("""
    **Try this:**
    1. With filter OFF: raw signal is dominated by drift + noise. Correlation with true neural signal is poor.
    2. Toggle filter ON: drift and HF noise are removed. The filtered trace tracks the true neural signal closely.
    3. Widen/narrow the pass-band and watch how the spectrum and correlation change.
    4. Set drift to 0 and noise to 0: raw = neural signal → filter doesn't change anything (already clean).
    """)

    with st.expander("📖 Key concepts"):
        st.markdown("""
        - **Band-pass (0.01-0.1 Hz)**: standard for resting-state fMRI. Keeps the BOLD frequency range.
        - **High-pass only (0.01 Hz)**: some prefer this, don't remove high frequencies, let the nuisance regression step handle them.
        - **fslmaths -bptf**: FSL's temporal filter. Arguments are in volumes, not Hz: σ_high = 1/(2 × f_low × TR), σ_low = 1/(2 × f_high × TR).
        - **DCT high-pass**: SPM's approach, models slow drifts as cosine basis functions and regresses them out.
        - **Butterworth vs bptf**: Butterworth is a sharp-edged filter. bptf uses a Gaussian-weighted filter (softer roll-off, less ringing).
        - **Order matters**: filtering BEFORE nuisance regression can reintroduce artefacts (the regressors and data must be filtered the same way).
        - **WAND 3T**: TR=2.0s, Nyquist = 0.25 Hz. Pass-band 0.01-0.1 Hz keeps ~40% of the spectrum.
        """)

    with st.expander("📚 Literature review"):
        st.markdown("""
        **Key papers**

        - Hallquist et al. (2013) demonstrated that filtering the BOLD signal without also filtering the nuisance regressors reintroduces the very artefacts you removed, because the regression operates on "spectrally mismatched" signals. Regressors and data must be filtered identically. [doi:10.1016/j.neuroimage.2013.05.116](https://doi.org/10.1016/j.neuroimage.2013.05.116)
        - Caballero-Gaudes & Reynolds (2017) provided a comprehensive review of denoising methods for BOLD fMRI, including temporal filtering, and noted that the choice of pass-band interacts with TR and with physiological noise structure. [doi:10.1016/j.neuroimage.2016.12.018](https://doi.org/10.1016/j.neuroimage.2016.12.018)
        - Biswal et al. (1995) established that resting-state BOLD fluctuations of interest live predominantly in the 0.01-0.1 Hz band, the empirical basis for the standard pass-band. [doi:10.1002/mrm.1910340409](https://doi.org/10.1002/mrm.1910340409)
        - Bright & Murphy (2015) showed that at short TRs (sub-second), respiratory and cardiac signals alias into the 0.01-0.1 Hz band, meaning band-pass filtering alone is insufficient, motivating additional physiological regression. [doi:10.1016/j.neuroimage.2014.12.012](https://doi.org/10.1016/j.neuroimage.2014.12.012)

        **Dimensions to vary in our analysis**

        | Dimension | Variants | Rationale |
        |---|---|---|
        | Pass-band | 0.01-0.1 Hz (default), 0.008-0.09, 0.01-0.08, HP-only 0.01 Hz, skip | Biswal (1995); standard vs conservative |
        | Filter method | Butterworth (default), bptf/Gaussian, DCT, Fourier notch | Hallquist (2013); roll-off sharpness matters |
        | Apply filter? | yes (default), skip entirely | test impact of no filtering |
        """)

    nav_buttons()

elif step == "7 · Nuisance regression":
    st.title("🧹 Step 7: Nuisance regression")
    st.markdown("""
    Even after motion correction, the BOLD signal is contaminated by
    non-neural sources: head motion residuals, cardiac pulsation, breathing, and scanner
    instability. These confounds inflate functional connectivity estimates.

    The approach is to build a nuisance model from known confound signals (motion parameters,
    WM/CSF time series, etc.) and regress them out. The *residuals* are the cleaned data.
    """)

    st.subheader("🎮 Interactive: cleaning a voxel time series")

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**Select nuisance regressors:**")
        use_6p = st.checkbox("6 motion parameters (3 rot + 3 trans)", value=False, key="nr_6p")
        use_24p = st.checkbox("24P (+ derivatives & squares)", value=False, key="nr_24p")
        use_wm = st.checkbox("White matter mean signal", value=False, key="nr_wm")
        use_csf = st.checkbox("CSF mean signal", value=False, key="nr_csf")
    with c2:
        use_gsr = st.checkbox("Global signal regression (GSR)", value=False, key="nr_gsr")
        use_acompcor = st.checkbox("aCompCor (5 PCs from WM+CSF)", value=False, key="nr_acc")
        neural_freq = st.slider("Neural signal freq (Hz)", 0.02, 0.08, 0.04, 0.005, key="nr_freq")
        confound_strength = st.slider("Confound strength", 0.0, 3.0, 1.5, 0.1, key="nr_str")

    rng = np.random.RandomState(99)
    n_vols = 200
    tr_nr = 2.0
    t_nr = np.arange(n_vols) * tr_nr

    # True neural signal
    neural = np.sin(2 * np.pi * neural_freq * t_nr) + 0.6 * np.sin(2 * np.pi * 0.06 * t_nr + 0.8)

    # Confound signals
    motion_trans = confound_strength * 0.4 * np.sin(2 * np.pi * 0.015 * t_nr + rng.rand() * 6)
    motion_rot = confound_strength * 0.3 * np.cumsum(rng.randn(n_vols)) / n_vols
    wm_sig = confound_strength * 0.5 * np.sin(2 * np.pi * 0.03 * t_nr + 1.5)
    csf_sig = confound_strength * 0.6 * np.sin(2 * np.pi * 0.02 * t_nr + 2.3)
    global_sig = confound_strength * 0.3 * np.sin(2 * np.pi * 0.025 * t_nr + 0.7)
    acomp_sigs = confound_strength * 0.2 * rng.randn(5, n_vols)
    hf_noise = 0.3 * rng.randn(n_vols)
    motion_deriv = confound_strength * 0.2 * np.gradient(motion_trans)
    motion_sq = confound_strength * 0.15 * (motion_trans ** 2 - np.mean(motion_trans ** 2))

    # Composite contaminated signal
    true_confound = motion_trans + motion_rot + wm_sig + csf_sig + global_sig + acomp_sigs.mean(0)
    raw_nr = neural + true_confound + hf_noise

    # Build design matrix based on selected regressors
    regressors = []
    reg_names = []
    if use_6p:
        regressors.extend([motion_trans, motion_rot,
                           0.3 * np.sin(2 * np.pi * 0.01 * t_nr),
                           0.2 * np.cos(2 * np.pi * 0.012 * t_nr),
                           0.25 * np.sin(2 * np.pi * 0.018 * t_nr),
                           0.15 * np.cos(2 * np.pi * 0.009 * t_nr)])
        reg_names.extend(["trans_x", "rot_x", "trans_y", "rot_y", "trans_z", "rot_z"])
    if use_24p:
        regressors.extend([motion_deriv, motion_sq,
                           0.1 * np.gradient(motion_rot),
                           0.1 * motion_rot ** 2])
        reg_names.extend(["trans_x'", "trans_x²", "rot_x'", "rot_x²"])
    if use_wm:
        regressors.append(wm_sig)
        reg_names.append("WM")
    if use_csf:
        regressors.append(csf_sig)
        reg_names.append("CSF")
    if use_gsr:
        regressors.append(global_sig)
        reg_names.append("GSR")
    if use_acompcor:
        for i in range(5):
            regressors.append(acomp_sigs[i])
            reg_names.append(f"aCC_{i+1}")

    # OLS regression
    if regressors:
        X = np.column_stack([np.ones(n_vols)] + [r for r in regressors])
        beta = np.linalg.lstsq(X, raw_nr, rcond=None)[0]
        predicted = X @ beta
        residual = raw_nr - predicted
    else:
        residual = raw_nr.copy()
        predicted = np.zeros(n_vols)

    fig, axes = plt.subplots(2, 2, figsize=(16, 8))

    # Raw vs neural
    ax = axes[0, 0]
    ax.plot(t_nr, raw_nr, "k-", linewidth=0.5, alpha=0.6, label="Raw (contaminated)")
    ax.plot(t_nr, neural, "g-", linewidth=1.2, alpha=0.6, label="True neural")
    ax.set_title("Raw BOLD Signal", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlabel("Time (s)")

    # Design matrix
    ax = axes[0, 1]
    if regressors:
        dm = np.column_stack(regressors)
        # Normalise for display
        dm_norm = (dm - dm.mean(0)) / (dm.std(0) + 1e-10)
        ax.imshow(dm_norm.T, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
        ax.set_yticks(range(len(reg_names)))
        ax.set_yticklabels(reg_names, fontsize=7)
        ax.set_xlabel("Volume")
        ax.set_title(f"Design matrix ({len(reg_names)} regressors)", fontsize=11, fontweight="bold",
                     color="#2980B9")
    else:
        ax.text(0.5, 0.5, "No regressors selected", transform=ax.transAxes,
                ha="center", va="center", fontsize=14, color="gray")
        ax.set_title("Design matrix", fontsize=11, fontweight="bold")

    # Residual
    ax = axes[1, 0]
    ax.plot(t_nr, residual, "b-", linewidth=0.7, label="Residual (cleaned)")
    ax.plot(t_nr, neural, "g--", linewidth=1, alpha=0.5, label="True neural")
    corr_res = np.corrcoef(residual, neural)[0, 1]
    ax.set_title(f"Cleaned signal (r with true = {corr_res:.3f})", fontsize=11, fontweight="bold",
                 color="#27AE60" if corr_res > 0.7 else "#E74C3C")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlabel("Time (s)")

    # Correlation bar
    ax = axes[1, 1]
    corr_raw = np.corrcoef(raw_nr, neural)[0, 1]
    vals = [corr_raw, corr_res]
    labels = ["Raw vs true", "Cleaned vs true"]
    colors = ["#E74C3C", "#27AE60"]
    bars = ax.bar(labels, vals, color=colors, alpha=0.8)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, max(val, 0) + 0.02,
                f"{val:.3f}", ha="center", fontsize=12, fontweight="bold")
    ax.set_ylim(-0.3, 1.0)
    ax.set_title("Signal recovery", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("""
    **Try this:**
    1. Start with all checkboxes OFF, the raw trace is buried in confounds
    2. Enable 6P → some cleaning, correlation improves
    3. Add WM + CSF → more confound variance removed
    4. Add aCompCor → further improvement (data-driven approach)
    5. Try GSR, controversial! Can introduce negative correlations in resting-state data
    """)

    with st.expander("📖 Key concepts"):
        st.markdown("""
        - **6P / 24P**: Volterra expansion of 6 rigid-body motion parameters. 24P = 6 params + their temporal derivatives + squares of both. Captures nonlinear motion effects.
        - **WM / CSF signals**: physiological noise (cardiac, respiratory) is strongest in white matter and CSF. Averaging these creates a noise template.
        - **aCompCor**: PCA on WM+CSF voxels, take the top 5 principal components as regressors. Data-driven, avoids defining a single "mean" signal.
        - **GSR** (Global Signal Regression): regresses out the whole-brain mean. Controversial because it mathematically forces the mean pairwise correlation toward zero, introducing spurious negative correlations.
        - **ICA-AROMA**: automated classification of ICA components as signal vs noise. Used in fMRIPrep.
        - **Partial correlation**: alternative to regression, compute connectivity after partialling out confounds from both ROIs simultaneously.
        - **Pipeline choice matters**: 6P, 24P, 36P, aCompCor, ICA-AROMA, scrubbing, all give different FC matrices. This is a *major* source of multiverse variability.
        """)

    with st.expander("📚 Literature review"):
        st.markdown("""
        **Key papers**

        - Ciric et al. (2017) benchmarked 14 confound-regression strategies and showed that pipeline choice has a larger effect on motion-FC relationships than any other preprocessing step. Some strategies reduce QC-FC correlation to near zero while others leave it largely intact. [doi:10.1016/j.neuroimage.2017.03.020](https://doi.org/10.1016/j.neuroimage.2017.03.020)
        - Power et al. (2012) introduced framewise displacement (FD) and DVARS as quality control metrics and proposed scrubbing (censoring) high-motion volumes. Showed that motion creates distance-dependent FC artefacts. [doi:10.1016/j.neuroimage.2011.10.018](https://doi.org/10.1016/j.neuroimage.2011.10.018)
        - Behzadi et al. (2007) introduced CompCor (anatomical component correction), extracting principal components from WM/CSF voxels as nuisance regressors. The basis for aCompCor used in fMRIPrep. [doi:10.1016/j.neuroimage.2007.04.042](https://doi.org/10.1016/j.neuroimage.2007.04.042)
        - Pruim et al. (2015) introduced ICA-AROMA, which automatically classifies ICA components as signal or noise using spatial and temporal features. Part of fMRIPrep's default pipeline. [doi:10.1016/j.neuroimage.2015.02.064](https://doi.org/10.1016/j.neuroimage.2015.02.064)
        - Murphy et al. (2009) showed that global signal regression mathematically introduces negative correlations, raising concerns about "anti-correlated networks" being artefactual. The GSR debate remains unresolved. [doi:10.1016/j.neuroimage.2008.09.036](https://doi.org/10.1016/j.neuroimage.2008.09.036)
        - Friston et al. (1996) proposed the Volterra expansion of motion parameters (basis of 24P model): 6 params + temporal derivatives + quadratics. [doi:10.1002/mrm.1910350312](https://doi.org/10.1002/mrm.1910350312)
        - Parkes et al. (2018) evaluated the reliability and sensitivity of motion correction pipelines and showed that aggressive strategies (36P, aCompCor+GSR) reduce motion artefacts but at the cost of degrees of freedom and potentially signal. [doi:10.1016/j.neuroimage.2017.12.073](https://doi.org/10.1016/j.neuroimage.2017.12.073)

        **Dimensions to vary in our analysis**

        | Dimension | Variants | Rationale |
        |---|---|---|
        | Strategy | 6P (minimal), 8P (6P+WM/CSF, FSL default), 24P Friston, 36P, aCompCor, ICA-AROMA, aCompCor+ICA-AROMA (fMRIPrep default) | Ciric (2017); this is the highest-sensitivity step |
        | GSR | off (default), on | Murphy (2009); controversial, large effect on FC sign |
        | Scrubbing | none (default), FD > 0.5 mm, FD > 0.2 mm, spike regressors | Power (2012); threshold choice matters |
        """)

    nav_buttons()

elif step == "8 · Parcellation":
    st.title("🗺️ Step 8: Parcellation")
    st.markdown("""
    A standard fMRI volume has ~200,000 brain voxels. Computing pairwise
    connectivity between all voxels yields a 200K x 200K matrix, which is basically unmanageable.

    So instead we group voxels into *parcels* (brain regions) using an atlas, then average the
    time series within each parcel. A 200-parcel atlas gives a 200x200 connectivity matrix.
    """)

    st.subheader("🎮 Interactive: from voxels to parcels")

    c1, c2 = st.columns([1, 1])
    with c1:
        n_parcels = st.select_slider("Number of parcels",
                                     options=[10, 50, 100, 200, 400, 1000],
                                     value=200, key="parc_n")
        atlas_choice = st.radio("Atlas scheme",
                                ["Schaefer (cortical)", "AAL (anatomical)", "Random (Voronoi)"],
                                horizontal=True, key="parc_atlas")
    with c2:
        show_timeseries = st.checkbox("Show parcel time series", value=True, key="parc_ts")
        highlight_parcel = st.slider("Highlight parcel #", 1, min(n_parcels, 20), 1, key="parc_hi")

    # Create a stylised 2D brain with parcellation
    n = 100
    yy, xx = np.mgrid[-1:1:complex(n), -1:1:complex(n)]
    brain_mask = (xx**2 + (yy * 1.1)**2) < 0.7

    # Generate parcellation
    rng_p = np.random.RandomState(n_parcels + ord(atlas_choice[0]))

    if atlas_choice == "Random (Voronoi)":
        # Voronoi-like parcellation
        seeds_x = rng_p.uniform(-0.8, 0.8, n_parcels)
        seeds_y = rng_p.uniform(-0.8, 0.8, n_parcels)
    elif atlas_choice == "Schaefer (cortical)":
        # Semi-structured: 7 networks distributed across brain
        angles = np.linspace(0, 2 * np.pi, n_parcels, endpoint=False)
        radii = rng_p.uniform(0.1, 0.7, n_parcels)
        seeds_x = radii * np.cos(angles) + rng_p.randn(n_parcels) * 0.05
        seeds_y = radii * np.sin(angles) * 0.9 + rng_p.randn(n_parcels) * 0.05
    else:  # AAL
        # Grid-like
        side = int(np.ceil(np.sqrt(n_parcels)))
        gx = np.linspace(-0.7, 0.7, side)
        gy = np.linspace(-0.7, 0.7, side)
        gxx, gyy = np.meshgrid(gx, gy)
        seeds_x = gxx.ravel()[:n_parcels] + rng_p.randn(n_parcels) * 0.05
        seeds_y = gyy.ravel()[:n_parcels] + rng_p.randn(n_parcels) * 0.05

    # Assign each brain voxel to nearest seed
    parcel_map = np.full((n, n), -1, dtype=int)
    for i in range(n):
        for j in range(n):
            if brain_mask[i, j]:
                distances = (seeds_x - xx[i, j])**2 + (seeds_y - yy[i, j])**2
                parcel_map[i, j] = np.argmin(distances) % n_parcels

    # Generate simulated parcel time series
    n_t = 100
    tr_p = 2.0
    t_p = np.arange(n_t) * tr_p
    parcel_ts = rng_p.randn(n_parcels, n_t) * 0.3

    # Add some structure: parcels in same "network" are correlated
    n_networks = 7
    for p in range(n_parcels):
        net = p % n_networks
        freq = 0.03 + net * 0.01
        parcel_ts[p] += np.sin(2 * np.pi * freq * t_p + rng_p.rand() * 3)

    # Highlight the selected parcel
    highlight_mask = parcel_map == (highlight_parcel - 1)

    fig_rows = 2 if show_timeseries else 1
    fig, axes = plt.subplots(fig_rows, 2, figsize=(14, 5 * fig_rows))
    if fig_rows == 1:
        axes = [axes]

    # Parcellation map
    ax = axes[0][0]
    cmap = plt.cm.get_cmap("tab20", min(n_parcels, 20))
    display_map = np.ma.masked_where(~brain_mask, parcel_map % 20)  # colour cycling for display
    ax.imshow(display_map, cmap=cmap, interpolation="nearest")
    # Highlight border
    if highlight_mask.any():
        from scipy.ndimage import binary_erosion
        border = highlight_mask & ~binary_erosion(highlight_mask)
        by, bx = np.where(border)
        ax.scatter(bx, by, c="white", s=2, zorder=5)
    ax.set_title(f"Parcellation ({n_parcels} parcels)\n{atlas_choice}",
                 fontsize=11, fontweight="bold")
    ax.axis("off")

    # Voxels in the highlighted parcel
    ax = axes[0][1]
    highlight_display = np.zeros((n, n, 3))
    highlight_display[brain_mask] = [0.2, 0.2, 0.25]
    highlight_display[highlight_mask] = [1.0, 0.4, 0.1]
    ax.imshow(highlight_display)
    n_voxels_in_parcel = highlight_mask.sum()
    ax.set_title(f"Parcel #{highlight_parcel}\n({n_voxels_in_parcel} voxels → 1 time series)",
                 fontsize=11, fontweight="bold", color="#E67E22")
    ax.axis("off")

    if show_timeseries:
        # Parcel time series
        ax = axes[1][0]
        for p in range(min(5, n_parcels)):
            alpha = 1.0 if p == (highlight_parcel - 1) else 0.3
            lw = 2 if p == (highlight_parcel - 1) else 0.5
            ax.plot(t_p, parcel_ts[p], linewidth=lw, alpha=alpha, label=f"Parcel {p+1}")
        ax.set_title("Parcel time series (first 5 parcels)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Time (s)")
        ax.legend(fontsize=7, ncol=5)
        ax.grid(alpha=0.3)

        # Full correlation matrix
        ax = axes[1][1]
        corr_mat = np.corrcoef(parcel_ts)
        im = ax.imshow(corr_mat, cmap="RdBu_r", vmin=-1, vmax=1, origin="lower")
        ax.set_title(f"Parcel correlation ({n_parcels}×{n_parcels})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Parcel")
        ax.set_ylabel("Parcel")
        plt.colorbar(im, ax=ax, shrink=0.8)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Total brain voxels", f"{brain_mask.sum():,}")
    with m2:
        st.metric("Parcels", f"{n_parcels}")
    with m3:
        avg_vox = brain_mask.sum() / max(n_parcels, 1)
        st.metric("Avg voxels/parcel", f"{avg_vox:.0f}")

    st.markdown("""
    **Try this:**
    1. Switch between 10 and 1000 parcels, see how region sizes change
    2. Compare atlas schemes, AAL is grid-like (anatomical landmarks), Schaefer is network-based
    3. Highlight different parcels, see how voxel-to-parcel averaging reduces dimensionality
    4. Look at the mini correlation matrix, parcels in the same network are correlated
    """)

    with st.expander("📖 Key concepts"):
        st.markdown("""
        - **Schaefer et al. 2018**: 100-1000 parcel atlases based on functional boundaries. Our default: 200 parcels x 7 networks.
        - **AAL** (Automated Anatomical Labeling): 116 regions based on anatomical gyri/sulci. Widely used but doesn't respect functional boundries.
        - **Glasser HCP**: 360 regions from the Human Connectome Project multimodal atlas. Highest quality but requires HCP-style preprocessing.
        - **Resolution tradeoff**: more parcels gives finer spatial detail but noisier (fewer voxels averaged per parcel). Fewer parcels are smoother but lose spatial specificity.
        - **Network structure**: the 7-network model (Yeo et al.): Visual, Somatomotor, Dorsal Attention, Ventral Attention, Limbic, Frontoparietal, Default Mode.
        - **Averaging**: each parcel's time series = mean of all voxel time series within it. This dramatically boosts SNR (sqrt(N) voxels improvement).
        """)

    with st.expander("📚 Literature review"):
        st.markdown("""
        **Key papers**

        - Schaefer et al. (2018) introduced a family of functional parcellations (100-1000 regions) derived from resting-state data, currently the most popular choice for FC analyses. Our default: 200 parcels, 7-network assignment. [doi:10.1093/cercor/bhx179](https://doi.org/10.1093/cercor/bhx179)
        - Glasser et al. (2016) produced the HCP multi-modal parcellation (360 regions) using myelin maps, thickness, rfMRI, and tfMRI. The gold standard but best suited to HCP-style preprocessing. [doi:10.1038/nature18933](https://doi.org/10.1038/nature18933)
        - Arslan et al. (2018) systematically compared 30+ parcellation methods and showed that atlas choice has a large effect on downstream connectivity metrics, sometimes larger than the effect of preprocessing. [doi:10.1016/j.neuroimage.2017.04.014](https://doi.org/10.1016/j.neuroimage.2017.04.014)
        - Gordon et al. (2016) used boundary-mapping on resting-state data to generate a cortical parcellation (333 regions) that captures individual-level network boundaries. [doi:10.1093/cercor/bhu239](https://doi.org/10.1093/cercor/bhu239)
        - Craddock et al. (2012) introduced spatially constrained spectral clustering for whole-brain parcellation, generating 200-1000 parcels with high within-parcel homogeneity. [doi:10.1002/hbm.21333](https://doi.org/10.1002/hbm.21333)
        - Eickhoff et al. (2018) reviewed parcellation approaches (anatomical, functional, multimodal) and argued that no single atlas is universally optimal, so testing multiple is essential. [doi:10.1038/s41583-018-0071-7](https://doi.org/10.1038/s41583-018-0071-7)
        - Rolls et al. (2020) described AAL3, an updated anatomical atlas (170 regions) that adds subcortical and cerebellar parcels. Widely used in clinical studies. [doi:10.1016/j.neuroimage.2019.116189](https://doi.org/10.1016/j.neuroimage.2019.116189)
        - Desikan et al. (2006) introduced the Desikan-Killiany atlas (68 cortical regions) based on gyral anatomy. Still used as a baseline anatomical parcellation. [doi:10.1016/j.neuroimage.2006.01.021](https://doi.org/10.1016/j.neuroimage.2006.01.021)

        **Dimensions to vary in our analysis**

        | Dimension | Variants | Rationale |
        |---|---|---|
        | Atlas | Schaefer 100/200/400/1000, Glasser 360, AAL3, Gordon 333, Desikan-Killiany, Craddock 200 | Arslan (2018); atlas choice is a major multiverse axis |
        | Extraction method | mean (default), eigenvariate (1st PC) | eigenvariate captures more variance but is less interpretable |
        | Resolution | 100 to 1000 parcels | Schaefer (2018); tradeoff between spatial precision and SNR |
        """)

    nav_buttons()

elif step == "9 · Connectivity metric":
    st.title("🔗 Step 9: Connectivity metric")
    st.markdown("""
    The goal here is to quantify the strength of communication between brain regions.

    For each pair of parcels we compute a similarity metric between their
    time series. The result is a symmetric connectivity matrix, the "connectome".
    """)

    st.subheader("🎮 Interactive: building a connectivity matrix")

    c1, c2 = st.columns([1, 1])
    with c1:
        metric = st.radio("Connectivity metric",
                          ["Pearson correlation", "Spearman correlation", "Partial correlation"],
                          key="conn_metric")
        fisher_z = st.checkbox("Apply Fisher-z transform", value=False, key="conn_fz")
    with c2:
        n_rois = st.slider("Number of ROIs", 5, 30, 15, 1, key="conn_n")
        noise_conn = st.slider("Noise level", 0.0, 2.0, 0.5, 0.1, key="conn_noise")
        pair_a = st.slider("Highlight ROI A", 1, max(n_rois, 2), 1, key="conn_a")
        pair_b = st.slider("Highlight ROI B", 1, max(n_rois, 2), min(2, n_rois), key="conn_b")

    from scipy.stats import spearmanr

    rng_c = np.random.RandomState(42)
    n_t_c = 150
    tr_c = 2.0
    t_c = np.arange(n_t_c) * tr_c

    # Generate structured time series (3 latent networks)
    n_nets = 3
    latent = np.zeros((n_nets, n_t_c))
    for i in range(n_nets):
        latent[i] = np.sin(2 * np.pi * (0.03 + i * 0.015) * t_c + rng_c.rand() * 4)

    roi_ts = np.zeros((n_rois, n_t_c))
    network_labels = np.zeros(n_rois, dtype=int)
    for r in range(n_rois):
        net = r % n_nets
        network_labels[r] = net
        roi_ts[r] = latent[net] + noise_conn * rng_c.randn(n_t_c)

    # Compute connectivity matrix
    if metric == "Pearson correlation":
        conn = np.corrcoef(roi_ts)
    elif metric == "Spearman correlation":
        conn, _ = spearmanr(roi_ts.T)
        if conn.ndim == 0:
            conn = np.array([[1.0, conn], [conn, 1.0]])
    else:  # Partial correlation
        # Use precision matrix
        cov = np.cov(roi_ts)
        try:
            prec = np.linalg.inv(cov + np.eye(n_rois) * 1e-6)
            d = np.sqrt(np.diag(prec))
            conn = -prec / np.outer(d, d)
            np.fill_diagonal(conn, 1.0)
        except np.linalg.LinAlgError:
            conn = np.corrcoef(roi_ts)

    # Fisher-z transform
    conn_display = conn.copy()
    if fisher_z:
        conn_display = np.arctanh(np.clip(conn_display, -0.9999, 0.9999))
        np.fill_diagonal(conn_display, 0)

    # Get the pair value
    ia, ib = pair_a - 1, pair_b - 1
    pair_val = conn_display[ia, ib] if ia != ib else 1.0

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Connectivity matrix
    ax = axes[0]
    vmax = max(abs(conn_display[~np.eye(n_rois, dtype=bool)].max()),
               abs(conn_display[~np.eye(n_rois, dtype=bool)].min()))
    if fisher_z:
        im = ax.imshow(conn_display, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
    else:
        im = ax.imshow(conn_display, cmap="RdBu_r", vmin=-1, vmax=1, origin="lower")
    # Highlight selected pair
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((ib - 0.5, ia - 0.5), 1, 1, fill=False, edgecolor="lime", linewidth=2))
    ax.add_patch(Rectangle((ia - 0.5, ib - 0.5), 1, 1, fill=False, edgecolor="lime", linewidth=2))
    ax.set_title(f"Connectivity matrix ({metric})\n{'Fisher-z' if fisher_z else 'raw'}",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("ROI")
    ax.set_ylabel("ROI")
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Pair scatter
    ax = axes[1]
    ax.scatter(roi_ts[ia], roi_ts[ib], alpha=0.4, s=15, c="#3498DB")
    # Fit line
    z = np.polyfit(roi_ts[ia], roi_ts[ib], 1)
    x_line = np.linspace(roi_ts[ia].min(), roi_ts[ia].max(), 100)
    ax.plot(x_line, np.polyval(z, x_line), "r-", linewidth=2)
    ax.set_xlabel(f"ROI {pair_a}", fontsize=11)
    ax.set_ylabel(f"ROI {pair_b}", fontsize=11)
    raw_r = np.corrcoef(roi_ts[ia], roi_ts[ib])[0, 1]
    ax.set_title(f"ROI {pair_a} vs ROI {pair_b}\nr = {raw_r:.3f}" +
                 (f" → z = {pair_val:.3f}" if fisher_z else ""),
                 fontsize=11, fontweight="bold")
    ax.grid(alpha=0.3)

    # Paired time series
    ax = axes[2]
    ax.plot(t_c, roi_ts[ia], "-", linewidth=1, label=f"ROI {pair_a} (net {network_labels[ia]+1})",
            color="#E74C3C")
    ax.plot(t_c, roi_ts[ib], "-", linewidth=1, label=f"ROI {pair_b} (net {network_labels[ib]+1})",
            color="#3498DB")
    ax.set_title("Time series comparison", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Metrics row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Matrix size", f"{n_rois} × {n_rois}")
    with m2:
        st.metric("Unique edges", f"{n_rois * (n_rois - 1) // 2}")
    with m3:
        st.metric(f"ROI {pair_a}-{pair_b}", f"{pair_val:.3f}")
    with m4:
        same_net = "Yes ✅" if network_labels[ia] == network_labels[ib] else "No ❌"
        st.metric("Same network?", same_net)

    st.markdown("""
    **Try this:**
    1. Pick two ROIs from the *same* network (e.g., 1 & 4) → high correlation
    2. Pick two from *different* networks (e.g., 1 & 2) → low/no correlation
    3. Increase noise → correlations shrink, matrix gets noisy
    4. Toggle Fisher-z → values spread out (especially near ±1), making them more normally distributed
    5. Switch to partial correlation → only *direct* connections survive; indirect ones shrink
    """)

    with st.expander("📖 Key concepts"):
        st.markdown("""
        - **Pearson's r**: most common. Measures linear association. Range [-1, 1]. Assumes Gaussian.
        - **Spearman's ρ**: rank-based. More robust to outliers. Often similar to Pearson for fMRI.
        - **Partial correlation**: removes shared variance from all other ROIs. Highlights *direct* connections. Requires regularisation for large matrices (Ledoit-Wolf shrinkage).
        - **Fisher-z transform**: z = arctanh(r). Maps r from (-1,1) to (-inf, +inf). Makes the sampling distribution approximately Gaussian so its valid for t-tests and group comparisons.
        - **Tangent**: advanced metric from Varoquaux et al., works on the tangent space of the SPD manifold. Used by nilearn's ConnectivityMeasure.
        - **Thresholding**: often keep only top X% of connections or apply FDR correction. Creates binary or weighted sparse graphs.
        - **Pipeline impact**: choice of metric (Pearson, partial, tangent), Fisher-z (yes/no), parcellation (200 vs 400), and thresholding all affect the final network. A key multiverse axis.
        """)

    with st.expander("📚 Literature review"):
        st.markdown("""
        **Key papers**

        - Smith et al. (2011) compared 7 network modelling methods (full correlation, partial correlation, regularised inverse covariance, Bayes nets, etc.) on simulated and real fMRI data and showed that partial correlation outperforms Pearson for recovering direct connections. [doi:10.1016/j.neuroimage.2010.08.063](https://doi.org/10.1016/j.neuroimage.2010.08.063)
        - Pervaiz et al. (2020) evaluated connectivity metrics in the context of brain-behaviour prediction and found that the choice of metric (Pearson, partial, tangent, etc.) matters as much as the choice of parcellation for predictive accuracy. [doi:10.1016/j.neuroimage.2020.116604](https://doi.org/10.1016/j.neuroimage.2020.116604)
        - Varoquaux et al. (2010) introduced the tangent-space metric for comparing covariance matrices, which operates on the manifold of symmetric positive-definite matrices. Used by nilearn's ConnectivityMeasure. [doi:10.1007/978-3-642-15705-9_25](https://doi.org/10.1007/978-3-642-15705-9_25)
        - Friedman et al. (2008) introduced the graphical lasso for sparse inverse covariance estimation, the basis for L1-regularised partial correlation in FC analyses. [doi:10.1093/biostatistics/kxm045](https://doi.org/10.1093/biostatistics/kxm045)
        - Ledoit & Wolf (2004) proposed the shrinkage estimator for covariance matrices, widely used for regularised partial correlation when the number of ROIs exceeds the number of time points. [doi:10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/S0047-259X(03)00096-4)
        - Finn et al. (2015) showed that FC matrices are individually identifiable ("fingerprinting"), establishing fingerprinting accuracy as a key global quality metric for preprocessing pipelines. [doi:10.1038/nn.4135](https://doi.org/10.1038/nn.4135)

        **Dimensions to vary in our analysis**

        | Dimension | Variants | Rationale |
        |---|---|---|
        | Metric | Pearson + Fisher-z (default), Pearson without Fisher-z, partial correlation, L2-regularised partial, L1 sparse inverse (graphical lasso), mutual information, wavelet coherence, tangent embedding | Smith (2011), Pervaiz (2020); metric choice is a major multiverse axis |
        | Fisher-z | on (default), off | affects distributional properties for group statistics |
        """)

    nav_buttons()
