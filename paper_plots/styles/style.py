"""Shared visual rules for every paper figure.

Same idea as EveNet_Result_Plot/plot_styles/style.py: one place for colors, display names,
line styles and markers, so a method looks identical in every figure. Change a color here
and every figure follows.

Colors come from the EveNet palette (BASE_MODEL_COLORS in EveNet_Result_Plot):
  Nominal #0072B2, SSL #D55E00, Scratch #E69F00, Ref. #9A9A9A, XGBoost #009E73,
  TabPFN #CC79A7, Sup(Cls) #56B4E9.
EveNet's "Ablation" blue-grey #3E5F78 is not used: it fails the chroma floor (reads as gray
next to the pretrained gray). The six method colors below pass the dataviz palette validator
(lightness, chroma, normal-vision separation); the closest colorblind pair needs the
redundant line style / marker encoding, which METHOD_LINESTYLES and METHOD_MARKERS provide.
"""

BASE_COLORS = {
    "blue": "#0072B2",        # EveNet Nominal
    "sky": "#56B4E9",         # EveNet Sup(Cls)
    "green": "#009E73",       # EveNet XGBoost
    "orange": "#E69F00",      # EveNet Scratch
    "pink": "#CC79A7",        # EveNet TabPFN
    "vermilion": "#D55E00",   # EveNet SSL
    "gray": "#9A9A9A",        # EveNet Ref.
    "black": "#000000",
}

# ---- methods (internal key -> color / display name / style) -----------------------------
METHOD_COLORS = {
    "pretrained": BASE_COLORS["gray"],
    "dgpo_hybrid": BASE_COLORS["blue"],        # nominal
    "dgpo_truth": BASE_COLORS["sky"],
    "dgpo_classifier": BASE_COLORS["green"],
    "pidm_p4": BASE_COLORS["orange"],
    "pidm_classifier": BASE_COLORS["pink"],
    "pidm_hybrid": BASE_COLORS["vermilion"],
    "mc": BASE_COLORS["black"],
}

METHOD_PRETTY = {
    "diffusion_scratch": "Diffusion from scratch",
    "pretrained": "Pretrained",
    "dgpo_hybrid": "DGPO 30/70 hybrid",
    "dgpo_truth": "DGPO truth only",
    "dgpo_classifier": "DGPO classifier only",
    "pidm_p4": r"PIDM p4 only ($\lambda=0.01$)",
    "pidm_classifier": "PIDM classifier only",
    "pidm_hybrid": "PIDM hybrid",
    "mc": "MC neutrino reference",
}

# DGPO solid, PIDM dashed; reference dashed black.
METHOD_LINESTYLES = {
    "pretrained": "-", "dgpo_hybrid": "-", "dgpo_truth": "-", "dgpo_classifier": "-",
    "pidm_p4": "--", "pidm_classifier": "--", "pidm_hybrid": "--", "mc": "--",
}
# marker = reward / loss content: hybrid o, truth or p4 s, classifier ^
METHOD_MARKERS = {
    "dgpo_hybrid": "o", "dgpo_truth": "s", "dgpo_classifier": "^",
    "pidm_hybrid": "o", "pidm_p4": "s", "pidm_classifier": "^",
}

# ---- observables ---------------------------------------------------------------------------
TTBAR_UNFOLD_LABELS = {
    "pt_t1": r"Leading top $p_T$",
    "pt_t2": r"Subleading top $p_T$",
    "pt_tt": r"$t\bar{t}$ $p_T$",
    "y_tt": r"$t\bar{t}$ rapidity",
    "dphi_ll": r"$|\Delta\phi_{\ell\ell}|/\pi$",
}
TTBAR_UNFOLD_SHORT = {
    "pt_t1": r"$p_T^{t_1}$", "pt_t2": r"$p_T^{t_2}$", "pt_tt": r"$p_T^{t\bar{t}}$",
    "y_tt": r"$y_{t\bar{t}}$", "dphi_ll": r"$|\Delta\phi_{\ell\ell}|/\pi$",
}
TTBAR_DIST_LABELS = {
    "nu_pt": r"Neutrino $p_T$ [GeV]",
    "nu_eta": r"Neutrino $\eta$",
    "nu_phi": r"Neutrino $\phi$ [rad]",
    "top_mass": r"Reconstructed top mass [GeV]",
}
TTBAR_DIST_SHORT = {"nu_pt": r"$p_T^{\nu}$", "nu_eta": r"$\eta^{\nu}$", "nu_phi": r"$\phi^{\nu}$",
                    "top_mass": r"$m_t$"}

TAU_B = ["B_An", "B_Ar", "B_Ak", "B_Bn", "B_Br", "B_Bk"]
TAU_C = ["C_nn", "C_nr", "C_nk", "C_rn", "C_rr", "C_rk", "C_kn", "C_kr", "C_kk"]


def tau_label(name: str) -> str:
    """B_An -> $B^{A}_{n}$, C_nr -> $C_{nr}$."""
    kind, idx = name.split("_")
    if kind == "B":
        return rf"$B^{{{idx[0]}}}_{{{idx[1]}}}$"
    return rf"$C_{{{idx}}}$"


# ---- physical sizes --------------------------------------------------------------------------
MM = 1 / 25.4
SINGLE_COLUMN = 88 * MM     # inches
DOUBLE_COLUMN = 180 * MM

# Diverging scorecard colors (negative = worse, positive = better), neutral gray midpoint.
SCORE_NEG = "#A6513A"
SCORE_MID = "#F4F4F2"
SCORE_POS = "#1F7F74"
