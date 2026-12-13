import warnings
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import ShuffleSplit, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ---------------------------------------------------------------------------
# Page config & subtle custom styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Bias-Variance & Regularization Explorer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .verdict-box {
        padding: 1rem 1.25rem;
        border-radius: 0.75rem;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .verdict-bias {
        background-color: rgba(245, 158, 11, 0.12);
        border-color: #f59e0b;
    }
    .verdict-variance {
        background-color: rgba(239, 68, 68, 0.12);
        border-color: #ef4444;
    }
    .verdict-good {
        background-color: rgba(16, 185, 129, 0.12);
        border-color: #10b981;
    }
    .verdict-title {
        font-size: 1.2rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .verdict-sub {
        font-size: 0.95rem;
        opacity: 0.9;
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Presets ("aha" in 5 seconds)
# ---------------------------------------------------------------------------
PRESETS = {
    "Overfitting (High Variance)": {
        "degree": 15,
        "reg_type": "None",
        "alpha_exp": -2.0,
        "l1_ratio": 0.5,
        "noise": 0.30,
        "n_train": 22,
        "true_fn": "Sine Wave",
        "caption": "Degree 15 with only 22 noisy points and no regularization chases every bump.",
    },
    "Underfitting (High Bias)": {
        "degree": 1,
        "reg_type": "None",
        "alpha_exp": -2.0,
        "l1_ratio": 0.5,
        "noise": 0.25,
        "n_train": 45,
        "true_fn": "Sine Wave",
        "caption": "A straight line (degree 1) cannot bend to match the underlying wave.",
    },
    "Good Fit (Sweet Spot)": {
        "degree": 5,
        "reg_type": "None",
        "alpha_exp": -2.0,
        "l1_ratio": 0.5,
        "noise": 0.25,
        "n_train": 45,
        "true_fn": "Sine Wave",
        "caption": "Enough flexibility to track the true curve without memorizing random noise.",
    },
    "Lasso Sparsity Magic": {
        "degree": 15,
        "reg_type": "Lasso",
        "alpha_exp": -1.8,  # ~0.0158
        "l1_ratio": 0.5,
        "noise": 0.30,
        "n_train": 25,
        "true_fn": "Sine Wave",
        "caption": "Degree 15, but Lasso zeroes out 11 of 15 terms automatically and rescues the fit.",
    },
    "Ridge Shrinkage": {
        "degree": 15,
        "reg_type": "Ridge",
        "alpha_exp": -0.2,  # ~0.631
        "l1_ratio": 0.5,
        "noise": 0.30,
        "n_train": 25,
        "true_fn": "Sine Wave",
        "caption": "Degree 15, but Ridge smoothly shrinks all 15 weights toward zero without deleting any.",
    },
    "Over-Regularized (Bias)": {
        "degree": 15,
        "reg_type": "Lasso",
        "alpha_exp": 0.3,  # ~2.0
        "l1_ratio": 0.5,
        "noise": 0.25,
        "n_train": 40,
        "true_fn": "Sine Wave",
        "caption": "Too much penalty forces almost every coefficient to zero -> back to underfitting!",
    },
}

DEFAULT_PRESET = "Overfitting (High Variance)"


def init_state():
    defaults = PRESETS[DEFAULT_PRESET]
    if "active_preset" not in st.session_state:
        st.session_state.active_preset = DEFAULT_PRESET
    for key in ("degree", "reg_type", "alpha_exp", "l1_ratio", "noise", "n_train", "true_fn"):
        if key not in st.session_state:
            st.session_state[key] = defaults[key]
    if "seed" not in st.session_state:
        st.session_state.seed = 42


def apply_preset(name: str):
    cfg = PRESETS[name]
    st.session_state.active_preset = name
    for key in ("degree", "reg_type", "alpha_exp", "l1_ratio", "noise", "n_train", "true_fn"):
        st.session_state[key] = cfg[key]


def mark_custom():
    st.session_state.active_preset = "Custom"


# ---------------------------------------------------------------------------
# True functions & data generation
# ---------------------------------------------------------------------------
TRUE_FUNCTIONS = {
    "Sine Wave": lambda x: np.sin(1.5 * np.pi * x),
    "Polynomial + Ripple": lambda x: 0.8 * x**3 - 0.6 * x + 0.35 * np.cos(2.5 * np.pi * x),
    "Step-like Sigmoid": lambda x: np.tanh(4.0 * x) - 0.3 * x,
}


def generate_data(fn_name: str, n_train: int, noise_std: float, seed: int):
    rng = np.random.default_rng(seed)
    fn = TRUE_FUNCTIONS[fn_name]

    x_train = np.sort(rng.uniform(-1.0, 1.0, size=n_train))
    y_train = fn(x_train) + rng.normal(0.0, noise_std, size=n_train)

    # Fixed larger validation set (separate seed offset) so validation error
    # cleanly reflects generalization rather than small-sample split luck.
    val_rng = np.random.default_rng(seed + 10_000)
    x_val = np.sort(val_rng.uniform(-1.0, 1.0, size=200))
    y_val = fn(x_val) + val_rng.normal(0.0, noise_std, size=200)

    return x_train.reshape(-1, 1), y_train, x_val.reshape(-1, 1), y_val


def make_estimator(degree: int, reg_type: str, alpha: float, l1_ratio: float) -> Pipeline:
    if reg_type == "None" or alpha == 0.0:
        regressor = LinearRegression()
    elif reg_type == "Ridge":
        regressor = Ridge(alpha=alpha)
    elif reg_type == "Lasso":
        regressor = Lasso(alpha=alpha, max_iter=25_000, tol=1e-4)
    elif reg_type == "Elastic Net":
        regressor = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=25_000, tol=1e-4)
    else:
        raise ValueError(f"Unknown regularization type: {reg_type}")

    return Pipeline(
        [
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scaler", StandardScaler()),
            ("reg", regressor),
        ]
    )


def diagnose_fit(
    train_mse: float,
    val_mse: float,
    noise_std: float,
    degree: int,
    reg_type: str,
    alpha: float,
    n_zeroed: int,
):
    noise_floor = noise_std**2
    high_error_threshold = max(2.2 * noise_floor, 0.075)
    gap = val_mse - train_mse

    # Overfitting: validation error is noticeably higher than both train error and noise floor
    if val_mse > max(2.1 * max(train_mse, 1e-4), train_mse + 0.07) and val_mse > max(
        1.7 * noise_floor, 0.035
    ):
        return (
            "verdict-variance",
            "High variance: you're overfitting",
            (
                f"Training MSE ({train_mse:.3f}) is much lower than validation MSE ({val_mse:.3f}). "
                "The curve is chasing random noise in the training points. "
                "Try lowering the degree, enabling Ridge/Lasso regularization, or increasing training points."
            ),
        )

    # Underfitting: both train and validation error stay high above the noise floor
    if train_mse > high_error_threshold and val_mse > high_error_threshold:
        extra = ""
        if reg_type in ("Lasso", "Elastic Net") and n_zeroed == degree:
            extra = " (Regularization has shrunk every feature to zero!)"
        elif reg_type != "None" and alpha > 0.5:
            extra = " (Regularization strength may be too high.)"
        return (
            "verdict-bias",
            "High bias: underfitting",
            (
                f"Both training MSE ({train_mse:.3f}) and validation MSE ({val_mse:.3f}) remain high "
                f"compared to the noise floor (~{noise_floor:.3f}).{extra} "
                "Try increasing polynomial degree or reducing regularization strength."
            ),
        )

    return (
        "verdict-good",
        "Good fit",
        (
            f"Training MSE ({train_mse:.3f}) and validation MSE ({val_mse:.3f}) are both close to "
            f"the irreducible noise floor (~{noise_floor:.3f}). The model captures the signal without chasing noise."
        ),
    )


# ---------------------------------------------------------------------------
# Cached heavy computations for smooth interactive sliders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def compute_degree_curve(
    fn_name: str,
    n_train: int,
    noise_std: float,
    seed: int,
    reg_type: str,
    alpha: float,
    l1_ratio: float,
    max_degree: int = 20,
):
    X_train, y_train, X_val, y_val = generate_data(fn_name, n_train, noise_std, seed)
    degrees = list(range(1, max_degree + 1))
    train_errors = []
    val_errors = []

    for d in degrees:
        pipe = make_estimator(d, reg_type, alpha, l1_ratio)
        pipe.fit(X_train, y_train)
        train_errors.append(mean_squared_error(y_train, pipe.predict(X_train)))
        val_errors.append(mean_squared_error(y_val, pipe.predict(X_val)))

    return degrees, train_errors, val_errors


@st.cache_data(show_spinner=False)
def compute_learning_curve_data(
    fn_name: str,
    n_train: int,
    noise_std: float,
    seed: int,
    degree: int,
    reg_type: str,
    alpha: float,
    l1_ratio: float,
):
    rng = np.random.default_rng(seed + 5_000)
    fn = TRUE_FUNCTIONS[fn_name]

    # Build a pool large enough to evaluate up to max(n_train, 100) training points
    # alongside a 100-point held-out test split inside ShuffleSplit.
    max_curve_n = max(n_train, 100)
    val_size = 100
    X_pool = rng.uniform(-1.0, 1.0, size=(max_curve_n + val_size, 1))
    y_pool = fn(X_pool[:, 0]) + rng.normal(0.0, noise_std, size=max_curve_n + val_size)

    min_size = max(5, min(degree + 1, 12)) if reg_type == "None" else 6
    min_size = min(min_size, max_curve_n - 5)

    raw_sizes = np.linspace(min_size, max_curve_n, 10)
    train_sizes_abs = np.unique(
        np.clip(np.append(np.round(raw_sizes), n_train).astype(int), 5, max_curve_n)
    )

    pipe = make_estimator(degree, reg_type, alpha, l1_ratio)
    cv = ShuffleSplit(n_splits=8, test_size=val_size, random_state=seed)

    sizes, train_scores, val_scores = learning_curve(
        pipe,
        X_pool,
        y_pool,
        train_sizes=train_sizes_abs,
        cv=cv,
        scoring="neg_mean_squared_error",
        n_jobs=1,
    )

    train_mse_mean = -np.mean(train_scores, axis=1)
    val_mse_mean = -np.mean(val_scores, axis=1)
    train_mse_std = np.std(-train_scores, axis=1)
    val_mse_std = np.std(-val_scores, axis=1)

    return sizes, train_mse_mean, val_mse_mean, train_mse_std, val_mse_std


# ---------------------------------------------------------------------------
# App UI
# ---------------------------------------------------------------------------
init_state()

st.title("Bias-Variance & Regularization Explorer")
st.caption(
    "Watch underfitting, overfitting, learning curves, and Lasso/Ridge weight shrinkage live."
)

# Quick 5-second preset bar at the top
st.markdown("**5-Second Presets** — click any scenario for an instant *aha* moment:")
preset_cols = st.columns(len(PRESETS))
for idx, (preset_name, preset_cfg) in enumerate(PRESETS.items()):
    is_active = st.session_state.active_preset == preset_name
    btn_type = "primary" if is_active else "secondary"
    if preset_cols[idx].button(
        preset_name,
        key=f"preset_{idx}",
        type=btn_type,
        width="stretch",
        help=preset_cfg["caption"],
    ):
        apply_preset(preset_name)
        st.rerun()

if st.session_state.active_preset in PRESETS:
    st.info(PRESETS[st.session_state.active_preset]["caption"])

# Sidebar controls
with st.sidebar:
    st.header("Model & Data Controls")

    degree = st.slider(
        "Polynomial Degree",
        min_value=1,
        max_value=20,
        key="degree",
        on_change=mark_custom,
        help="Higher degree = more flexible curve = lower bias, higher variance.",
    )

    reg_type = st.radio(
        "Regularization Type",
        options=["None", "Ridge", "Lasso", "Elastic Net"],
        key="reg_type",
        on_change=mark_custom,
        horizontal=True,
    )

    alpha_exp = st.slider(
        "Regularization Strength (log₁₀ α)",
        min_value=-4.0,
        max_value=1.5,
        step=0.1,
        key="alpha_exp",
        on_change=mark_custom,
        disabled=(reg_type == "None"),
        help="Controls penalty strength α = 10^(slider). Ignored when Regularization is None.",
    )
    alpha = 0.0 if reg_type == "None" else float(10.0**alpha_exp)
    if reg_type != "None":
        st.caption(f"Effective **α = {alpha:.4g}**")

    l1_ratio = st.slider(
        "Elastic Net L1 Ratio (1 = pure Lasso, 0 = pure Ridge)",
        min_value=0.05,
        max_value=0.95,
        step=0.05,
        key="l1_ratio",
        on_change=mark_custom,
        disabled=(reg_type != "Elastic Net"),
    )

    st.divider()
    st.subheader("Dataset Controls")

    n_train = st.slider(
        "Number of Training Points (N)",
        min_value=10,
        max_value=150,
        step=1,
        key="n_train",
        on_change=mark_custom,
        help="Fewer points make high-degree polynomials overfit dramatically.",
    )

    noise = st.slider(
        "Noise Level (σ)",
        min_value=0.0,
        max_value=0.8,
        step=0.02,
        key="noise",
        on_change=mark_custom,
        help="Irreducible noise added to y. Higher noise exposes overfitting.",
    )

    true_fn = st.selectbox(
        "True Underlying Function",
        options=list(TRUE_FUNCTIONS.keys()),
        key="true_fn",
        on_change=mark_custom,
    )

    col_seed, col_log = st.columns(2)
    if col_seed.button("New Random Sample", width="stretch"):
        st.session_state.seed += 1
        st.rerun()
    log_mse = col_log.checkbox("Log MSE Axis", value=True)

# ---------------------------------------------------------------------------
# Fit current model
# ---------------------------------------------------------------------------
X_train, y_train, X_val, y_val = generate_data(true_fn, n_train, noise, st.session_state.seed)
pipe = make_estimator(degree, reg_type, alpha, l1_ratio)
pipe.fit(X_train, y_train)

y_train_pred = pipe.predict(X_train)
y_val_pred = pipe.predict(X_val)

train_mse = mean_squared_error(y_train, y_train_pred)
val_mse = mean_squared_error(y_val, y_val_pred)

x_grid = np.linspace(-1.0, 1.0, 400).reshape(-1, 1)
y_true_grid = TRUE_FUNCTIONS[true_fn](x_grid[:, 0])
y_fit_grid = pipe.predict(x_grid)

coefs = pipe.named_steps["reg"].coef_
zero_tol = 1e-6
n_zeroed = int(np.sum(np.abs(coefs) <= zero_tol))

# ---------------------------------------------------------------------------
# Plain-English Verdict & KPI strip
# ---------------------------------------------------------------------------
css_class, verdict_title, verdict_msg = diagnose_fit(
    train_mse, val_mse, noise, degree, reg_type, alpha, n_zeroed
)

st.markdown(
    f"""
    <div class="verdict-box {css_class}">
        <div class="verdict-title">{verdict_title}</div>
        <p class="verdict-sub">{verdict_msg}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Train MSE", f"{train_mse:.4f}")
m2.metric("Validation MSE", f"{val_mse:.4f}", delta=f"{val_mse - train_mse:+.4f} vs train", delta_color="inverse")
m3.metric("Irreducible Noise (σ²)", f"{noise**2:.4f}")
m4.metric("Zeroed Coefficients", f"{n_zeroed} / {degree}")

# ---------------------------------------------------------------------------
# Plots (2x2 Grid)
# ---------------------------------------------------------------------------
row1_left, row1_right = st.columns(2)
row2_left, row2_right = st.columns(2)

# Plot 1: Data + True Function + Fitted Curve
with row1_left:
    fig1 = go.Figure()

    fig1.add_trace(
        go.Scatter(
            x=X_val[:, 0],
            y=y_val,
            mode="markers",
            name="Validation data (200)",
            marker=dict(color="rgba(148, 163, 184, 0.35)", size=6),
        )
    )
    fig1.add_trace(
        go.Scatter(
            x=X_train[:, 0],
            y=y_train,
            mode="markers",
            name=f"Training data ({n_train})",
            marker=dict(color="#2563eb", size=9, line=dict(width=1, color="white")),
        )
    )
    fig1.add_trace(
        go.Scatter(
            x=x_grid[:, 0],
            y=y_true_grid,
            mode="lines",
            name="True function",
            line=dict(color="#10b981", width=3, dash="dash"),
        )
    )
    fig1.add_trace(
        go.Scatter(
            x=x_grid[:, 0],
            y=y_fit_grid,
            mode="lines",
            name=f"Fitted (deg {degree}, {reg_type})",
            line=dict(color="#ef4444", width=3),
        )
    )

    y_min_ref = float(min(np.min(y_train), np.min(y_true_grid)))
    y_max_ref = float(max(np.max(y_train), np.max(y_true_grid)))
    y_pad = max(0.6, 0.25 * (y_max_ref - y_min_ref))
    y_lo, y_hi = y_min_ref - y_pad, y_max_ref + y_pad
    is_clamped = bool(np.min(y_fit_grid) < y_lo or np.max(y_fit_grid) > y_hi)

    fig1.update_layout(
        title=(
            "1. Data Points, True Function & Fitted Curve (y-axis clamped)"
            if is_clamped
            else "1. Data Points, True Function & Fitted Curve"
        ),
        xaxis_title="x",
        yaxis_title="y",
        yaxis=dict(range=[y_lo, y_hi]),
        height=400,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    st.plotly_chart(fig1, width="stretch")

# Plot 2: Learning Curves (train vs validation error as training size grows)
with row1_right:
    sizes, lc_train, lc_val, lc_train_std, lc_val_std = compute_learning_curve_data(
        true_fn, n_train, noise, st.session_state.seed, degree, reg_type, alpha, l1_ratio
    )

    fig2 = go.Figure()
    fig2.add_trace(
        go.Scatter(
            x=sizes,
            y=np.maximum(lc_train, 1e-6),
            mode="lines+markers",
            name="Train MSE",
            line=dict(color="#2563eb", width=2.5),
        )
    )
    fig2.add_trace(
        go.Scatter(
            x=sizes,
            y=np.maximum(lc_val, 1e-6),
            mode="lines+markers",
            name="Validation MSE (CV)",
            line=dict(color="#ef4444", width=2.5),
        )
    )
    fig2.add_hline(
        y=max(noise**2, 1e-6),
        line_dash="dot",
        line_color="#10b981",
        annotation_text="Noise floor (σ²)",
        annotation_position="bottom right",
    )
    fig2.add_vline(
        x=n_train,
        line_dash="dash",
        line_color="#64748b",
        annotation_text=f"Current N={n_train}",
        annotation_position="top right",
    )

    fig2.update_layout(
        title="2. Learning Curve (Error vs. Training Set Size)",
        xaxis_title="Training Set Size",
        yaxis_title="MSE" + (" (log)" if log_mse else ""),
        yaxis_type="log" if log_mse else "linear",
        height=400,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    st.plotly_chart(fig2, width="stretch")

# Plot 3: Classic U-shape (Train vs Validation Error by Polynomial Degree)
with row2_left:
    degrees_list, deg_train_err, deg_val_err = compute_degree_curve(
        true_fn, n_train, noise, st.session_state.seed, reg_type, alpha, l1_ratio
    )

    fig3 = go.Figure()
    fig3.add_trace(
        go.Scatter(
            x=degrees_list,
            y=np.maximum(deg_train_err, 1e-6),
            mode="lines+markers",
            name="Train MSE",
            line=dict(color="#2563eb", width=2.5),
        )
    )
    fig3.add_trace(
        go.Scatter(
            x=degrees_list,
            y=np.maximum(deg_val_err, 1e-6),
            mode="lines+markers",
            name="Validation MSE",
            line=dict(color="#ef4444", width=2.5),
        )
    )
    fig3.add_vline(
        x=degree,
        line_dash="dash",
        line_color="#64748b",
        annotation_text=f"Selected deg={degree}",
        annotation_position="top right",
    )
    fig3.add_hline(
        y=max(noise**2, 1e-6),
        line_dash="dot",
        line_color="#10b981",
        annotation_text="Noise floor (σ²)",
        annotation_position="bottom right",
    )

    fig3.update_layout(
        title="3. Bias-Variance Tradeoff (Error vs. Polynomial Degree)",
        xaxis_title="Polynomial Degree",
        xaxis=dict(dtick=2),
        yaxis_title="MSE" + (" (log)" if log_mse else ""),
        yaxis_type="log" if log_mse else "linear",
        height=400,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    st.plotly_chart(fig3, width="stretch")

# Plot 4: Coefficient Magnitudes (Lasso sparsity & Ridge shrinkage)
with row2_right:
    term_labels = [f"x^{d}" if d > 1 else "x" for d in range(1, degree + 1)]
    abs_coefs = np.abs(coefs)
    bar_colors = [
        "#94a3b8" if val <= zero_tol else ("#f59e0b" if raw < 0 else "#8b5cf6")
        for val, raw in zip(abs_coefs, coefs)
    ]

    def _fmt_coef(raw_val: float, abs_val: float) -> str:
        if abs_val <= zero_tol:
            return "0"
        if abs_val >= 1000:
            return f"{raw_val:+.1e}"
        return f"{raw_val:+.2f}"

    fig4 = go.Figure()
    fig4.add_trace(
        go.Bar(
            x=term_labels,
            y=abs_coefs,
            marker_color=bar_colors,
            text=[_fmt_coef(raw, val) for val, raw in zip(abs_coefs, coefs)],
            textposition="outside",
            hovertemplate="%{x}<br>coef = %{text}<br>|coef| = %{y:.4f}<extra></extra>",
        )
    )

    fig4.update_layout(
        title=f"4. Standardized Coefficients ({n_zeroed}/{degree} zeroed · Purple +, Amber −, Gray 0)",
        xaxis_title="Polynomial Term (standardized)",
        yaxis_title="|Weight|",
        height=400,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig4, width="stretch")

with st.expander("How to read these 4 charts"):
    st.markdown(
        """
        - **Plot 1 (Fit):** Blue dots are what the model trains on; gray dots are unseen validation points.
          When the red curve wiggles wildly between blue dots, that's **variance (overfitting)**. When it ignores the green curve's shape, that's **bias (underfitting)**.
        - **Plot 2 (Learning Curve):** Shows whether *more data* helps. If train and validation errors are both high and flat, more data won't fix **high bias**—increase complexity instead. If there is a wide gap between them, more data shrinks **high variance**.
        - **Plot 3 (U-Shape):** Classic bias-variance curve. Training error drops as degree grows, while validation error forms a U-shape (dropping first, then spiking when overfitting starts). Regularization flattens that right-hand spike.
        - **Plot 4 (Coefficients):** Shows the standardized feature weights. **Lasso** (`L1`) snaps unnecessary weights cleanly to `0`; **Ridge** (`L2`) shrinks all weights smoothly toward `0` without removing them.
        """
    )
