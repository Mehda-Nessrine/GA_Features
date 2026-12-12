"""
Breast Cancer Classification Using Genetic Algorithm-Based Feature Selection
and Random Forest Optimization - Streamlit demo built from AI_Baseddd_Project.ipynb

Run:   streamlit run streamlite_app.py
"""
import random

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_score,
    train_test_split,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

st.set_page_config(
    page_title="GA + Random Forest | Breast Cancer Classification",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Palette & Modern Blush Theme
# ------------------------------------------------------------------
BG = "#fdf6f5"          # Soft blush canvas
SIDEBAR_BG = "#f7e8e6"  # Warm rose sidebar
SURFACE = "#ffffff"     # Crisp card surface
BORDER = "#edd5d2"      # Subtle rose border
TXT = "#3b2328"         # Deep plum-burgundy text
MUTED = "#7a5c62"       # Muted rose-gray
ACCENT = "#c85a68"      # Primary rose accent
ACCENT_SOFT = "#f3d6d9" # Soft rose tint
GREEN = "#6fa882"       # Sage green (benign / active)
GREEN_SOFT = "#e4f2e8"
YELLOW = "#e6a83a"      # Warm amber (hyperparameters)
BLUE = "#5b7fa6"        # Slate blue (baseline comparison)

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&family=Playfair+Display:wght@600;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: {TXT};
}}

.stApp {{
    background: linear-gradient(180deg, {BG} 0%, #faecea 100%);
    color: {TXT};
}}

/* Sidebar */
[data-testid="stSidebar"] {{
    background: {SIDEBAR_BG};
    border-right: 1px solid {BORDER};
}}
[data-testid="stSidebar"] [data-testid="stRadio"] > div {{
    gap: 4px;
}}
[data-testid="stSidebar"] [data-testid="stRadio"] label {{
    background: transparent;
    padding: 8px 12px;
    border-radius: 10px;
    transition: all 0.18s ease;
    font-size: 0.92rem;
    font-weight: 500;
}}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
    background: rgba(255, 255, 255, 0.55);
}}

/* Typography */
h1, h2, h3 {{
    font-family: 'Playfair Display', Georgia, serif !important;
    color: {TXT} !important;
    letter-spacing: -0.01em;
}}
h1 {{ font-size: 2.15rem !important; line-height: 1.25 !important; }}
h2 {{ font-size: 1.65rem !important; margin-top: 0.5rem !important; }}
h3 {{ font-size: 1.25rem !important; }}

/* Hero Banner */
.hero {{
    background: linear-gradient(135deg, #ffffff 0%, #fceceb 100%);
    border: 1px solid {BORDER};
    border-left: 5px solid {ACCENT};
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 20px;
    box-shadow: 0 6px 20px rgba(74, 44, 47, 0.06);
}}
.hero-badge {{
    display: inline-block;
    background: {ACCENT_SOFT};
    color: {ACCENT};
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 10px;
}}
.hero h1 {{
    margin: 0 0 10px 0 !important;
    font-size: 1.95rem !important;
}}
.hero p {{
    margin: 0;
    color: {MUTED};
    font-size: 1rem;
    line-height: 1.55;
}}

/* Cards */
.card {{
    background: rgba(255, 255, 255, 0.88);
    backdrop-filter: blur(6px);
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 16px 20px;
    margin: 8px 0;
    box-shadow: 0 4px 14px rgba(74, 44, 47, 0.05);
    line-height: 1.55;
}}
.step-card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-top: 3px solid {ACCENT};
    border-radius: 14px;
    padding: 16px 18px;
    margin: 8px 0;
    min-height: 122px;
    box-shadow: 0 4px 12px rgba(74, 44, 47, 0.04);
}}
.step-num {{
    font-size: 0.75rem;
    font-weight: 700;
    color: {ACCENT};
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 4px;
}}
.step-title {{
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.08rem;
    font-weight: 700;
    color: {TXT};
    margin-bottom: 6px;
}}
.step-desc {{
    font-size: 0.9rem;
    color: {MUTED};
    line-height: 1.45;
}}

/* Feature pills */
.feat-pill {{
    display: flex;
    align-items: center;
    gap: 10px;
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 9px 14px;
    margin-bottom: 7px;
    box-shadow: 0 2px 6px rgba(74, 44, 47, 0.03);
}}
.feat-idx {{
    background: {ACCENT_SOFT};
    color: {ACCENT};
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 700;
    width: 24px;
    height: 24px;
    border-radius: 6px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}}

/* Metric cards */
[data-testid="stMetric"] {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 14px 18px;
    box-shadow: 0 4px 12px rgba(74, 44, 47, 0.04);
}}
[data-testid="stMetricLabel"] {{
    color: {MUTED} !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
}}
[data-testid="stMetricValue"] {{
    color: {TXT} !important;
    font-family: 'Playfair Display', Georgia, serif !important;
}}

/* Chromosome bits */
.bits {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 12px;
    margin: 8px 0;
}}
.bits span {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 24px;
    height: 26px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    font-weight: 600;
    border-radius: 6px;
}}
.on {{ background: {GREEN}; color: #ffffff; }}
.off {{ background: #f2e2e0; color: {MUTED}; }}
.hp {{ background: {YELLOW}; color: #3b2328; padding: 0 8px; }}

/* Buttons */
.stButton > button {{
    border-radius: 10px;
    font-weight: 600;
    border: 1px solid {BORDER};
    transition: all 0.18s ease;
}}
.stButton > button[kind="primary"] {{
    background-color: {ACCENT};
    border-color: {ACCENT};
    color: #ffffff;
}}
.stButton > button[kind="primary"]:hover {{
    background-color: #b14a57;
    border-color: #b14a57;
}}

/* Prediction Banner */
.pred-box {{
    border-radius: 14px;
    padding: 20px 24px;
    margin: 14px 0;
    border: 1px solid;
    box-shadow: 0 4px 14px rgba(74, 44, 47, 0.06);
}}
.pred-mal {{ background: #fdecec; border-color: #e6a8ad; color: #7d1f2b; }}
.pred-ben {{ background: {GREEN_SOFT}; border-color: #a9d1b6; color: #215732; }}
.prob-bar-bg {{
    width: 100%;
    height: 12px;
    background: rgba(0, 0, 0, 0.08);
    border-radius: 999px;
    overflow: hidden;
    margin-top: 10px;
}}
.prob-bar-fill {{
    height: 100%;
    border-radius: 999px;
}}
</style>
""",
    unsafe_allow_html=True,
)


def card(html):
    st.markdown(f'<div class="card">{html}</div>', unsafe_allow_html=True)


def styled_fig(w=7, h=4):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor("#fffbfa")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(TXT)
    ax.yaxis.label.set_color(TXT)
    ax.title.set_color(TXT)
    ax.grid(True, linestyle="--", alpha=0.35, color="#d9b8b5")
    return fig, ax


# ------------------------------------------------------------------
# Notebook settings (copied exactly from the notebook)
# ------------------------------------------------------------------
GENERATIONS, POPULATION_SIZE = 20, 50
MUTATION_RATE, INDPB_FEATURE = 0.05, 0.02
CV_FOLDS, ALPHA, W_AUC, W_ACC, SEED = 5, 0.02, 0.7, 0.3, 42
CROSSOVER_PROB, TOURNAMENT_K, ELITES = 0.9, 3, 2
HP_BOUNDS = {
    "n_estimators": (50, 500),
    "max_depth": (1, 30),
    "min_samples_split": (2, 20),
    "min_samples_leaf": (1, 20),
    "max_features": (0.1, 1.0),
}
BEST_PARAMS = {
    "n_estimators": 474,
    "max_depth": 24,
    "min_samples_split": 3,
    "min_samples_leaf": 4,
    "max_features": 0.155,
}
SELECTED = [
    "mean texture",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "area error",
    "worst texture",
    "worst area",
    "worst smoothness",
    "worst concavity",
]

BEST_HIST = [
    0.97334, 0.97513, 0.97624, 0.97953, 0.97953, 0.97953, 0.98364, 0.98364, 0.98364,
    0.98364, 0.98445, 0.98445, 0.98445, 0.98445, 0.98445, 0.98445, 0.98445, 0.98445,
    0.98445, 0.98445,
]
AVG_HIST = [
    0.96591, 0.96843, 0.97066, 0.97239, 0.97296, 0.97472, 0.97622, 0.97754, 0.97923,
    0.97956, 0.98180, 0.98277, 0.98240, 0.98285, 0.98351, 0.98420, 0.98444, 0.98429,
    0.98429, 0.98445,
]
FEAT_HIST = [13, 14, 13, 11, 11, 11, 11, 11, 11, 11, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9]

# ------------------------------------------------------------------
# Data + models (same as the notebook)
# ------------------------------------------------------------------
data = load_breast_cancer()
X, y, feature_names = data.data, data.target, list(data.feature_names)
n_features = X.shape[1]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
mask = np.array([f in SELECTED for f in feature_names])


@st.cache_resource
def train_models():
    final = RandomForestClassifier(random_state=SEED, n_jobs=-1, **BEST_PARAMS)
    final.fit(X_train[:, mask], y_train)
    base = RandomForestClassifier(random_state=SEED).fit(X_train, y_train)
    return final, base


@st.cache_data
def baseline_cv():
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    clf = RandomForestClassifier(random_state=SEED)
    a = cross_val_score(clf, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()
    c = cross_val_score(clf, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1).mean()
    return a, c


final_clf, all_clf = train_models()
proba_final = final_clf.predict_proba(X_test[:, mask])[:, 1]
proba_all = all_clf.predict_proba(X_test)[:, 1]
final_acc = accuracy_score(y_test, final_clf.predict(X_test[:, mask]))
all_acc = accuracy_score(y_test, all_clf.predict(X_test))
final_auc, all_auc = roc_auc_score(y_test, proba_final), roc_auc_score(y_test, proba_all)


def bits_html(bits, hyper=None):
    s = '<div class="bits">' + "".join(
        f'<span class="{"on" if b else "off"}">{int(b)}</span>' for b in bits
    )
    if hyper is not None:
        s += "".join(f'<span class="hp">{h}</span>' for h in hyper)
    return s + "</div>"


# ------------------------------------------------------------------
# Mini GA for the live demo
# ------------------------------------------------------------------
DEMO_HP = dict(HP_BOUNDS, n_estimators=(20, 60))


def demo_individual(rng):
    bits = [rng.randint(0, 1) for _ in range(n_features)]
    return bits + [
        rng.randint(*DEMO_HP["n_estimators"]),
        rng.randint(*DEMO_HP["max_depth"]),
        rng.randint(*DEMO_HP["min_samples_split"]),
        rng.randint(*DEMO_HP["min_samples_leaf"]),
        round(rng.uniform(*DEMO_HP["max_features"]), 3),
    ]


def demo_fitness(ind, cache):
    key = tuple(ind)
    if key in cache:
        return cache[key]
    m = np.array(ind[:n_features], dtype=bool)
    if not m.any():
        cache[key] = 0.0
        return 0.0
    p = ind[n_features:]
    clf = RandomForestClassifier(
        n_estimators=int(p[0]),
        max_depth=int(p[1]),
        min_samples_split=int(p[2]),
        min_samples_leaf=int(p[3]),
        max_features=float(p[4]),
        random_state=SEED,
        n_jobs=-1,
    )
    r = cross_validate(
        clf,
        X_train[:, m],
        y_train,
        scoring=["roc_auc", "accuracy"],
        cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
    )
    f = (
        W_AUC * r["test_roc_auc"].mean()
        + W_ACC * r["test_accuracy"].mean()
        - ALPHA * m.sum() / n_features
    )
    cache[key] = f
    return f


def demo_mutate(ind, rng):
    ind = ind.copy()
    for i in range(n_features):
        if rng.random() < INDPB_FEATURE * 5:
            ind[i] = 1 - ind[i]
    steps = [(0, 10), (1, 3), (2, 2), (3, 2)]
    names = ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf"]
    for (k, s), nme in zip(steps, names):
        if rng.random() < 0.1:
            lo, hi = DEMO_HP[nme]
            ind[n_features + k] = int(np.clip(ind[n_features + k] + rng.randint(-s, s), lo, hi))
    if rng.random() < 0.15:
        ind[n_features + 4] = float(
            np.clip(ind[n_features + 4] + rng.uniform(-0.1, 0.1), 0.1, 1.0)
        )
    return ind


def run_mini_ga(pop_size, gens, chart, status):
    rng = random.Random(SEED)
    cache, hist = {}, {"Best fitness": [], "Average fitness": []}
    feats = []
    pop = [demo_individual(rng) for _ in range(pop_size)]
    fits = np.array([demo_fitness(i, cache) for i in pop])
    for g in range(gens):
        elites = [pop[i].copy() for i in np.argsort(fits)[-ELITES:]]
        new = []
        while len(new) < pop_size - ELITES:
            def pick():
                idx = rng.sample(range(pop_size), TOURNAMENT_K)
                return pop[max(idx, key=lambda i: fits[i])].copy()

            p1, p2 = pick(), pick()
            if rng.random() < CROSSOVER_PROB:
                a, b = sorted(rng.sample(range(len(p1)), 2))
                c1, c2 = p1[:a] + p2[a:b] + p1[b:], p2[:a] + p1[a:b] + p2[b:]
            else:
                c1, c2 = p1, p2
            if rng.random() < 0.3:
                c1 = demo_mutate(c1, rng)
            if rng.random() < 0.3:
                c2 = demo_mutate(c2, rng)
            new.append(c1)
            if len(new) < pop_size - ELITES:
                new.append(c2)
        pop = new + elites
        fits = np.array([demo_fitness(i, cache) for i in pop])
        best = pop[int(np.argmax(fits))]
        hist["Best fitness"].append(float(fits.max()))
        hist["Average fitness"].append(float(fits.mean()))
        feats.append(int(sum(best[:n_features])))
        chart.line_chart(pd.DataFrame(hist, index=range(1, g + 2)))
        status.write(
            f"Generation {g+1}/{gens}: best fitness = **{fits.max():.4f}**, "
            f"features in best = **{feats[-1]}**"
        )
    return hist, feats, pop[int(np.argmax(fits))], float(fits.max())


# ------------------------------------------------------------------
# Step-by-step GA lab (population of 30, one operator at a time)
# ------------------------------------------------------------------
LAB_POP = 30
LAB_PHASES = ["Fitness", "Selection", "Crossover", "Mutation", "Elitism"]
HP_NAMES = ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features"]


def bits_seg_html(ind, segs):
    out = []
    for i, g in enumerate(ind):
        cls = ("on" if g else "off") if i < n_features else "hp"
        sty = "outline:2px solid #3b2328;" if any(lo <= i < hi for lo, hi in segs) else ""
        out.append(f'<span class="{cls}" style="{sty}">{g}</span>')
    return '<div class="bits">' + "".join(out) + "</div>"


def lab_new(seed):
    rng = random.Random(seed)
    return dict(
        rng=rng,
        pop=[demo_individual(rng) for _ in range(LAB_POP)],
        fits=None, gen=1, phase=0, last=None, cache={},
        hist_best=[], hist_avg=[], hist_feat=[],
        tourn=None, cx=None, children=None, children_cx=None,
        mut=None, elites=None,
    )


def lab_mutate(ind, rng, p_bit):
    ind = ind.copy()
    changes = []
    for i in range(n_features):
        if rng.random() < p_bit:
            old = ind[i]
            ind[i] = 1 - old
            changes.append(f"{feature_names[i]}: {old} → {ind[i]}")
    for k, (s, nme) in enumerate(zip([10, 3, 2, 2], HP_NAMES[:4])):
        if rng.random() < 0.1:
            old = ind[n_features + k]
            new = int(np.clip(old + rng.randint(-s, s), *DEMO_HP[nme]))
            ind[n_features + k] = new
            if new != old:
                changes.append(f"{nme}: {old} → {new}")
    if rng.random() < 0.15:
        old = ind[n_features + 4]
        new = round(float(np.clip(old + rng.uniform(-0.1, 0.1), 0.1, 1.0)), 3)
        ind[n_features + 4] = new
        changes.append(f"max_features: {old} → {new}")
    return ind, changes


def lab_step(ga, cx_prob, mut_child, mut_bit, k, n_elite):
    rng, pop, f = ga["rng"], ga["pop"], ga["fits"]
    n_children = LAB_POP - n_elite
    n_pairs = (n_children + 1) // 2
    ph = ga["phase"]

    if ph == 0:    # 1) FITNESS
        ga["fits"] = np.array([demo_fitness(i, ga["cache"]) for i in pop])
        f = ga["fits"]
        best = pop[int(np.argmax(f))]
        ga["hist_best"].append(float(f.max()))
        ga["hist_avg"].append(float(f.mean()))
        ga["hist_feat"].append(int(sum(best[:n_features])))

    elif ph == 1:  # 2) SELECTION (tournament)
        tourn = []
        for slot in range(2 * n_pairs):
            for _try in range(20):  # 2nd parent of a pair must differ from the 1st
                cand = rng.sample(range(LAB_POP), k)
                win = max(cand, key=lambda i: f[i])
                if slot % 2 == 0 or win != tourn[-1][1]:
                    break
            tourn.append((cand, win))
        ga["tourn"] = tourn

    elif ph == 2:  # 3) CROSSOVER (two-point)
        children, cx = [], []
        for p in range(n_pairs):
            i1, i2 = ga["tourn"][2 * p][1], ga["tourn"][2 * p + 1][1]
            p1, p2 = pop[i1].copy(), pop[i2].copy()
            if rng.random() < cx_prob:
                nf = n_features
                a, b = sorted(rng.sample(range(nf), 2))      # cuts inside the 30 feature genes
                c, d = sorted(rng.sample(range(6), 2))       # cuts inside the 5 RF hyperparameter genes
                f1, f2 = p1[:nf], p2[:nf]
                h1, h2 = p1[nf:], p2[nf:]
                c1 = f1[:a] + f2[a:b] + f1[b:] + h1[:c] + h2[c:d] + h1[d:]
                c2 = f2[:a] + f1[a:b] + f2[b:] + h2[:c] + h1[c:d] + h2[d:]
            else:
                a = b = c = d = None
                c1, c2 = p1, p2
            cx.append(dict(p1=i1, p2=i2, a=a, b=b, c=c, d=d))
            children += [c1, c2]
        ga["children"] = children[:n_children]
        ga["children_cx"] = [c.copy() for c in ga["children"]]
        ga["cx"] = cx

    elif ph == 3:  # 4) MUTATION
        log = []
        for idx, c in enumerate(ga["children"]):
            if rng.random() < mut_child:
                new, ch = lab_mutate(c, rng, mut_bit)
                ga["children"][idx] = new
                log.append(dict(child=idx, changes=ch))
        ga["mut"] = log

    elif ph == 4:  # 5) ELITISM -> next generation
        order = [int(i) for i in np.argsort(f)[-n_elite:][::-1]]
        ga["elites"] = [(i, float(f[i])) for i in order]
        ga["pop"] = ga["children"] + [pop[i].copy() for i in order]
        ga["fits"] = None
        ga["gen"] += 1

    ga["last"] = ph
    ga["phase"] = (ph + 1) % 5


def pop_df(pop, fits=None):
    rows = []
    for i, ind in enumerate(pop):
        r = {"#": i, "features": int(sum(ind[:n_features]))}
        r.update({n: ind[n_features + j] for j, n in enumerate(HP_NAMES)})
        if fits is not None:
            r["fitness"] = round(float(fits[i]), 5)
        rows.append(r)
    return pd.DataFrame(rows)


def lab_page():
    st.header("Step-by-Step GA Lab (Live)")
    st.caption(
        f"Population of **{LAB_POP}** chromosomes. Click **Next step** to run one operator at a time: "
        "Fitness → Selection → Crossover → Mutation → Elitism, then the loop restarts on the new generation. "
        "(Smaller forests and 3-fold CV are used so every step runs in seconds.)"
    )

    with st.expander("⚙️ Parameters", expanded=False):
        c = st.columns(5)
        cx_prob = c[0].slider("Crossover prob.", 0.0, 1.0, CROSSOVER_PROB, 0.05)
        mut_child = c[1].slider("Mutation prob. / child", 0.0, 1.0, 0.3, 0.05)
        mut_bit = c[2].slider("Bit-flip prob. / feature", 0.0, 0.2, 0.05, 0.01)
        k = c[3].slider("Tournament size", 2, 6, TOURNAMENT_K)
        n_elite = c[4].slider("Elites", 1, 5, ELITES)
        seed = st.number_input("Random seed (applies on Reset)", 0, 9999, SEED)

    if "ga" not in st.session_state:
        st.session_state["ga"] = lab_new(SEED)
    ga = st.session_state["ga"]

    b1, b2, b3, _ = st.columns([1, 1.4, 1, 2])
    nxt = b1.button("▶ Next step", type="primary", use_container_width=True)
    gen_btn = b2.button("⏩ Finish this generation", use_container_width=True)
    rst = b3.button("↺ Reset", use_container_width=True)

    if rst:
        st.session_state["ga"] = ga = lab_new(int(seed))
    elif nxt:
        with st.spinner(f"Running: {LAB_PHASES[ga['phase']]}..."):
            lab_step(ga, cx_prob, mut_child, mut_bit, k, n_elite)
    elif gen_btn:
        with st.spinner("Running a full generation..."):
            while True:
                lab_step(ga, cx_prob, mut_child, mut_bit, k, n_elite)
                if ga["phase"] == 0:
                    break

    # ---- stepper ----
    cols = st.columns(5)
    for i, (col, name) in enumerate(zip(cols, LAB_PHASES)):
        state = "✅ done" if ga["last"] is not None and i == ga["last"] else (
            "👉 next" if i == ga["phase"] else "")
        col.markdown(
            f'<div class="step-card" style="min-height:70px;'
            f'{"border-top-color:#6fa882;" if i == ga["phase"] else ""}">'
            f'<div class="step-num">Step {i+1}</div><div class="step-title">{name}</div>'
            f'<div class="step-desc">{state}</div></div>',
            unsafe_allow_html=True,
        )

    m = st.columns(4)
    m[0].metric("Generation", f"{ga['gen']} / ∞")
    if ga["hist_best"]:
        m[1].metric("Best fitness", f"{ga['hist_best'][-1]:.4f}")
        m[2].metric("Average fitness", f"{ga['hist_avg'][-1]:.4f}")
        m[3].metric("Features in best", ga["hist_feat"][-1])
    st.divider()

    pop, fits, last = ga["pop"], ga["fits"], ga["last"]

    # ---- detail of the last executed step ----
    if last is None:
        st.subheader(f"Initial population ({LAB_POP} random chromosomes)")
        card("Each row is one chromosome: <b>30 feature bits</b> + <b>5 Random Forest hyperparameters</b>. "
             "Click <b>Next step</b> to evaluate their fitness.")
        st.dataframe(pop_df(pop), hide_index=True, use_container_width=True)
        st.markdown(bits_html(pop[0][:n_features], pop[0][n_features:]), unsafe_allow_html=True)
        st.caption("Chromosome #0. Green = feature kept · pink = dropped · amber = hyperparameters.")

    elif last == 0:
        st.subheader(f"1 · Fitness — generation {ga['gen']}")
        st.latex(r"\text{Fitness} = 0.7\cdot AUC + 0.3\cdot Acc - 0.02\cdot \frac{\#features}{30}")
        card("Every chromosome trains a Random Forest on its selected features (3-fold CV on the training set). "
             "Higher fitness = better individual.")
        df = pop_df(pop, fits).sort_values("fitness", ascending=False)
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.bar_chart(df.set_index("#")["fitness"])

    elif last == 1:
        st.subheader("2 · Selection — tournament")
        card(f"For each parent slot, pick <b>{len(ga['tourn'][0][0])} random individuals</b>; the fittest wins. "
             f"{len(ga['tourn'])} parents are chosen (they will form {len(ga['tourn'])//2} pairs).")
        rows = [
            {
                "Parent slot": n + 1,
                "Candidates (id: fitness)": ", ".join(f"{i}: {fits[i]:.4f}" for i in cand),
                "Winner": w,
                "Winner fitness": round(float(fits[w]), 5),
            }
            for n, (cand, w) in enumerate(ga["tourn"])
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        counts = pd.Series([w for _, w in ga["tourn"]]).value_counts()
        st.caption(f"Most selected individual: #{counts.index[0]} (picked {counts.iloc[0]} times). "
                   "Fit individuals get picked more often, but weak ones can still win a tournament.")

    elif last == 2:
        st.subheader("3 · Crossover — two-point")
        card("Each pair of parents is crossed <b>twice</b> (two-point crossover): "
             "<b>(1)</b> on the <b>30 feature genes</b> (GA feature selection) and "
             "<b>(2)</b> on the <b>5 hyperparameter genes</b> (Random Forest). "
             "In each part, the segment between the two cuts is swapped, creating 2 children. "
             f"With probability <b>{1-cx_prob:.0%}</b> the pair is simply copied.")
        crossed = [n for n, c in enumerate(ga["cx"]) if c["a"] is not None]
        st.caption(f"{len(crossed)} of {len(ga['cx'])} pairs were crossed this generation; the others were copied unchanged.")
        if crossed:
            ex = st.selectbox("Choose a pair to inspect", crossed, format_func=lambda n: f"Pair {n+1}")
            c = ga["cx"][ex]
            a, b, cc, dd = c["a"], c["b"], c["c"], c["d"]
            segs = [(a, b), (n_features + cc, n_features + dd)]
            hp_sw = ", ".join(HP_NAMES[cc:dd])
            st.markdown(
                f"**Features (GA):** genes {a} to {b-1} swapped → **{b-a} feature gene(s)**  \n"
                f"**Random Forest parameters:** swapped → **{hp_sw}**"
            )
            for label, ind in [
                (f"Parent 1 (#{c['p1']})", pop[c["p1"]]),
                (f"Parent 2 (#{c['p2']})", pop[c["p2"]]),
                ("Child 1", ga["children_cx"][2 * ex]),
                ("Child 2", ga["children_cx"][2 * ex + 1]),
            ]:
                st.caption(label)
                st.markdown(bits_seg_html(ind, segs), unsafe_allow_html=True)
            st.caption("Genes 0–29 = feature mask (green = kept, pink = dropped) · last 5 genes = Random Forest "
                       "hyperparameters (amber) · dark outlines = the swapped segments.")

    elif last == 3:
        st.subheader("4 · Mutation")
        card(f"Each child mutates with probability <b>{mut_child:.0%}</b>. A mutation flips feature bits and/or "
             "nudges hyperparameters, which keeps diversity in the population.")
        if not ga["mut"]:
            st.info("No child was mutated this time. Increase the mutation probability in ⚙️ Parameters.")
        else:
            rows = [{"Child": m_["child"], "# changes": len(m_["changes"]),
                     "Changes": " | ".join(m_["changes"]) or "—"} for m_ in ga["mut"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            ex = ga["mut"][0]["child"]
            st.markdown(f"**Example — child {ex}**")
            for label, ind in [("Before mutation", ga["children_cx"][ex]), ("After mutation", ga["children"][ex])]:
                st.caption(label)
                st.markdown(bits_html(ind[:n_features], ind[n_features:]), unsafe_allow_html=True)

    elif last == 4:
        st.subheader("5 · Elitism → new generation")
        card(f"The <b>{len(ga['elites'])} fittest</b> individuals of the previous generation are copied unchanged "
             f"into the new population, so the best solution is never lost. New population = "
             f"{LAB_POP - len(ga['elites'])} children + {len(ga['elites'])} elites = <b>{len(pop)}</b>.")
        st.dataframe(
            pd.DataFrame([{"Elite of old generation (id)": i, "Fitness": round(fv, 5)} for i, fv in ga["elites"]]),
            hide_index=True, use_container_width=True,
        )
        st.markdown(f"**Generation {ga['gen']} population (not evaluated yet)**")
        st.dataframe(pop_df(pop), hide_index=True, use_container_width=True)
        st.info("Next step: Fitness evaluation of this new generation.")


# ------------------------------------------------------------------
# Navigation
# ------------------------------------------------------------------
PAGES = [
    "01  Project Overview",
    "02  Dataset Exploration",
    "03  Baseline Random Forest",
    "04  GA Configuration",
    "05  GA Optimization Process",
    "06  Step-by-Step GA Lab (Live)",
    "07  Selected Features & Params",
    "08  Performance Evaluation",
    "09  Prediction Demo",
    "10  Conclusion & Limitations",
]

with st.sidebar:
    st.markdown(
        f"""
        <div style="padding: 8px 4px 16px 4px;">
            <div style="font-size: 1.5rem; margin-bottom: 4px;">🧬</div>
            <div style="font-family: 'Playfair Display', Georgia, serif; font-size: 1.25rem;
                        font-weight: 700; color: {TXT}; line-height: 1.2;">
                GA + Random Forest
            </div>
            <div style="font-size: 0.8rem; color: {MUTED}; margin-top: 4px;">
                Breast Cancer Classification
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    # Only the important pages are shown in the sidebar (the other pages' code is kept below, just hidden).
    KEEP = [0, 3, 5, 6, 7, 9]  # Overview, GA Configuration, Step-by-Step Lab, Selected Features, Performance, Conclusion
    SHOWN = [f"{n:02d}  {PAGES[i][4:]}" for n, i in enumerate(KEEP, 1)]
    page = PAGES[KEEP[SHOWN.index(st.radio("Go to", SHOWN, label_visibility="collapsed"))]]
    st.markdown("---")
    st.markdown(
        f"""
        <div style="background: rgba(255,255,255,0.65); border: 1px solid {BORDER};
                    border-radius: 10px; padding: 10px 12px; font-size: 0.78rem; color: {MUTED};">
            <b style="color:{TXT};">Quick Summary</b><br>
            • 569 samples · 30 → 9 features<br>
            • Test Accuracy: <b>{final_acc*100:.2f}%</b><br>
            • Educational demo only
        </div>
        """,
        unsafe_allow_html=True,
    )

# ================================================================== 01
if page == PAGES[0]:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-badge">Machine Learning · Evolutionary Optimization</div>
            <h1>Breast Cancer Classification Using Genetic Algorithm & Random Forest</h1>
            <p>Classify tumors as <b>Malignant</b> or <b>Benign</b> using a Random Forest, while a
            <b>Genetic Algorithm (GA)</b> simultaneously selects the most informative features and
            tunes model hyperparameters.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        card("<b>1. Classification</b><br><span style='color:#7a5c62;'>Predict Malignant vs. Benign from 30 cell-nuclei measurements.</span>")
    with c2:
        card("<b>2. Feature Selection</b><br><span style='color:#7a5c62;'>Eliminate redundant measurements to find the smallest strong subset.</span>")
    with c3:
        card("<b>3. Hyperparameter Tuning</b><br><span style='color:#7a5c62;'>Co-evolve Random Forest settings alongside the feature mask.</span>")

    st.subheader("How the Genetic Algorithm Works")
    steps = [
        ("Step 01", "Population", "Create 50 random chromosomes. Each one encodes a candidate feature subset and RF settings."),
        ("Step 02", "Fitness", "Train a Random Forest for each chromosome via 5-fold CV and compute its penalized score."),
        ("Step 03", "Selection", "Tournament selection: pick 3 random individuals and let the fittest become a parent."),
        ("Step 04", "Crossover", "Two parents swap a gene segment (two-point crossover) to produce offspring."),
        ("Step 05", "Mutation", "Randomly flip feature bits or nudge hyperparameters to maintain diversity."),
        ("Step 06", "Elitism", "Copy the 2 fittest individuals unchanged into the next generation."),
    ]
    cols = st.columns(3)
    for i, (num, title, desc) in enumerate(steps):
        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="step-num">{num}</div>
                    <div class="step-title">{title}</div>
                    <div class="step-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.info("Repeat Steps 2–6 for 20 generations, then train the final Random Forest with the best chromosome.")

# ================================================================== 02
elif page == PAGES[1]:
    st.header("Dataset Exploration")
    st.caption("Breast Cancer Wisconsin (Diagnostic) — loaded via `sklearn.datasets.load_breast_cancer`")

    c = st.columns(4)
    c[0].metric("Total Samples", "569")
    c[1].metric("Numerical Features", "30")
    c[2].metric("Target Classes", "2")
    c[3].metric("Train / Test Split", f"{len(y_train)} / {len(y_test)}")

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Class Distribution")
        counts = pd.Series(y).map({0: "Malignant (0)", 1: "Benign (1)"}).value_counts()
        fig, ax = styled_fig(5, 3.3)
        bars = ax.bar(counts.index, counts.values, color=[ACCENT, GREEN], width=0.52, edgecolor="none")
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 8,
                f"{int(h)} ({h/len(y)*100:.1f}%)",
                ha="center",
                fontsize=9.5,
                fontweight="bold",
                color=TXT,
            )
        ax.set_ylim(0, max(counts.values) * 1.18)
        ax.set_ylabel("Samples")
        fig.tight_layout()
        st.pyplot(fig)
        st.caption("In sklearn: 0 = Malignant, 1 = Benign. Stratified 80/20 split (`random_state = 42`).")

    with right:
        st.subheader("Structure of the 30 Features")
        card(
            "There are <b>10 core cell-nuclei measurements</b>:<br>"
            "radius, texture, perimeter, area, smoothness, compactness, concavity, "
            "concave points, symmetry, and fractal dimension.<br><br>"
            "Each measurement is computed in <b>3 versions</b>:<br>"
            "• <b>mean</b> — average across nuclei<br>"
            "• <b>error</b> — standard error<br>"
            "• <b>worst</b> — mean of the three largest values"
        )

    st.subheader("Sample Records")
    df = pd.DataFrame(X, columns=feature_names)
    df.insert(0, "diagnosis", pd.Series(y).map({0: "Malignant", 1: "Benign"}))
    st.dataframe(df.head(10), use_container_width=True)

# ================================================================== 03
elif page == PAGES[2]:
    st.header("Baseline Random Forest")
    card("The baseline is a default scikit-learn <b>RandomForestClassifier</b> trained on <b>all 30 features</b>.")

    with st.spinner("Running 5-fold cross-validation..."):
        b_auc, b_acc = baseline_cv()

    st.subheader("5-Fold Cross-Validation (Training Set)")
    c = st.columns(2)
    c[0].metric("CV ROC-AUC", f"{b_auc:.4f}")
    c[1].metric("CV Accuracy", f"{b_acc*100:.2f}%")

    st.subheader("Held-Out Test Set (114 Samples)")
    c = st.columns(2)
    c[0].metric("Test ROC-AUC", f"{all_auc:.4f}")
    c[1].metric("Test Accuracy", f"{all_acc*100:.2f}%")

    st.warning("Cross-validation scores (training set) and test set scores measure different things—always keep them separate.")

# ================================================================== 04
elif page == PAGES[3]:
    st.header("Genetic Algorithm Configuration")
    cfg = pd.DataFrame(
        {
            "Parameter": [
                "Population size",
                "Generations",
                "Mutation rate",
                "Feature mutation probability",
                "Crossover probability",
                "Tournament size",
                "Elitism",
                "Cross-validation",
                "Random state",
            ],
            "Value": [
                POPULATION_SIZE,
                GENERATIONS,
                MUTATION_RATE,
                INDPB_FEATURE,
                CROSSOVER_PROB,
                TOURNAMENT_K,
                f"{ELITES} individuals",
                f"{CV_FOLDS}-Fold Stratified",
                SEED,
            ],
            "Meaning": [
                "Candidate solutions per generation",
                "Number of evolutionary cycles",
                "Chance a child undergoes mutation",
                "Chance each feature bit flips",
                "Chance two parents are crossed",
                "Candidates compared per selection",
                "Top individuals kept unchanged",
                "Used to evaluate fitness",
                "Ensures reproducible results",
            ],
        }
    )
    st.dataframe(cfg.astype(str), hide_index=True, use_container_width=True)

    st.subheader("Random Forest Hyperparameter Search Space")
    hp_df = pd.DataFrame(
        [(k, f"{lo} to {hi}") for k, (lo, hi) in HP_BOUNDS.items()],
        columns=["Hyperparameter", "Search Range"],
    )
    st.dataframe(hp_df, hide_index=True, use_container_width=True)

# ================================================================== 05
elif page == PAGES[4]:
    st.header("GA Optimization Process")

    st.subheader("Chromosome Representation")
    card(
        "Each individual has <b>35 genes</b>: <b>30 binary genes</b> (1 = include feature, 0 = drop) "
        "+ <b>5 hyperparameter genes</b> for the Random Forest."
    )
    rng0 = random.Random(1)
    ex = demo_individual(rng0)
    st.markdown(bits_html(ex[:n_features], hyper=ex[n_features:]), unsafe_allow_html=True)
    st.caption(
        "Green = feature selected · Soft blush = feature dropped · Amber = "
        "`n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features` (illustrative example)."
    )

    st.subheader("Fitness Function")
    st.latex(
        r"\text{Fitness} = 0.7 \times \text{AUC} + 0.3 \times \text{Accuracy} - 0.02 \times "
        r"\frac{\text{selected features}}{30}"
    )
    st.write(
        "AUC and accuracy are computed via **5-fold stratified cross-validation on the training set**, "
        "so fitness never leaks test-set performance."
    )

    st.subheader("Evolution Across Generations (Full Run: 50 × 20)")
    st.caption("Values from the project's full GA run (matching notebook checkpoints at gen 1, 5, 10, 15, 20).")

    gens_axis = list(range(1, 21))
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = styled_fig(6, 3.6)
        ax.plot(gens_axis, BEST_HIST, color=ACCENT, linewidth=2.4, marker="o", markersize=4, label="Best fitness")
        ax.plot(gens_axis, AVG_HIST, color=BLUE, linewidth=2.0, linestyle="--", label="Average fitness")
        ax.set_title("Fitness Evolution", fontweight="bold")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Fitness Score")
        ax.legend(frameon=True, facecolor=SURFACE, edgecolor=BORDER)
        fig.tight_layout()
        st.pyplot(fig)

    with c2:
        fig, ax = styled_fig(6, 3.6)
        ax.step(gens_axis, FEAT_HIST, where="mid", color=GREEN, linewidth=2.5)
        ax.fill_between(gens_axis, FEAT_HIST, step="mid", color=GREEN, alpha=0.15)
        ax.annotate(
            "Converges to 9 features",
            xy=(11, 9),
            xytext=(12.2, 11.8),
            arrowprops=dict(arrowstyle="->", color=TXT, lw=1.2),
            fontsize=9,
            fontweight="bold",
            color=TXT,
        )
        ax.set_title("Selected Features (Best Individual)", fontweight="bold")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Feature Count")
        ax.set_ylim(6, 16)
        fig.tight_layout()
        st.pyplot(fig)

    card("Best fitness improved from <b>0.9733</b> (13 features) to <b>0.9845</b> (9 features).")

    st.subheader("🔬 Watch a Mini GA Run Live")
    st.caption(
        "Uses the same operators (tournament, two-point crossover, mutation, elitism) with a smaller "
        "budget (smaller forests, 3-fold CV, higher mutation rate) so it runs interactively."
    )
    c1, c2 = st.columns(2)
    pop_n = c1.slider("Population size", 6, 20, 10)
    gens_n = c2.slider("Generations", 3, 10, 5)
    if st.button("▶ Run Mini GA", type="primary"):
        chart, status = st.empty(), st.empty()
        with st.spinner("Evolving population..."):
            h, f, best, bf = run_mini_ga(pop_n, gens_n, chart, status)
        st.success(f"Done! Best fitness **{bf:.4f}** using **{f[-1]}** features.")
        names = [n for n, m in zip(feature_names, best[:n_features]) if m]
        st.write("**Selected features:**", ", ".join(names))

# ================================================================== 05b
elif page == PAGES[5]:
    lab_page()

# ================================================================== 06
elif page == PAGES[6]:
    st.header("Selected Features & Best Hyperparameters")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("9 Selected Features (out of 30)")
        pills_html = "".join(
            f'<div class="feat-pill"><span class="feat-idx">{i:02d}</span><span><b>{f}</b></span></div>'
            for i, f in enumerate(SELECTED, 1)
        )
        st.markdown(pills_html, unsafe_allow_html=True)

    with c2:
        st.subheader("Best Hyperparameters")
        st.dataframe(
            pd.DataFrame(BEST_PARAMS.items(), columns=["Hyperparameter", "Value"]).astype(str),
            hide_index=True,
            use_container_width=True,
        )

    st.subheader("Final Feature Importance")
    imp = final_clf.feature_importances_
    used_names = [feature_names[j] for j in np.where(mask)[0]]
    order = np.argsort(imp)  # ascending for horizontal bar chart (largest at top)

    fig, ax = styled_fig(8, 4.4)
    bars = ax.barh(
        [used_names[k] for k in order],
        imp[order],
        color=ACCENT,
        alpha=0.88,
        height=0.62,
    )
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=9, color=TXT)
    ax.set_xlim(0, max(imp) * 1.15)
    ax.set_xlabel("Impurity-Based Importance")
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("Impurity-based importance reflects how the Random Forest splits data; it is not a causal explanation.")

# ================================================================== 07
elif page == PAGES[7]:
    st.header("Model Performance Evaluation")
    st.caption("Both models trained on the training set and evaluated once on the 114 held-out test samples.")

    c = st.columns(3)
    c[0].metric("Accuracy (GA)", f"{final_acc*100:.2f}%", f"{(final_acc-all_acc)*100:+.2f} pts vs baseline")
    c[1].metric("ROC-AUC (GA)", f"{final_auc:.4f}", f"{final_auc-all_auc:+.4f} vs baseline")
    c[2].metric("Features (GA)", int(mask.sum()), f"{int(mask.sum())-30} vs baseline", delta_color="inverse")

    st.dataframe(
        pd.DataFrame(
            {
                "Metric": ["Accuracy (Test)", "ROC-AUC (Test)", "Number of Features"],
                "Baseline (All 30)": [f"{all_acc*100:.2f}%", f"{all_auc:.4f}", 30],
                "GA Optimized": [f"{final_acc*100:.2f}%", f"{final_auc:.4f}", int(mask.sum())],
            }
        ).astype(str),
        hide_index=True,
        use_container_width=True,
    )

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("ROC Curve Comparison")
        f1, t1, _ = roc_curve(y_test, proba_final)
        f2, t2, _ = roc_curve(y_test, proba_all)
        fig, ax = styled_fig(5.5, 4.6)
        ax.plot(f1, t1, color=ACCENT, linewidth=2.4, label=f"GA-selected (AUC = {final_auc:.3f})")
        ax.plot(f2, t2, color=BLUE, linewidth=2.0, linestyle="--", label=f"All features (AUC = {all_auc:.3f})")
        ax.plot([0, 1], [0, 1], ":", color=MUTED, alpha=0.7)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor=BORDER)
        fig.tight_layout()
        st.pyplot(fig)

    with right:
        st.subheader("Confusion Matrices")
        fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.2))
        fig.patch.set_facecolor(SURFACE)
        configs = [
            ("Baseline (30 feat.)", all_clf, slice(None)),
            ("GA Optimized (9 feat.)", final_clf, mask),
        ]
        for ax, (title, clf, cols) in zip(axes, configs):
            cm = confusion_matrix(y_test, clf.predict(X_test[:, cols]), labels=[0, 1])
            ax.imshow(cm, cmap="RdPu", alpha=0.75)
            ax.set_title(title, fontsize=10, fontweight="bold", color=TXT, pad=8)
            ax.set_xticks([0, 1], ["Mal", "Ben"], fontsize=9, color=TXT)
            ax.set_yticks([0, 1], ["Mal", "Ben"], fontsize=9, color=TXT)
            ax.set_xlabel("Predicted", fontsize=8.5, color=MUTED)
            ax.set_ylabel("Actual", fontsize=8.5, color=MUTED)
            for (r_i, c_i), val in np.ndenumerate(cm):
                ax.text(c_i, r_i, str(val), ha="center", va="center", fontsize=12, fontweight="bold", color=TXT)
        fig.tight_layout()
        st.pyplot(fig)

    st.info("ROC-AUC is identical for both models; the gain is in test accuracy while using 70% fewer features.")

# ================================================================== 08
elif page == PAGES[8]:
    st.header("Prediction Demo")
    st.caption("Adjust the 9 GA-selected features below or load a real sample from the test set.")

    sel_idx = [feature_names.index(f) for f in SELECTED]
    for f, j in zip(SELECTED, sel_idx):
        st.session_state.setdefault(f"s_{f}", float(X[:, j].mean()))

    def load_sample():
        i = np.random.randint(len(X_test))
        for f, j in zip(SELECTED, sel_idx):
            st.session_state[f"s_{f}"] = float(X_test[i, j])
        st.session_state["truth"] = "Malignant" if y_test[i] == 0 else "Benign"

    st.button("🎲 Load Random Test Sample", on_click=load_sample, type="primary")

    cols = st.columns(3)
    vals = []
    for k, (f, j) in enumerate(zip(SELECTED, sel_idx)):
        lo, hi = float(X[:, j].min()), float(X[:, j].max())
        vals.append(cols[k % 3].slider(f, lo, hi, key=f"s_{f}", step=(hi - lo) / 200))

    p = final_clf.predict_proba(np.array([vals]))[0]  # [P(malignant), P(benign)]
    is_mal = p[0] > p[1]
    label = "Malignant" if is_mal else "Benign"
    conf = (p[0] if is_mal else p[1]) * 100
    box_cls = "pred-mal" if is_mal else "pred-ben"
    bar_color = ACCENT if is_mal else GREEN

    truth_note = ""
    if "truth" in st.session_state:
        truth_note = f"<div style='margin-top:8px; font-size:0.88rem;'>Loaded sample ground truth: <b>{st.session_state['truth']}</b></div>"

    st.markdown(
        f"""
        <div class="pred-box {box_cls}">
            <div style="font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em; font-weight:700;">
                Model Prediction
            </div>
            <div style="font-family:'Playfair Display', Georgia, serif; font-size:1.7rem; font-weight:700; margin:4px 0;">
                {label} · {conf:.1f}% confidence
            </div>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width:{conf:.1f}%; background:{bar_color};"></div>
            </div>
            {truth_note}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Educational demo only. Not intended for clinical or medical decisions.")

# ================================================================== 09
else:
    st.header("Conclusion & Limitations")
    st.subheader("Key Findings")
    card(
        f"• The Genetic Algorithm reduced the feature set from <b>30 to 9</b> (70% fewer features).<br>"
        f"• Test accuracy improved from <b>{all_acc*100:.2f}%</b> to <b>{final_acc*100:.2f}%</b> "
        f"(<b>{(final_acc-all_acc)*100:+.2f} points</b>).<br>"
        f"• ROC-AUC remained steady at <b>{final_auc:.4f}</b>.<br>"
        f"• Best Random Forest configuration: <b>474 trees</b>, max depth <b>24</b>, "
        f"min samples split <b>3</b>, min samples leaf <b>4</b>, max features <b>0.155</b>."
    )

    st.subheader("Limitations")
    card(
        "• <b>Single train/test split (114 test samples):</b> the accuracy gain reflects only a few samples (5 errors vs. 2).<br>"
        "• <b>Joint optimization:</b> features and hyperparameters were tuned together, so gains cannot be attributed to feature selection alone.<br>"
        "• <b>CV fitness:</b> fitness was evaluated via cross-validation on the training set, not on the test set.<br>"
        "• <b>Stronger validation:</b> nested cross-validation or an external dataset would provide stronger generalization evidence.<br>"
        "• <b>Interpretability:</b> feature importance describes model behavior, not biological causation.<br>"
        "• <b>Scope:</b> educational project only, not a validated clinical tool."
    )