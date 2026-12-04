
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from itertools import product
from math import exp


# ==================================================
# PAGE SETUP
# ==================================================

st.set_page_config(
    page_title="Causal Models for Cognition",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    padding-top: 1.2rem;
    padding-bottom: 1rem;
    max-width: 1100px;
}

[data-testid="stHeader"] {
    height: 0;
}

h1 {
    font-size: 1.65rem !important;
}

h2 {
    font-size: 1.25rem !important;
}

[data-testid="stMetricValue"] {
    font-size: 1.65rem;
    color: #247f82;
}

[data-testid="stExpander"] {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

demo = st.query_params.get("demo", "dag")

st.caption(
    "PSYCH 420 | Interactive Tutorial | "
    "Causal Models for Cognition"
)


# ==================================================
# MATHEMATICAL HELPER FUNCTIONS
# ==================================================

# Converts numerical inputs into probabilities
# between 0 and 1.

def sigmoid(x):
    return 1 / (1 + exp(-x))


# Returns the probability of a binary outcome.

def bernoulli(value, probability):

    if value == 1:
        return probability

    return 1 - probability


def pct(probability):
    return f"{100 * probability:.1f}%"


# ==================================================
# CAUSAL BAYESIAN NETWORK
# ==================================================

# L = Loudness of stimulus
# F = Prior focus
# N = Background noise
# S = Sound detection
# A = Attentional shift
#
# Every variable is binary:
# 0 = Low / absent
# 1 = High / present
#
# Joint probability distribution:
#
# P(L,F,N,S,A) =
# P(L) P(F) P(N|F) P(S|L,N) P(A|S,F)


def distribution(
    p_loud=0.5,
    p_focus=0.5,
    noise_focused=0.2,
    noise_unfocused=0.8,
    intervention=None
):

    rows = []

    # Generate all 2^5 = 32 possible combinations
    # of the five binary variables.

    for L, F, N, S, A in product(
        (0, 1), repeat=5
    ):

        # Prior focus influences noise exposure.

        pN = noise_focused if F else noise_unfocused

        # Loudness increases sound detection.
        # Background noise decreases sound detection.

        pS = sigmoid(-1 + 4 * L - 3 * N)

        # Sound detection increases attentional shifts.
        # Prior focus reduces attentional shifts.

        pA = sigmoid(-1 + 3 * S - 3 * F)

        # Observation versus intervention.

        if intervention is None:

            noise_factor = bernoulli(N, pN)

        else:

            # The do-operator replaces the normal
            # mechanism determining background noise.

            noise_factor = float(N == intervention)

        # Calculate the joint probability of this state.

        weight = (
            bernoulli(L, p_loud)
            * bernoulli(F, p_focus)
            * noise_factor
            * bernoulli(S, pS)
            * bernoulli(A, pA)
        )

        rows.append({
            "L": L,
            "F": F,
            "N": N,
            "S": S,
            "A": A,
            "p": weight
        })

    return rows


# ==================================================
# PROBABILITY CALCULATION
# ==================================================

# Calculates marginal and conditional probabilities
# from the joint probability distribution.


def probability(rows, event, given=None):

    given = given or {}

    selected = [
        row for row in rows
        if all(
            row[key] == value
            for key, value in given.items()
        )
    ]

    denominator = sum(
        row["p"] for row in selected
    )

    if denominator == 0:
        return float("nan")

    numerator = sum(
        row["p"]
        for row in selected
        if all(
            row[key] == value
            for key, value in event.items()
        )
    )

    return numerator / denominator


# ==================================================
# DAG DETECTION ALGORITHM
# ==================================================

# Kahn's algorithm:
# Repeatedly remove nodes with no incoming edges.
# If no such nodes remain before the graph is empty,
# the graph contains a directed cycle.


def is_dag(nodes, edges):

    pending = set(nodes)
    remaining = list(edges)

    while pending:

        roots = {
            node for node in pending
            if not any(
                target == node
                for source, target in remaining
            )
        }

        if not roots:
            return False

        pending -= roots

        remaining = [
            (source, target)
            for source, target in remaining
            if source not in roots
        ]

    return True


# ==================================================
# GRAPH VISUALIZATION
# ==================================================

def draw_graph(nodes, edges, positions, cut=None):

    fig, ax = plt.subplots(
        figsize=(8, 2.5),
        facecolor="white"
    )

    ax.set_xlim(-0.5, 8.5)
    ax.set_ylim(-0.6, 3.0)
    ax.axis("off")

    patches = {}

    # Draw each variable.

    for key, label in nodes.items():

        x, y = positions[key]

        color = (
            "#D8EEEA"
            if key not in ("A", "N")
            else "#E6E0F4"
        )

        patch = FancyBboxPatch(
            (x - 0.78, y - 0.33),
            1.56,
            0.66,
            boxstyle="round,pad=0.04",
            facecolor=color,
            edgecolor="#36536A",
            linewidth=1.4,
            zorder=3
        )

        ax.add_patch(patch)

        patches[key] = patch

        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=10,
            color="#172B40",
            zorder=4
        )

    # Draw directional relationships.

    for source, target in edges:

        removed = (source, target) == cut

        connection = "arc3,rad=0"

        if (source, target) == ("A", "L"):
            connection = "arc3,rad=0.35"

        if (source, target) == ("F", "A"):
            connection = "arc3,rad=0.20"

        arrow = FancyArrowPatch(
            positions[source],
            positions[target],
            patchA=patches[source],
            patchB=patches[target],
            arrowstyle="-" if removed else "-|>",
            mutation_scale=17,
            linewidth=2,
            color="#B44D51" if removed else "#247F82",
            linestyle="--" if removed else "-",
            connectionstyle=connection,
            zorder=2
        )

        ax.add_patch(arrow)

        # Mark an arrow removed by an intervention.

        if removed:

            x = (
                positions[source][0]
                + positions[target][0]
            ) / 2

            y = (
                positions[source][1]
                + positions[target][1]
            ) / 2

            ax.text(
                x,
                y,
                "×",
                ha="center",
                va="center",
                color="#B44D51",
                fontsize=20,
                zorder=5
            )

    fig.tight_layout(pad=0.25)

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)


# ==================================================
# ATTENTIONAL FILTERING GRAPH
# ==================================================

def model_graph(
    intervened=False,
    confounded=True,
    stimulus="L: Loudness"
):

    nodes = {
        "L": stimulus,
        "F": "F: Prior focus",
        "N": "N: Noise",
        "S": "S: Detection",
        "A": "A: Attention"
    }

    positions = {
        "L": (1, 2.2),
        "F": (1, 0.3),
        "N": (3.1, 1.1),
        "S": (5.2, 2.2),
        "A": (7.3, 1.1)
    }

    edges = [
        ("L", "S"),
        ("N", "S"),
        ("S", "A"),
        ("F", "A")
    ]

    if confounded:
        edges.append(("F", "N"))

    draw_graph(
        nodes,
        edges,
        positions,
        cut=("F", "N") if intervened else None
    )


# ==================================================
# DEMO 1: BUILD A DIRECTED ACYCLIC GRAPH
# ==================================================

if demo == "dag":

    st.title("01 | Build a Directed Graph")

    st.write(
        "Imagine that a door opens during a lecture. "
        "Which relationships could explain why you "
        "shift your attention?"
    )

    st.subheader("Construct your graph")

    col1, col2, col3 = st.columns(3)

    forward1 = col1.checkbox(
        "Loudness → Detection",
        value=True
    )

    forward2 = col2.checkbox(
        "Detection → Attention",
        value=True
    )

    feedback = col3.checkbox(
        "Attention → Loudness",
        value=False
    )

    edges = []

    if forward1:
        edges.append(("L", "S"))

    if forward2:
        edges.append(("S", "A"))

    if feedback:
        edges.append(("A", "L"))

    draw_graph(
        {
            "L": "Loudness",
            "S": "Detection",
            "A": "Attention"
        },
        edges,
        {
            "L": (1, 1.2),
            "S": (4, 1.2),
            "A": (7, 1.2)
        }
    )

    st.info(
        "Class challenge: What happens if we add an "
        "arrow from attention back to loudness? "
        "Will the graph still be a DAG?"
    )

    reveal = st.checkbox(
        "Check whether this graph is a DAG",
        value=False
    )

    if reveal:

        if is_dag(["L", "S", "A"], edges):

            st.success(
                "ACYCLIC: The algorithm found no "
                "directed cycle."
            )

        else:

            st.error(
                "CYCLIC: The arrows form a directed "
                "loop. This is not a DAG."
            )

    # --------------------------------------------------
    # BEHIND THE ALGORITHM: DAG DETECTION
    # --------------------------------------------------

    with st.expander("Behind the Algorithm — DAG Detection"):

        st.write(
            "Kahn's algorithm repeatedly removes nodes "
            "with no incoming edges to detect directed cycles."
        )

        st.code("""
def is_dag(nodes, edges):

    pending = set(nodes)
    remaining = list(edges)

    while pending:

        roots = {
            node for node in pending
            if not any(
                target == node
                for source, target in remaining
            )
        }

        if not roots:
            return False

        pending -= roots

        remaining = [
            (source, target)
            for source, target in remaining
            if source not in roots
        ]

    return True
""", language="python")

        st.markdown("**How the algorithm works:**")

        st.write(
            "1. Identify nodes without incoming arrows."
        )

        st.write(
            "2. Remove these nodes and their outgoing arrows."
        )

        st.write(
            "3. Repeat until all nodes are removed."
        )

        st.write(
            "If nodes remain but none can be removed, "
            "the graph contains a directed cycle."
        )

    st.caption(
        "A DAG represents a proposed structure. "
        "Acyclicity alone does not establish causality."
    )


# ==================================================
# DEMO 2: BAYESIAN INFERENCE
# ==================================================

elif demo == "bayes":

    st.title("02 | Updating Beliefs from Evidence")

    st.write(
        "Imagine hearing something resembling your "
        "name in a crowded room. How likely is it "
        "that someone actually called you?"
    )

    col1, col2, col3 = st.columns(3)

    prior = col1.slider(
        "Prior: P(X = 1)",
        min_value=0.01,
        max_value=0.99,
        value=0.10,
        step=0.01
    )

    likelihood = col2.slider(
        "Likelihood: P(Y = 1 | X = 1)",
        min_value=0.01,
        max_value=0.99,
        value=0.90,
        step=0.01
    )

    false_alarm = col3.slider(
        "False alarm: P(Y = 1 | X = 0)",
        min_value=0.01,
        max_value=0.99,
        value=0.20,
        step=0.01
    )

    # Law of total probability.

    evidence = (
        likelihood * prior
        + false_alarm * (1 - prior)
    )

    # Bayes' theorem.

    posterior = (
        likelihood * prior / evidence
    )

    st.latex(
        r"P(X=1\mid Y=1)="
        r"\frac{P(Y=1\mid X=1)P(X=1)}{P(Y=1)}"
    )

    st.info(
        "Predict the result: What happens to our "
        "posterior belief if false alarms become "
        "more common?"
    )

    reveal = st.checkbox(
        "Reveal calculated probabilities",
        value=False
    )

    if reveal:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Prior probability",
            pct(prior)
        )

        col2.metric(
            "Probability of evidence",
            pct(evidence)
        )

        col3.metric(
            "Posterior probability",
            pct(posterior)
        )

        st.progress(float(posterior))

        st.latex(
            rf"P(Y=1)=({likelihood:.2f})"
            rf"({prior:.2f})+({false_alarm:.2f})"
            rf"({1-prior:.2f})={evidence:.3f}"
        )

        st.latex(
            rf"P(X=1\mid Y=1)="
            rf"\frac{{{likelihood:.2f}"
            rf"\times {prior:.2f}}}"
            rf"{{{evidence:.3f}}}"
            rf"={posterior:.3f}"
        )

        st.write(
            "The posterior is the updated probability "
            "that someone called your name after "
            "observing the sensory evidence."
        )

    # --------------------------------------------------
    # BEHIND THE ALGORITHM: BAYESIAN INFERENCE
    # --------------------------------------------------

    with st.expander(
        "Behind the Algorithm — Bayesian Inference"
    ):

        st.write(
            "We implement the law of total probability "
            "and Bayes' theorem using basic mathematical "
            "operations."
        )

        st.code("""
# Calculate the probability of observing evidence.

evidence = (
    likelihood * prior
    + false_alarm * (1 - prior)
)

# Calculate the posterior probability.

posterior = likelihood * prior / evidence
""", language="python")

        st.write(
            "Whenever a slider changes, Streamlit "
            "reruns the calculation using the "
            "updated parameters."
        )

        st.latex(
            r"P(Y=1)="
            r"P(Y=1\mid X=1)P(X=1)"
            r"+P(Y=1\mid X=0)P(X=0)"
        )

    st.caption(
        "This is probabilistic inference from "
        "observation, not causal intervention. "
        "All probabilities are hypothetical."
    )


# ==================================================
# DEMO 3: FUNCTIONAL CAUSAL MODEL OF COGNITION
# ==================================================

elif demo == "network":

    st.title("03 | Modelling Attentional Filtering")

    st.write(
        "Can we use a causal Bayesian network to "
        "predict whether someone shifts their attention?"
    )

    scenario = st.selectbox(
        "Choose a stimulus",
        [
            "Door opens during a lecture",
            "Someone calls your name",
            "Phone notification"
        ]
    )

    stimulus_labels = {
        "Door opens during a lecture": "L: Door sound",
        "Someone calls your name": "L: Voice",
        "Phone notification": "L: Phone sound"
    }

    model_graph(
        stimulus=stimulus_labels[scenario]
    )

    col1, col2 = st.columns(2)

    p_loud = col1.slider(
        "Probability of a loud stimulus",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05
    )

    p_focus = col2.slider(
        "Probability of high prior focus",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05
    )

    rows = distribution(
        p_loud=p_loud,
        p_focus=p_focus
    )

    p_detection = probability(
        rows,
        {"S": 1}
    )

    p_attention = probability(
        rows,
        {"A": 1}
    )

    p_attention_loud = probability(
        rows,
        {"A": 1},
        {"L": 1}
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Sound detected",
        pct(p_detection)
    )

    col2.metric(
        "Attention shifts",
        pct(p_attention)
    )

    col3.metric(
        "Attention shifts if loud",
        pct(p_attention_loud)
    )

    st.latex(
        r"P(L,F,N,S,A)="
        r"P(L)P(F)P(N\mid F)"
        r"P(S\mid L,N)P(A\mid S,F)"
    )

    # --------------------------------------------------
    # BEHIND THE ALGORITHM: CAUSAL NETWORK
    # --------------------------------------------------

    with st.expander(
        "Behind the Algorithm — Causal Network"
    ):

        st.markdown(
            "**Step 1: Define conditional probabilities**"
        )

        st.code("""
def sigmoid(x):
    return 1 / (1 + exp(-x))

pS = sigmoid(-1 + 4 * L - 3 * N)

pA = sigmoid(-1 + 3 * S - 3 * F)
""", language="python")

        st.write(
            "The sigmoid function converts weighted "
            "influences into probabilities between 0 and 1."
        )

        st.markdown(
            "**Step 2: Enumerate all possible states**"
        )

        st.code("""
for L, F, N, S, A in product((0, 1), repeat=5):
""", language="python")

        st.write(
            "Five binary variables produce 32 possible "
            "combinations of states."
        )

        st.markdown(
            "**Step 3: Calculate joint probabilities**"
        )

        st.code("""
weight = (
    bernoulli(L, p_loud)
    * bernoulli(F, p_focus)
    * noise_factor
    * bernoulli(S, pS)
    * bernoulli(A, pA)
)
""", language="python")

        st.latex(
            r"P(L,F,N,S,A)="
            r"P(L)P(F)P(N\mid F)"
            r"P(S\mid L,N)P(A\mid S,F)"
        )

        st.write(
            "Each state receives a probability based "
            "on the conditional relationships defined "
            "by the causal graph."
        )

        st.markdown(
            "**Step 4: Calculate the predicted outcome**"
        )

        st.code("""
p_attention = probability(rows, {"A": 1})
""", language="python")

        st.write(
            "We sum the probability of all states "
            "in which an attentional shift occurs."
        )

        st.metric(
            "Current calculated probability of attention shift",
            pct(p_attention)
        )

    # --------------------------------------------------
    # MATHEMATICAL MODEL
    # --------------------------------------------------

    with st.expander(
        "Explore the mathematical model"
    ):

        st.subheader("1. Variables")

        st.table([
            {
                "Variable": "L",
                "Meaning": "Stimulus loudness"
            },
            {
                "Variable": "F",
                "Meaning": "Prior focus"
            },
            {
                "Variable": "N",
                "Meaning": "Background noise"
            },
            {
                "Variable": "S",
                "Meaning": "Sound detection"
            },
            {
                "Variable": "A",
                "Meaning": "Attentional shift"
            }
        ])

        st.subheader(
            "2. Conditional probability functions"
        )

        st.latex(
            r"P(S=1\mid L,N)="
            r"\sigma(-1+4L-3N)"
        )

        st.write(
            "A louder stimulus increases the probability "
            "of sound detection. Background noise "
            "decreases it."
        )

        st.latex(
            r"P(A=1\mid S,F)="
            r"\sigma(-1+3S-3F)"
        )

        st.write(
            "Detecting the sound increases the "
            "probability of shifting attention. "
            "Prior focus reduces that probability."
        )

        st.subheader("3. Sigmoid function")

        st.latex(
            r"\sigma(x)=\frac{1}{1+e^{-x}}"
        )

        st.write(
            "The sigmoid converts numerical inputs "
            "into probabilities between zero and one."
        )

        st.subheader("4. Background noise")

        st.latex(
            r"P(N=1\mid F=1)=0.2"
        )

        st.latex(
            r"P(N=1\mid F=0)=0.8"
        )

        st.write(
            "For this hypothetical example, we assume "
            "that highly focused students tend to "
            "choose quieter environments."
        )

        st.subheader(
            "5. Structural equations and random noise"
        )

        st.latex(
            r"S=\mathbb{1}"
            r"\left[U_S<\sigma(-1+4L-3N)\right]"
        )

        st.latex(
            r"A=\mathbb{1}"
            r"\left[U_A<\sigma(-1+3S-3F)\right]"
        )

        st.latex(
            r"U_S,U_A\overset{iid}{\sim}"
            r"\mathrm{Uniform}(0,1)"
        )

        st.write(
            "Independent random variables represent "
            "unexplained variation in detection and "
            "attention. The indicator function equals "
            "one when the condition is satisfied."
        )

        st.write(
            "These equations provide a stochastic "
            "interpretation of the conditional "
            "probabilities. The program calculates "
            "the exact probability distribution "
            "rather than sampling random outcomes."
        )

        st.subheader(
            "6. Joint probability distribution"
        )

        st.write(
            "Each variable is binary. Therefore, the "
            "network has 2⁵ = 32 possible states. "
            "The code calculates the probability of "
            "each state and sums relevant states "
            "to obtain predictions."
        )

        st.dataframe(
            [
                {
                    "L": row["L"],
                    "F": row["F"],
                    "N": row["N"],
                    "S": row["S"],
                    "A": row["A"],
                    "Probability": round(row["p"], 6)
                }
                for row in rows
            ],
            hide_index=True
        )

        total = sum(
            row["p"] for row in rows
        )

        if abs(total - 1) < 1e-10:

            st.success(
                f"Total joint probability = {total:.6f}"
            )

        else:

            st.error(
                "The probability distribution "
                "does not sum to one."
            )

    # --------------------------------------------------
    # GENERALIZABILITY AND LIMITATIONS
    # --------------------------------------------------

    with st.expander(
        "Generalizability and Model Limitations"
    ):

        st.markdown(
            "**Can this model be applied to real data?**"
        )

        st.write(
            "The current coefficients are hypothetical. "
            "Experimental data could be collected by "
            "manipulating stimulus loudness and "
            "background noise and recording sound "
            "detection and attentional responses."
        )

        st.latex(
            r"P(S=1\mid L,N)="
            r"\sigma(\beta_0+\beta_1L+\beta_2N)"
        )

        st.write(
            "Logistic regression could then be used "
            "to estimate these coefficients from "
            "experimental observations."
        )

        st.markdown(
            "**Can the framework model other processes?**"
        )

        st.table([
            {
                "Process": "Attention",
                "Variables": "Loudness, noise, focus",
                "Outcome": "Attentional shift"
            },
            {
                "Process": "Memory",
                "Variables": "Attention, repetition",
                "Outcome": "Successful recall"
            },
            {
                "Process": "Decision-making",
                "Variables": "Reward, risk, experience",
                "Outcome": "Choice"
            },
            {
                "Process": "Perception",
                "Variables": "Contrast, visual clutter",
                "Outcome": "Stimulus recognition"
            }
        ])

        st.write(
            "The probability calculation framework "
            "can be adapted to different causal graphs, "
            "but the variables and equations must "
            "be specified for each cognitive process."
        )

        st.warning(
            "Fitting parameters to data does not "
            "automatically establish causality. "
            "Causal assumptions require theoretical "
            "and experimental justification."
        )

    st.info(
        "Class challenge: Increase prior focus. "
        "Can you predict what will happen to the "
        "probability of shifting attention? "
        "Consider both the direct effect of focus "
        "and its influence on noise exposure."
    )

    st.caption(
        "Changing the stimulus changes the example "
        "labels, not the numerical parameters. "
        "All scenarios use the same illustrative "
        "model. The parameters are hypothetical "
        "and are not fitted to experimental data."
    )


# ==================================================
# DEMO 4: OBSERVATION VERSUS INTERVENTION
# ==================================================

elif demo == "intervention":

    st.title("04 | Observation vs. Intervention")

    st.write(
        "Does background noise cause changes in "
        "attention, or do students in noisy environments "
        "already differ in their level of focus?"
    )

    col1, col2 = st.columns(2)

    p_loud = col1.slider(
        "Probability of a loud stimulus",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05
    )

    p_focus = col2.slider(
        "Probability of high prior focus",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05
    )

    confounded = st.checkbox(
        "Focused students tend to choose quieter seats",
        value=True
    )

    # Introduce or remove confounding.

    if confounded:

        noise_focused = 0.20
        noise_unfocused = 0.80

    else:

        noise_focused = 0.50
        noise_unfocused = 0.50

    noise = st.radio(
        "Choose the noise level",
        [
            "Low noise",
            "High noise"
        ],
        horizontal=True,
        index=1
    )

    n = 1 if noise == "High noise" else 0

    # Display the graph after intervention.

    model_graph(
        intervened=True,
        confounded=confounded
    )

    if confounded:

        st.caption(
            "The dashed red arrow represents the "
            "causal relationship removed by "
            "the intervention."
        )

    else:

        st.caption(
            "Prior focus no longer determines "
            "noise exposure."
        )

    # Observational probability distribution.

    observed = distribution(
        p_loud=p_loud,
        p_focus=p_focus,
        noise_focused=noise_focused,
        noise_unfocused=noise_unfocused
    )

    # Interventional probability distribution.

    manipulated = distribution(
        p_loud=p_loud,
        p_focus=p_focus,
        noise_focused=noise_focused,
        noise_unfocused=noise_unfocused,
        intervention=n
    )

    # Calculate observational probability.

    observational_probability = probability(
        observed,
        {"A": 1},
        {"N": n}
    )

    # Calculate interventional probability.

    interventional_probability = probability(
        manipulated,
        {"A": 1}
    )

    # Calculate backdoor adjustment separately.

    adjusted_probability = sum(
        probability(
            observed,
            {"A": 1},
            {"N": n, "F": f}
        )
        * probability(
            observed,
            {"F": f}
        )
        for f in (0, 1)
    )

    st.info(
        "Predict the result: Will observing students "
        "in noisy environments produce the same "
        "result as experimentally manipulating "
        "their background noise?"
    )

    reveal = st.checkbox(
        "Reveal observation versus intervention",
        value=False
    )

    if reveal:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Observational probability",
            pct(observational_probability)
        )

        col2.metric(
            "Interventional probability",
            pct(interventional_probability)
        )

        col3.metric(
            "Backdoor adjusted",
            pct(adjusted_probability)
        )

        # Compare probabilities visually.

        fig, ax = plt.subplots(
            figsize=(7, 2.8)
        )

        labels = [
            "Observation",
            "Intervention",
            "Backdoor adjusted"
        ]

        values = [
            observational_probability * 100,
            interventional_probability * 100,
            adjusted_probability * 100
        ]

        bars = ax.bar(
            labels,
            values,
            color=[
                "#8798BE",
                "#247F82",
                "#9ACFC5"
            ],
            width=0.55
        )

        ax.set_ylim(0, 110)

        ax.set_yticks([0, 25, 50, 75, 100])

        ax.set_ylabel(
            "Probability of attention shift (%)"
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for bar, value in zip(bars, values):

            ax.text(
                bar.get_x()
                + bar.get_width() / 2,
                value + 2,
                f"{value:.1f}%",
                ha="center",
                fontsize=11
            )

        fig.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)

        # Compare causal outcomes at both noise levels.

        low_noise = probability(
            distribution(
                p_loud,
                p_focus,
                noise_focused,
                noise_unfocused,
                intervention=0
            ),
            {"A": 1}
        )

        high_noise = probability(
            distribution(
                p_loud,
                p_focus,
                noise_focused,
                noise_unfocused,
                intervention=1
            ),
            {"A": 1}
        )

        causal_effect = (
            high_noise - low_noise
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Observation − intervention",
            f"{100 * (observational_probability - interventional_probability):+.1f} pp"
        )

        col2.metric(
            "Causal effect: High vs. low noise",
            f"{100 * causal_effect:+.1f} pp"
        )

        if confounded:

            st.warning(
                "Prior focus influences both noise "
                "exposure and attention. Therefore, "
                "the observational probability may "
                "differ from the interventional "
                "probability."
            )

        else:

            st.success(
                "Without the confounding relationship, "
                "observation and intervention are "
                "equivalent in this model."
            )

    # --------------------------------------------------
    # BEHIND THE ALGORITHM: CAUSAL INTERVENTION
    # --------------------------------------------------

    with st.expander(
        "Behind the Algorithm — Causal Intervention"
    ):

        st.markdown(
            "**Step 1: Implement the do-operator**"
        )

        st.code("""
if intervention is None:

    noise_factor = bernoulli(N, pN)

else:

    noise_factor = float(N == intervention)
""", language="python")

        st.write(
            "Under observation, background noise depends "
            "on prior focus. Under intervention, we "
            "replace that mechanism with a fixed value."
        )

        st.markdown(
            "**Step 2: Compare the probabilities**"
        )

        st.code("""
observational_probability = probability(
    observed,
    {"A": 1},
    {"N": n}
)

interventional_probability = probability(
    manipulated,
    {"A": 1}
)
""", language="python")

        st.latex(
            r"P(A=1\mid N=n)"
            r"\quad \mathrm{vs.} \quad"
            r"P(A=1\mid do(N=n))"
        )

        st.markdown(
            "**Step 3: Apply backdoor adjustment**"
        )

        st.code("""
adjusted_probability = sum(
    probability(
        observed,
        {"A": 1},
        {"N": n, "F": f}
    )
    * probability(observed, {"F": f})
    for f in (0, 1)
)
""", language="python")

        st.latex(
            r"P(A=1\mid do(N=n))="
            r"\sum_f P(A=1\mid N=n,F=f)P(F=f)"
        )

        st.write(
            "We account for the confounding variable "
            "by weighting the conditional outcomes "
            "by the population distribution "
            "of prior focus."
        )

    # --------------------------------------------------
    # MATHEMATICAL EXPLANATION
    # --------------------------------------------------

    with st.expander(
        "Explore the do-operator and backdoor adjustment"
    ):

        st.subheader("Observational probability")

        st.latex(
            r"P(A=1\mid N=n)"
        )

        st.write(
            "What is the probability of shifting "
            "attention among students who are "
            "observed at a particular noise level?"
        )

        st.subheader("Interventional probability")

        st.latex(
            r"P(A=1\mid do(N=n))"
        )

        st.write(
            "What is the probability of shifting "
            "attention if we deliberately set "
            "background noise to a particular level?"
        )

        st.subheader("Backdoor adjustment")

        st.latex(
            r"P(A=1\mid do(N=n))="
            r"\sum_f P(A=1\mid N=n,F=f)P(F=f)"
        )

        st.write(
            "When confounding is enabled, prior focus "
            "creates a backdoor path between noise "
            "and attention."
        )

        st.latex(
            r"N\leftarrow F\rightarrow A"
        )

        st.write(
            "Adjusting for focus allows us to identify "
            "the interventional probability under "
            "the assumed causal graph."
        )

        if reveal:

            st.metric(
                "Backdoor-adjusted probability",
                pct(adjusted_probability)
            )

            difference = abs(
                adjusted_probability
                - interventional_probability
            )

            if difference < 1e-10:

                st.success(
                    "The backdoor-adjusted result matches "
                    "the interventional result."
                )

        st.subheader("Truncated factorization")

        st.latex(
            r"P(L,F,S,A\mid do(N=n))="
            r"P(L)P(F)P(S\mid L,N=n)P(A\mid S,F)"
        )

        st.write(
            "The intervention removes the original "
            "probability mechanism P(N|F) and fixes "
            "noise at the selected level. All other "
            "causal mechanisms remain unchanged."
        )

    st.caption(
        "This demonstration illustrates causal "
        "intervention and backdoor adjustment. "
        "It is not an implementation of every rule "
        "of do-calculus, and the model parameters "
        "are hypothetical."
    )


# ==================================================
# INVALID DEMO URL
# ==================================================

else:

    st.error(
        "Unknown demonstration. "
        "Choose dag, bayes, network, or intervention."
    )
