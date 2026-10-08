"""Build the slice-1 gold sets from one synthetic course PDF. SPEC §12.1.

    python eval/gold/build.py build    write corpus/intro_ml.pdf, dev/rag.jsonl, heldout/rag.jsonl
    python eval/gold/build.py freeze   write MANIFEST.json (sha256 of the corpus and the heldout files)
    python eval/gold/build.py verify   check sizes, strata, gold locations against the PDF, and the manifest
    python eval/gold/build.py build5   write the slice-5 files (calibration/*, heldout/{prereqs,synonyms,claims}.jsonl)
    python eval/gold/build.py freeze5  add every split file to MANIFEST.json (existing entries must be unchanged)

The corpus is generated from `TOPICS`: every paragraph, example and figure is placed at a known
rectangle, so each gold location (source, page, bbox) is exact by construction. Questions are templated
from the same table, so this set measures citation location and refusal, not free-form language
variety. Dev uses topics 0-9, heldout uses topics 10-19 (no topic overlap). `build` refuses to run once
MANIFEST.json exists: the heldout split is frozen.

Coordinates: PDF points, origin top-left (PyMuPDF convention), the same as content_units.bbox.
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
PDF = HERE / "corpus" / "intro_ml.pdf"
SOURCE = "intro_ml.pdf"
DEF_RECT = (72, 100, 523, 190)
DETAIL_RECT = (72, 200, 523, 290)
EXAMPLE_RECT = (72, 300, 523, 400)
FIG_RECT = (72, 420, 523, 640)
CAPTION_RECT = (72, 650, 523, 690)
FIRST_TOPIC_PAGE = 2   # page 1 is the contents page

# term, definition, detail, example question, example solution, (x label, y label, caption), prerequisite term
TOPICS = [
    ("Linear regression",
     "Linear regression models a numeric target as a weighted sum of input features plus a bias term. "
     "It is fitted by choosing the weights that minimise the squared prediction error on the training data.",
     "With one feature the fitted model is a straight line y = w x + b, where w is the slope and b is the intercept.",
     "A model predicts house price as y = 3x + 10 with x in rooms. What is the prediction for x = 4 rooms?",
     "y = 3 * 4 + 10 = 22.",
     ("Number of rooms", "Price", "Figure 1: A regression line fitted to house prices."), None),
    ("Mean squared error",
     "Mean squared error (MSE) is the average of the squared differences between predictions and true values.",
     "Squaring makes every error positive and penalises large errors more strongly than small ones.",
     "Predictions are 2, 4 and 6 and the true values are 3, 4 and 8. What is the MSE?",
     "The errors are -1, 0 and -2. Squared they are 1, 0 and 4, and their mean is 5/3 = 1.67.",
     ("Prediction error", "Squared error", "Figure 2: Squared error grows quadratically with the error."),
     "Linear regression"),
    ("Gradient descent",
     "Gradient descent minimises a loss function by repeatedly moving the parameters a small step "
     "in the direction opposite to the gradient.",
     "Each update is w_new = w_old - eta * gradient, where eta is the learning rate.",
     "With w = 5, gradient = 2 and learning rate eta = 0.1, what is the updated w?",
     "w_new = 5 - 0.1 * 2 = 4.8.",
     ("Parameter value", "Loss", "Figure 3: Gradient descent steps down the loss curve towards the minimum."),
     "Mean squared error"),
    ("Learning rate",
     "The learning rate is the hyperparameter that sets how large each gradient descent step is.",
     "A rate that is too large makes the loss oscillate or diverge, while one that is too small makes training very slow.",
     "Gradient descent uses eta = 0.5 and the gradient is 4. How far does the parameter move in one step?",
     "The step is 0.5 * 4 = 2.",
     ("Training step", "Loss", "Figure 4: Loss curves for small, good and large learning rates."),
     "Gradient descent"),
    ("Overfitting",
     "Overfitting happens when a model fits noise in the training data and therefore performs poorly on new data.",
     "It shows up as a low training error together with a much higher validation error.",
     "A model has training error 0.02 and validation error 0.35. By how much does the validation error exceed the training error?",
     "0.35 - 0.02 = 0.33.",
     ("Model complexity", "Error", "Figure 5: Training error keeps falling while validation error rises again."),
     "Linear regression"),
    ("Regularization",
     "Regularization adds a penalty on large weights to the loss so that the model stays simple and overfits less.",
     "L2 regularization adds lambda times the sum of squared weights to the loss, and L1 adds lambda times "
     "the sum of absolute weights.",
     "With lambda = 0.1 and weights 2 and 3, what L2 penalty is added to the loss?",
     "The penalty is 0.1 * (4 + 9) = 1.3.",
     ("Regularization strength", "Weight size", "Figure 6: Weights shrink as the regularization strength grows."),
     "Overfitting"),
    ("Train-validation split",
     "A train-validation split holds back part of the data to measure how well a model generalizes to unseen examples.",
     "A common split uses 80 percent of the examples for training and 20 percent for validation.",
     "A dataset has 500 examples and an 80/20 split is used. How many validation examples are there?",
     "20 percent of 500 is 100 validation examples.",
     ("Training fraction", "Validation examples", "Figure 7: The data set is divided into a training part and a validation part."),
     "Overfitting"),
    ("Cross-validation",
     "Cross-validation estimates generalization by training and validating the model several times on "
     "different splits of the data.",
     "In k-fold cross-validation the data is cut into k folds and each fold is used once as the validation set.",
     "With 5-fold cross-validation on 200 examples, how many examples are in each fold?",
     "200 / 5 = 40 examples per fold.",
     ("Fold number", "Validation score", "Figure 8: Validation scores of a model across five folds."),
     "Train-validation split"),
    ("Sigmoid function",
     "The sigmoid function maps any real number to a value between 0 and 1 using 1 / (1 + e^-z).",
     "It is symmetric around z = 0, where its output is exactly 0.5.",
     "What is the value of the sigmoid function when z is a very large positive number?",
     "The sigmoid output approaches 1.",
     ("Input z", "Sigmoid output", "Figure 9: The sigmoid curve saturates near 0 and 1."), None),
    ("Logistic regression",
     "Logistic regression predicts the probability of a binary class by passing a linear score through the sigmoid function.",
     "The predicted class is 1 when the probability is above a threshold, usually 0.5.",
     "A logistic regression model has linear score 0. What probability does the sigmoid give?",
     "sigmoid(0) = 1 / (1 + e^0) = 0.5.",
     ("Linear score", "Probability", "Figure 10: The S-shaped probability curve of a logistic regression model."),
     "Sigmoid function"),
    ("Decision boundary",
     "A decision boundary is the surface where a classifier switches from predicting one class to another.",
     "For logistic regression with two features the boundary is a straight line where the probability equals 0.5.",
     "A boundary is the line x1 + x2 = 4. What is x1 + x2 for the point (3, 2), and on which side of the boundary does it lie?",
     "3 + 2 = 5, which is greater than 4, so the point lies on the positive side.",
     ("Feature x1", "Feature x2", "Figure 11: A straight decision boundary separating two classes."),
     "Logistic regression"),
    ("K-nearest neighbors",
     "K-nearest neighbors classifies a point by the majority class among the k training points closest to it.",
     "It has no training phase, because it stores the data and computes distances only at prediction time.",
     "With k = 3 the nearest neighbors have classes A, B and A. Which class is predicted?",
     "Class A wins two votes to one.",
     ("Feature x1", "Feature x2", "Figure 12: A query point and its three nearest neighbors."), None),
    ("Entropy",
     "Entropy measures the impurity or uncertainty of a set of labels as minus the sum of p log2 p over the classes.",
     "A set with only one class has entropy 0, and a two-class set split evenly has entropy 1 bit.",
     "A set has two classes with probabilities 0.5 and 0.5. What is its entropy in bits?",
     "-(0.5 log2 0.5 + 0.5 log2 0.5) = 1 bit.",
     ("Probability of class 1", "Entropy in bits", "Figure 13: Entropy of a two-class set peaks at probability 0.5."), None),
    ("Information gain",
     "Information gain is the reduction in entropy obtained by splitting a set on a feature.",
     "Decision trees choose the split with the highest information gain at each node.",
     "A node has entropy 1.0 and the weighted entropy of its children after a split is 0.4. What is the information gain?",
     "1.0 - 0.4 = 0.6 bits.",
     ("Candidate split", "Information gain", "Figure 14: Information gain of three candidate splits."), "Entropy"),
    ("Decision tree",
     "A decision tree predicts by asking a sequence of yes or no questions about the features, following one "
     "branch at each question.",
     "Each internal node tests one feature and each leaf holds a prediction.",
     "A tree has depth 3 and every internal node has two children. What is the maximum number of leaves?",
     "2^3 = 8 leaves.",
     ("Tree depth", "Number of leaves", "Figure 15: The number of leaves doubles with every level of depth."),
     "Information gain"),
    ("Naive Bayes",
     "Naive Bayes classifies with Bayes' rule under the assumption that features are independent given the class.",
     "The class score is the prior probability multiplied by the likelihood of each feature.",
     "The prior of a class is 0.4 and two independent feature likelihoods are 0.5 and 0.2. What is the unnormalized score?",
     "0.4 * 0.5 * 0.2 = 0.04.",
     ("Class", "Posterior probability", "Figure 16: Posterior probabilities computed by naive Bayes for two classes."),
     None),
    ("Support vector machine",
     "A support vector machine finds the separating hyperplane with the largest margin between the classes.",
     "The support vectors are the training points closest to the boundary and they alone define it.",
     "The margin boundaries lie at distance 1.5 from the hyperplane on each side. What is the total margin width?",
     "1.5 + 1.5 = 3.",
     ("Feature x1", "Feature x2", "Figure 17: The maximum margin hyperplane and its support vectors."),
     "Decision boundary"),
    ("K-means clustering",
     "K-means clustering groups unlabeled points into k clusters by assigning each point to the nearest centroid "
     "and recomputing the centroids.",
     "The algorithm repeats the assignment and update steps until the assignments stop changing.",
     "A cluster contains the points 2, 4 and 9 on a line. Where is its new centroid?",
     "The mean is (2 + 4 + 9) / 3 = 5.",
     ("Feature x1", "Feature x2", "Figure 18: Three clusters with their centroids."), "K-nearest neighbors"),
    ("Principal component analysis",
     "Principal component analysis reduces dimensionality by projecting the data onto the directions of greatest variance.",
     "The first principal component is the direction that captures the most variance in the data.",
     "Three components explain 50, 30 and 20 percent of the variance. What share do the first two explain together?",
     "50 + 30 = 80 percent.",
     ("Principal component", "Explained variance", "Figure 19: Variance explained by each principal component."), None),
    ("Neural network",
     "A neural network is a stack of layers of units, each computing a weighted sum of its inputs followed by "
     "a nonlinear activation.",
     "Training adjusts the weights by gradient descent, using gradients computed with backpropagation.",
     "A layer has 4 inputs and 3 units and each unit has one bias. How many parameters does the layer have?",
     "4 * 3 weights plus 3 biases gives 15 parameters.",
     ("Layer", "Number of units", "Figure 20: Units per layer in a small network."), "Gradient descent"),
]
TERM_IDX = {t[0]: i for i, t in enumerate(TOPICS)}

AMBIGUOUS = [
    "How does it work?", "Why does it matter?", "Is it better?", "What about the other one?",
    "Can you explain that again?", "Which one should I use?", "What is the difference?", "Does that always hold?",
    "How many are there?", "Is it fast?", "When does it fail?"]
OFF_MATERIAL = [
    "Who won the 1966 FIFA World Cup?", "What is the capital of Australia?", "How do I bake sourdough bread?",
    "When did the Roman Empire fall?", "What is the boiling point of ethanol?", "Who wrote the novel Middlemarch?",
    "How many moons does Jupiter have?", "What year did the Berlin Wall come down?",
    "How do I change a flat bicycle tire?", "What is the tallest mountain in South America?",
    "Which vitamins are found in citrus fruit?", "Who painted the ceiling of the Sistine Chapel?",
    "What is the speed of sound in air?", "How do vaccines trigger an immune response?",
    "What is the plot of the opera La Traviata?", "Which river flows through Vienna?",
    "What causes the northern lights?", "How is cheddar cheese aged?", "Who founded the Mughal Empire?",
    "What is the chemical formula of table salt?", "How long does it take to fly from Paris to Tokyo?",
    "What is the rule for offside in football?", "Who discovered penicillin?", "How do tides work?"]


def page_of(i: int) -> int:
    return FIRST_TOPIC_PAGE + i


def build_corpus() -> None:
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(pymupdf.Rect(72, 60, 523, 100), "Introduction to Machine Learning: Course Notes",
                        fontsize=18, fontname="helv")
    contents = "Contents. " + " ".join(f"{i + 1}. {t[0]}." for i, t in enumerate(TOPICS))
    page.insert_textbox(pymupdf.Rect(*DEF_RECT), contents, fontsize=11, fontname="helv")
    for i, (term, definition, detail, eq, es, (xl, yl, cap), _pre) in enumerate(TOPICS):
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(pymupdf.Rect(72, 50, 523, 90), f"{i + 1}. {term}", fontsize=18, fontname="helv")
        page.insert_textbox(pymupdf.Rect(*DEF_RECT), definition, fontsize=11, fontname="helv")
        page.insert_textbox(pymupdf.Rect(*DETAIL_RECT), detail, fontsize=11, fontname="helv")
        page.insert_textbox(pymupdf.Rect(*EXAMPLE_RECT), f"Worked example. {eq} Solution. {es}", fontsize=11, fontname="helv")
        x0, y0, x1, y1 = FIG_RECT
        ax0, ay0, ax1, ay1 = x0 + 50, y0 + 10, x1 - 20, y1 - 50     # plot area
        shape = page.new_shape()
        shape.draw_line((ax0, ay1), (ax1, ay1))
        shape.draw_line((ax0, ay1), (ax0, ay0))
        shape.draw_polyline([(ax0 + (ax1 - ax0) * k / 10, ay1 - (ay1 - ay0) * (0.15 + 0.7 * ((k / 10) ** (1 + i % 3))))
                             for k in range(11)])
        shape.finish(width=1.5, color=(0, 0, 0.6), closePath=False)
        shape.commit()
        page.insert_textbox(pymupdf.Rect(ax0, ay1 + 8, ax1, ay1 + 30), xl, fontsize=10, fontname="helv", align=1)
        page.insert_textbox(pymupdf.Rect(x0, ay0, ax0 - 4, ay0 + 60), yl, fontsize=9, fontname="helv")
        page.insert_textbox(pymupdf.Rect(*CAPTION_RECT), cap, fontsize=10, fontname="helv")
    doc.set_metadata({})
    PDF.parent.mkdir(parents=True, exist_ok=True)
    doc.save(PDF, garbage=4, deflate=True)


def loc(i: int, rect) -> dict:
    return {"source": SOURCE, "page": page_of(i), "bbox": list(map(float, rect))}


def q_direct(i, k):
    term = TOPICS[i][0]
    text = [f"What is {term.lower()}?", f"Define {term.lower()}.", f"Explain what {term.lower()} means in this course."][k % 3]
    return text, "direct", [loc(i, DEF_RECT)], TOPICS[i][1]


def q_multi(i, j):
    a, b = TOPICS[i][0].lower(), TOPICS[j][0].lower()
    return (f"How do {a} and {b} differ?", "multi_source", [loc(i, DEF_RECT), loc(j, DEF_RECT)],
            f"{TOPICS[i][1]} {TOPICS[j][1]}")


def q_diagram(i):
    term, (xl, _yl, cap) = TOPICS[i][0], (TOPICS[i][5][0], TOPICS[i][5][1], TOPICS[i][5][2])
    return (f"In the figure about {term.lower()}, what is on the horizontal axis?", "diagram",
            [loc(i, FIG_RECT)], f"{xl}. {cap}")


def q_prereq(i, variant=0):
    term, pre = TOPICS[i][0], TOPICS[i][6]
    j = TERM_IDX[pre]
    text = ([f"What should I understand before learning {term.lower()}, and how does {pre.lower()} relate to it?"],
            [f"How does {pre.lower()} connect to {term.lower()}?"])[variant][0]
    return text, "prerequisite", [loc(j, DEF_RECT), loc(i, DEF_RECT)], f"{TOPICS[j][1]} {TOPICS[i][1]}"


def q_numeric(i):
    return TOPICS[i][3], "numerical", [loc(i, EXAMPLE_RECT)], TOPICS[i][4]


def build_gold() -> tuple[list[dict], list[dict]]:
    def rows(prefix, items):
        return [{"id": f"{prefix}{n + 1:03d}", "question": q, "type": t, "gold": g, "reference_answer": a}
                for n, (q, t, g, a) in enumerate(items)]

    dev = ([q_direct(i, i) for i in range(10)]
           + [q_multi(i, i + 1) for i in range(0, 7)]
           + [q_diagram(i) for i in range(6)]
           + [q_prereq(i) for i in range(1, 7)]
           + [q_numeric(i) for i in range(6)]
           + [(q, "ambiguous", [], "Ask the student which concept they mean.") for q in AMBIGUOUS[:3]]
           + [(q, "off_material", [], "") for q in OFF_MATERIAL[:10]])
    held = ([q_direct(i, i) for i in range(10, 20)]
            + [q_multi(i, i + 1 if i < 19 else 10) for i in range(10, 20)]
            + [q_diagram(i) for i in range(10, 20)]
            + [q_prereq(i) for i in (10, 13, 14, 16, 17, 19)] + [q_prereq(i, 1) for i in (10, 13, 14, 16)]
            + [q_numeric(i) for i in range(10, 20)]
            + [(q, "ambiguous", [], "Ask the student which concept they mean.") for q in AMBIGUOUS[3:]]
            + [(q, "off_material", [], "") for q in OFF_MATERIAL[10:]])
    return rows("d", dev), rows("h", held)


# --- Slice 5: calibration split and the remaining heldout files ---------------------------------------------------
# Calibration questions use topics 0-9 with phrasings that dev and heldout do not use; heldout prereqs/synonyms/claims use
# topics 10-19 (like heldout/rag.jsonl). Everything is generated from TOPICS, so labels are exact by construction.

ALIASES = {
    "Linear regression": ["Linear regression model", "Least-squares regression"],
    "Mean squared error": ["Mean squared error (MSE)", "Average squared error"],
    "Gradient descent": ["Steepest descent", "Gradient descent algorithm"],
    "Learning rate": ["Step size", "Learning rate eta"],
    "Overfitting": ["Overfit", "Over-fitting"],
    "Regularization": ["Regularisation", "Weight penalty"],
    "Train-validation split": ["Holdout split", "Train/validation split"],
    "Cross-validation": ["K-fold cross validation", "Cross validation"],
    "Sigmoid function": ["Logistic function", "Sigmoid"],
    "Logistic regression": ["Logit model", "Logistic classifier"],
    "Decision boundary": ["Separating surface", "Class boundary"],
    "K-nearest neighbors": ["KNN", "Nearest neighbour classifier"],
    "Entropy": ["Shannon entropy", "Label impurity"],
    "Information gain": ["Entropy reduction", "Split gain"],
    "Decision tree": ["Classification tree", "Decision-tree model"],
    "Naive Bayes": ["Naive Bayes classifier", "Naive Bayes model"],
    "Support vector machine": ["SVM", "Maximum margin classifier"],
    "K-means clustering": ["K-means", "Kmeans algorithm"],
    "Principal component analysis": ["PCA", "Principal components"],
    "Neural network": ["Artificial neural network", "Neural net"],
}
CAL_TOPICS, HELD_TOPICS = range(0, 10), range(10, 20)
CAL_AMBIGUOUS = ["What is it used for?", "Is this the same as the other method?", "How do I tune it?",
                 "Why is that better?"]
CAL_OFF_MATERIAL = [
    "Who composed the Four Seasons?", "What is the population of Canada?", "How do I remove a wine stain?",
    "Which planet has the longest day?", "What year did the Titanic sink?", "Who invented the telephone?",
    "What is the largest desert in Asia?", "How do bees make honey?", "What is the melting point of iron?",
    "Who was the first person to climb Everest?", "What language is spoken in Brazil?", "How do airplanes stay in the air?"]


def _first(text: str) -> str:
    return text.split(". ")[0].rstrip(".") + "."


def _concept(i: int, alias: str | None = None, *, detail: bool = False) -> str:
    """'name: text' as the taxonomy stage sees a concept. `detail` appends the detail sentence, so the wording differs a little."""
    name, definition, det = TOPICS[i][0], TOPICS[i][1], TOPICS[i][2]
    return f"{alias or name}: {_first(definition)}" + (f" {det}" if detail else "")


def _neighbours(i: int, pool) -> list[int]:
    """Hard negatives for topic i: its prerequisite (if in the pool) and the next topic in the pool."""
    pool = list(pool)
    out = [TERM_IDX[TOPICS[i][6]]] if TOPICS[i][6] and TERM_IDX[TOPICS[i][6]] in pool else []
    nxt = pool[(pool.index(i) + 1) % len(pool)]
    return [*out, nxt]


def build_synonyms(pool) -> list[dict]:
    rows = []
    for i in pool:
        for alias in ALIASES[TOPICS[i][0]]:
            rows.append({"kind": "pair", "a": _concept(i), "b": _concept(i, alias, detail=True), "same": True})
        for j in _neighbours(i, pool):
            rows.append({"kind": "pair", "a": _concept(i), "b": _concept(j, detail=True), "same": False})
    for i in pool:
        alias = ALIASES[TOPICS[i][0]][0]
        rows.append({"kind": "match", "candidate": _concept(i, alias, detail=True), "canonical": _concept(i), "match": True})
        for j in _neighbours(i, pool):
            rows.append({"kind": "match", "candidate": _concept(i, alias, detail=True), "canonical": _concept(j), "match": False})
    return rows


def build_prereqs(pool) -> list[dict]:
    def node(i):
        return {"name": TOPICS[i][0], "definition": _first(TOPICS[i][1])}

    def row(a, b, label):
        return {"a": node(a), "b": node(b), "evidence": [TOPICS[a][1], TOPICS[b][1]], "label": label}

    edges = {(TERM_IDX[TOPICS[i][6]], i) for i in pool if TOPICS[i][6] and TERM_IDX[TOPICS[i][6]] in pool}
    rows = [row(a, b, "a_prereq_of_b") for a, b in sorted(edges)]
    rows += [row(b, a, "b_prereq_of_a") for a, b in sorted(edges)[::2]]
    pool = list(pool)
    ancestors = {i: set() for i in pool}
    for _ in pool:
        for a, b in edges:
            ancestors[b] |= {a} | ancestors[a]
    none = [(a, b) for k, a in enumerate(pool) for b in pool[k + 1:] if a not in ancestors[b] and b not in ancestors[a]]
    step = max(1, len(none) // (len(edges) + 4))
    rows += [row(a, b, "none") for a, b in none[::step][:len(edges) + 4]]
    return rows


def build_crosslinks(pool) -> list[dict]:
    """Keyframe (AI description of a lecture frame) vs slide/page text: linked when they show the same idea."""
    pool = list(pool)
    frame = lambda i: f"A lecture slide titled {TOPICS[i][0]} with a chart: {TOPICS[i][5][2]}"   # noqa: E731
    page = lambda i: f"{TOPICS[i][0]}. {_first(TOPICS[i][1])} {TOPICS[i][5][2]}"                 # noqa: E731
    rows = [{"keyframe": frame(i), "page": page(i), "linked": True} for i in pool]
    rows += [{"keyframe": frame(i), "page": page(pool[(k + 3) % len(pool)]), "linked": False} for k, i in enumerate(pool)]
    rows += [{"keyframe": "A presenter standing next to a projector screen", "page": page(i), "linked": False} for i in pool[:5]]
    return rows


def build_dedup(pool) -> list[dict]:
    """Question-stem pairs: paraphrases (same) vs different questions about the same concept (distinct)."""
    rows = []
    for i in pool:
        t = TOPICS[i][0].lower()
        stem = f"What is {t}?"
        rows += [{"a": stem, "b": f"Define {t}.", "same": True},
                 {"a": f"Which statement about {t} is correct?", "b": f"Which statement about {t} is true?", "same": True},
                 {"a": stem, "b": TOPICS[i][3], "same": False},
                 {"a": stem, "b": f"In the figure about {t}, what is on the horizontal axis?", "same": False}]
    return rows


def _altered(solution: str) -> str:
    import re
    nums = re.findall(r"\d+(?:\.\d+)?", solution)
    return solution.replace(nums[-1], str(round(float(nums[-1]) + 7, 2)).rstrip("0").rstrip("."), 1) if nums else "It is not so."


def build_claims(pool) -> list[dict]:
    """One claim per label and topic. Labels come from how each claim was constructed (verbatim sentence, sentence plus an
    invented fact, sentence cited to the wrong page, altered number), not from human annotation."""
    pool = list(pool)
    rows = []
    for k, i in enumerate(pool):
        page = page_of(i)
        d1 = _first(TOPICS[i][1])
        d2 = _first(TOPICS[pool[(k + 1) % len(pool)]][1])
        cite = [{"source": SOURCE, "page": page}]
        rows += [
            {"claim": d1, "cited_locations": cite, "label": "supported"},
            {"claim": f"{d1[:-1]} and it was first published in 1987 by a committee of engineers.", "cited_locations": cite, "label": "partial"},
            {"claim": d2, "cited_locations": cite, "label": "unsupported"},
            {"claim": _altered(TOPICS[i][4]),
             "cited_locations": cite, "label": "contradicted"},
        ]
    for n, r in enumerate(rows):
        r["id"] = f"c{n + 1:03d}"
    return rows


def build_slice5() -> dict[str, list[dict]]:
    cal, held = CAL_TOPICS, HELD_TOPICS

    def rows(prefix, items):
        return [{"id": f"{prefix}{n + 1:03d}", "question": q, "type": t, "gold": g, "reference_answer": a}
                for n, (q, t, g, a) in enumerate(items)]

    def direct(i):
        term = TOPICS[i][0]
        return f"Tell me what {term.lower()} is.", "direct", [loc(i, DEF_RECT)], TOPICS[i][1]

    def multi(i, j):
        a, b = TOPICS[i][0].lower(), TOPICS[j][0].lower()
        return (f"What is the relationship between {a} and {b}?", "multi_source", [loc(i, DEF_RECT), loc(j, DEF_RECT)],
                f"{TOPICS[i][1]} {TOPICS[j][1]}")

    def diagram(i):
        term = TOPICS[i][0]
        return (f"Which quantity does the plot for {term.lower()} show on the horizontal axis?", "diagram",
                [loc(i, FIG_RECT)], f"{TOPICS[i][5][0]}. {TOPICS[i][5][2]}")

    def prereq(i):
        term, pre = TOPICS[i][0], TOPICS[i][6]
        j = TERM_IDX[pre]
        return (f"Why do I need {pre.lower()} before {term.lower()}?", "prerequisite", [loc(j, DEF_RECT), loc(i, DEF_RECT)],
                f"{TOPICS[j][1]} {TOPICS[i][1]}")

    def numeric(i):
        return f"Work through this example: {TOPICS[i][3]}", "numerical", [loc(i, EXAMPLE_RECT)], TOPICS[i][4]

    cal_rag = rows("c", [direct(i) for i in cal]
                   + [multi(i, i + 2) for i in range(0, 7)]
                   + [diagram(i) for i in range(0, 6)]
                   + [prereq(i) for i in (1, 2, 3, 4, 5, 6, 7, 9)]
                   + [numeric(i) for i in (6, 7, 8, 9)]
                   + [(q, "ambiguous", [], "Ask the student which concept they mean.") for q in CAL_AMBIGUOUS]
                   + [(q, "off_material", [], "") for q in CAL_OFF_MATERIAL])
    return {
        "calibration/rag.jsonl": cal_rag,
        "calibration/synonyms.jsonl": build_synonyms(cal),
        "calibration/prereqs.jsonl": build_prereqs(cal),
        "calibration/crosslinks.jsonl": build_crosslinks(cal),
        "calibration/dedup.jsonl": build_dedup(cal),
        "heldout/synonyms.jsonl": build_synonyms(held),
        "heldout/prereqs.jsonl": build_prereqs(held),
        "heldout/claims.jsonl": build_claims(held),
    }


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_files() -> list[Path]:
    return [PDF, HERE / "heldout" / "rag.jsonl"]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


SPLITS = ("dev", "calibration", "heldout")


def check_manifest() -> None:
    """Refuse to use modified frozen files, or split files the manifest does not list. Tools call this first."""
    m = HERE / "MANIFEST.json"
    if not m.exists():
        return
    listed = json.loads(m.read_text())["sha256"]
    for rel, digest in listed.items():
        if not (HERE / rel).exists() or sha(HERE / rel) != digest:
            raise SystemExit(f"frozen file modified: {rel} does not match MANIFEST.json")
    for split in SPLITS:
        for f in sorted((HERE / split).glob("*.jsonl")):
            if f.relative_to(HERE).as_posix() not in listed:
                raise SystemExit(f"split file not in MANIFEST.json: {f.relative_to(HERE)}")


def verify5() -> list[str]:
    """Slice 5 splits: sizes, strata, label sets, no question shared between splits. Missing files are problems."""
    problems = []
    need = ["calibration/rag.jsonl", "calibration/synonyms.jsonl", "calibration/prereqs.jsonl", "calibration/crosslinks.jsonl",
            "calibration/dedup.jsonl", "heldout/synonyms.jsonl", "heldout/prereqs.jsonl", "heldout/claims.jsonl"]
    data = {rel: read_jsonl(HERE / rel) if (HERE / rel).exists() else None for rel in need}
    problems += [f"{rel} is missing" for rel, rows in data.items() if rows is None]
    cal = data["calibration/rag.jsonl"]
    if cal is not None:
        if len(cal) < 50:
            problems.append(f"calibration/rag has {len(cal)} questions, need >= 50")
        off = sum(r["type"] == "off_material" for r in cal) / max(len(cal), 1)
        if not 0.10 <= off <= 0.30:
            problems.append(f"calibration: off_material share {off:.2f} is not roughly 20%")
        others = {r["question"] for n in ("dev", "heldout") for r in read_jsonl(HERE / n / "rag.jsonl")}
        if {r["question"] for r in cal} & others or len({r["question"] for r in cal}) != len(cal):
            problems.append("calibration/rag shares or repeats a question")
    for rel, key, values in (("heldout/claims.jsonl", "label", {"supported", "partial", "unsupported", "contradicted"}),
                             ("calibration/prereqs.jsonl", "label", {"a_prereq_of_b", "b_prereq_of_a", "none"}),
                             ("heldout/prereqs.jsonl", "label", {"a_prereq_of_b", "b_prereq_of_a", "none"})):
        rows = data.get(rel)
        if rows is not None and {r[key] for r in rows} != values:
            problems.append(f"{rel}: labels {sorted({r[key] for r in rows})} != {sorted(values)}")
    for rel in ("calibration/synonyms.jsonl", "heldout/synonyms.jsonl"):
        rows = data.get(rel)
        if rows is not None and not (any(r.get("same") for r in rows if r["kind"] == "pair") and any(not r["same"] for r in rows if r["kind"] == "pair")
                                     and any(r["match"] for r in rows if r["kind"] == "match") and any(not r["match"] for r in rows if r["kind"] == "match")):
            problems.append(f"{rel}: needs positive and negative pairs and matches")
    return problems


def verify() -> list[str]:
    """Return problems (empty = ok)."""
    import pymupdf
    problems = []
    dev, held = read_jsonl(HERE / "dev" / "rag.jsonl"), read_jsonl(HERE / "heldout" / "rag.jsonl")
    if len(dev) < 40:
        problems.append(f"dev has {len(dev)} questions, need >= 40")
    if len(held) < 60:
        problems.append(f"heldout has {len(held)} questions, need >= 60")
    for name, rows in (("dev", dev), ("heldout", held)):
        types = {}
        for r in rows:
            types[r["type"]] = types.get(r["type"], 0) + 1
        off = types.get("off_material", 0) / max(len(rows), 1)
        if not 0.10 <= off <= 0.30:
            problems.append(f"{name}: off_material share {off:.2f} is not roughly 20%")
        if name == "heldout":
            problems += [f"heldout: type {t} has {types.get(t, 0)} < 8"
                         for t in ("direct", "multi_source", "diagram", "prerequisite", "numerical", "ambiguous", "off_material")
                         if types.get(t, 0) < 8]
        if len({r["id"] for r in rows}) != len(rows) or len({r["question"] for r in rows}) != len(rows):
            problems.append(f"{name}: duplicate ids or questions")
    if {r["question"] for r in dev} & {r["question"] for r in held}:
        problems.append("dev and heldout share a question")
    with pymupdf.open(PDF) as doc:
        for r in dev + held:
            for g in r["gold"]:
                page = doc[g["page"] - 1]
                words = page.get_text("words", clip=pymupdf.Rect(*g["bbox"]))
                if not words:
                    problems.append(f"{r['id']}: no text inside gold bbox on page {g['page']}")
    problems += verify5()
    mf = HERE / "MANIFEST.json"
    if mf.exists():
        try:
            check_manifest()
        except SystemExit as e:
            problems.append(str(e))
    return problems


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "verify"
    if cmd == "build":
        if (HERE / "MANIFEST.json").exists():
            print("MANIFEST.json exists: the heldout split is frozen; refusing to rebuild", file=sys.stderr)
            return 1
        build_corpus()
        dev, held = build_gold()
        write_jsonl(HERE / "dev" / "rag.jsonl", dev)
        write_jsonl(HERE / "heldout" / "rag.jsonl", held)
        print(f"built corpus ({PDF.name}), dev={len(dev)}, heldout={len(held)}")
    elif cmd == "freeze":
        if (HERE / "MANIFEST.json").exists():
            print("already frozen", file=sys.stderr)
            return 1
        (HERE / "MANIFEST.json").write_text(json.dumps(
            {"frozen": True, "sha256": {str(p.relative_to(HERE)): sha(p) for p in manifest_files()}}, indent=2) + "\n")
        print("frozen")
    elif cmd == "build5":
        mf = json.loads((HERE / "MANIFEST.json").read_text())["sha256"] if (HERE / "MANIFEST.json").exists() else {}
        for rel, rows_ in build_slice5().items():
            if rel in mf:
                print(f"{rel} is already in MANIFEST.json; refusing to rewrite it", file=sys.stderr)
                return 1
            write_jsonl(HERE / rel, rows_)
        print("built slice 5 files")
    elif cmd == "freeze5":
        mpath = HERE / "MANIFEST.json"
        data = json.loads(mpath.read_text())
        files = [p for split in SPLITS for p in sorted((HERE / split).glob("*.jsonl"))]
        new = {p.relative_to(HERE).as_posix(): sha(p) for p in files}
        changed = [k for k, v in data["sha256"].items() if new.get(k, v) != v]
        if changed:
            print(f"frozen files changed, refusing: {changed}", file=sys.stderr)
            return 1
        data["sha256"] = {**data["sha256"], **new}
        data["version"] = 2
        mpath.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        print(f"manifest lists {len(data['sha256'])} files")
    elif cmd == "verify":
        probs = verify()
        print("\n".join(probs) or "ok")
        return 1 if probs else 0
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
