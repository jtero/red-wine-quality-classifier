"""
Small language model (SLM) vs. trained ML classifiers on red wine quality.

Asks a local small language model, run with llama.cpp, whether each test wine is
"good" (quality >= 7), using only its 11 chemical measurements written out as text.
It then compares the language model's ROC-AUC with the bagging and random forest
models from red_wine_quality_classifier.ipynb on the SAME test set, both with and
without the test wines that duplicate training rows.

Two prompting strategies:
  zero-shot : the model sees only the wine's measurements
  few-shot  : the model first sees labeled example wines from the TRAINING set

The language model's score is P(Yes) / (P(Yes) + P(No)) from the token
probabilities of its one-word answer, so it gets a real ROC curve, not just 0/1.

Setup:
    pip install llama-cpp-python huggingface-hub pandas numpy scikit-learn matplotlib
Run (from the repo folder, next to winequality_red.csv):
    python slm_comparison.py --limit 20     # quick test on 20 wines
    python slm_comparison.py                # full test set (480 wines)
"""

import argparse
import math
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import model_selection as ms
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score as _auc, roc_curve, confusion_matrix


def roc_auc_score(y, s):
    # AUC needs both good and not-good wines; tiny --limit runs may not have both
    return _auc(y, s) if len(set(y)) == 2 else float("nan")

FEATURES = ['fixed_acidity', 'volatile_acidity', 'citric_acid', 'residual_sugar',
            'chlorides', 'free_sulfur_dioxide', 'total_sulfur_dioxide', 'density',
            'pH', 'sulphates', 'alcohol']

UNITS = {'fixed_acidity': 'g/L', 'volatile_acidity': 'g/L', 'citric_acid': 'g/L',
         'residual_sugar': 'g/L', 'chlorides': 'g/L', 'free_sulfur_dioxide': 'mg/L',
         'total_sulfur_dioxide': 'mg/L', 'density': 'g/cm3', 'pH': '',
         'sulphates': 'g/L', 'alcohol': '% vol'}

SYSTEM = ("You are a wine expert. Experts rate red wines from 0 to 10, and a wine "
          "counts as good if it scores 7 or higher. Only about 14% of red wines are "
          "good. Answer with exactly one word: Yes or No.")


def describe(row):
    parts = []
    for f in FEATURES:
        unit = f" {UNITS[f]}" if UNITS[f] else ""
        parts.append(f"{f.replace('_', ' ')}: {row[f]:g}{unit}")
    return "; ".join(parts)


def question(row):
    return f"Wine measurements: {describe(row)}.\nIs this wine good (score 7 or higher)?"


def build_messages(row, examples):
    msgs = [{"role": "system", "content": SYSTEM}]
    # The examples come first and stay the same for every wine, so llama.cpp can
    # reuse their cached computation and only process the new wine each time.
    for _, ex in examples.iterrows():
        msgs.append({"role": "user", "content": question(ex)})
        msgs.append({"role": "assistant", "content": "Yes" if ex['good'] == 1 else "No"})
    msgs.append({"role": "user", "content": question(row)})
    return msgs


def score_wine(llm, messages):
    """Return (P(good), raw answer text)."""
    out = llm.create_chat_completion(messages=messages, max_tokens=1, temperature=0.0,
                                     logprobs=True, top_logprobs=20)
    choice = out["choices"][0]
    text = choice["message"]["content"].strip()
    lp_yes, lp_no = -math.inf, -math.inf
    try:
        for cand in choice["logprobs"]["content"][0]["top_logprobs"]:
            tok = cand["token"].strip().lower()
            if tok == "yes":
                lp_yes = max(lp_yes, cand["logprob"])
            elif tok == "no":
                lp_no = max(lp_no, cand["logprob"])
    except (KeyError, IndexError, TypeError):
        pass
    if lp_yes == -math.inf and lp_no == -math.inf:
        # No usable probabilities, so fall back to the hard answer
        return (1.0 if text.lower().startswith("yes") else 0.0), text
    m = max(lp_yes, lp_no)
    p_yes = math.exp(lp_yes - m) / (math.exp(lp_yes - m) + math.exp(lp_no - m))
    return p_yes, text


def load_llm(args):
    from llama_cpp import Llama
    common = dict(n_ctx=4096, logits_all=True, verbose=False, seed=0)
    if args.model_path:
        return Llama(model_path=args.model_path, **common)
    return Llama.from_pretrained(repo_id=args.repo_id, filename=args.filename, **common)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="winequality_red.csv")
    p.add_argument("--repo-id", default="Qwen/Qwen2.5-1.5B-Instruct-GGUF")
    p.add_argument("--filename", default="qwen2.5-1.5b-instruct-q4_k_m.gguf")
    p.add_argument("--model-path", help="Path to a GGUF file you already have (skips download)")
    p.add_argument("--shots", type=int, default=10, help="Number of labeled examples for few-shot (half good, half not)")
    p.add_argument("--limit", type=int, help="Score only the first N test wines (for a quick test)")
    args = p.parse_args()

    # Same data, label and split as red_wine_quality_classifier.ipynb
    wine = pd.read_csv(args.data)
    wine['good'] = (wine['quality'] >= 7).astype(int)
    X, Y = wine[FEATURES], wine['good']
    XTrain, XTest, YTrain, YTest = ms.train_test_split(
        X, Y, test_size=0.3, random_state=7, stratify=Y)

    train_rows = set(XTrain.apply(tuple, axis=1))
    is_copy = XTest.apply(tuple, axis=1).isin(train_rows).to_numpy()
    print(f"Test wines: {len(XTest)} ({is_copy.sum()} duplicate a training wine)")

    # Baselines from the notebook
    scores = {}
    for name, model in [("Bagging", BaggingClassifier(n_estimators=100, random_state=1)),
                        ("RandomForest", RandomForestClassifier(n_estimators=100, random_state=1))]:
        scores[name] = model.fit(XTrain, YTrain).predict_proba(XTest)[:, 1]

    # Few-shot examples: balanced, drawn only from the training set (no leakage)
    train = XTrain.assign(good=YTrain)
    k = args.shots // 2
    examples = pd.concat([train[train.good == 1].sample(k, random_state=0),
                          train[train.good == 0].sample(args.shots - k, random_state=0)]
                         ).sample(frac=1, random_state=0)

    n = args.limit or len(XTest)
    llm = load_llm(args)
    model_name = args.model_path or args.filename
    rows = []
    for strategy, ex in [("SLM zero-shot", examples.iloc[0:0]), (f"SLM {args.shots}-shot", examples)]:
        probs, answers = [], []
        t0 = time.time()
        for i in range(n):
            pr, ans = score_wine(llm, build_messages(XTest.iloc[i], ex))
            probs.append(pr)
            answers.append(ans)
            if (i + 1) % 25 == 0 or i + 1 == n:
                print(f"  {strategy}: {i + 1}/{n} wines, {time.time() - t0:.0f}s")
        full = np.full(len(XTest), np.nan)
        full[:n] = probs
        scores[strategy] = full
        rows.append(pd.DataFrame({"strategy": strategy, "test_index": XTest.index[:n],
                                  "true_good": YTest.iloc[:n].values, "p_good": probs,
                                  "answer": answers}))
    pd.concat(rows).to_csv("slm_predictions.csv", index=False)

    # Compare every model on the same wines
    y = YTest.to_numpy()[:n]
    copy = is_copy[:n]
    results = []
    for name, s in scores.items():
        s = s[:n]
        pred = (s >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        results.append({
            "model": name,
            "AUC": roc_auc_score(y, s),
            "AUC_no_duplicates": roc_auc_score(y[~copy], s[~copy]),
            "accuracy": (pred == y).mean(),
            "good_wines_found": f"{tp} of {tp + fn}",
            "false_alarms": fp,
        })
    results = pd.DataFrame(results).round(3)
    print(f"\nLanguage model: {model_name}\n")
    print(results.to_string(index=False))
    results.to_csv("slm_results.csv", index=False)

    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y, s[:n])
        plt.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, s[:n]):.3f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False positive rate')
    plt.ylabel('True positive rate')
    plt.title('Trained classifiers vs. a local small language model')
    plt.legend()
    plt.savefig('fig_roc_slm.png', dpi=150, bbox_inches='tight')
    print("\nSaved slm_results.csv, slm_predictions.csv and fig_roc_slm.png")


if __name__ == "__main__":
    main()
