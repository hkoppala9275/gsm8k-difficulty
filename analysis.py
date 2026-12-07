"""Predict how many reasoning steps a grade-school math word problem needs, from its text alone.

Data: GSM8K (OpenAI, MIT license) - 8.8K grade-school math word problems with worked solutions.
Label: number of calculation steps in the reference solution (<<...>> annotations), binned into
easy (1-2), medium (3-4), hard (5+).
"""
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, mean_absolute_error
from sklearn.model_selection import cross_val_score, StratifiedKFold

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

def load(name):
    rows = [json.loads(l) for l in open(DATA / name)]
    df = pd.DataFrame(rows)
    df["steps"] = df["answer"].str.count(r"<<")
    return df[df["steps"] > 0].reset_index(drop=True)

def bucket(n):
    return "easy" if n <= 2 else ("medium" if n <= 4 else "hard")

train, test = load("train.jsonl"), load("test.jsonl")
for d in (train, test):
    d["level"] = d["steps"].map(bucket)

# --- Hand-built linguistic features (interpretable) ---
CUES = {
    "fraction_words": r"\b(half|third|quarter|fourth|fifth|fraction)\b",
    "percent": r"%|\bpercent",
    "comparison": r"\b(more|less|fewer|times|twice|thrice|double|triple)\b",
    "per_each": r"\b(each|per|every)\b",
    "time_units": r"\b(hour|hours|minute|minutes|day|days|week|weeks|month|months|year|years)\b",
    "money": r"\$|\bdollars?\b|\bcents?\b",
}
def features(q):
    words = q.split()
    f = {
        "n_words": len(words),
        "n_sentences": max(1, len(re.findall(r"[.?!]", q))),
        "n_numbers": len(re.findall(r"\d+(?:\.\d+)?", q)),
        "avg_word_len": np.mean([len(w) for w in words]),
    }
    for k, pat in CUES.items():
        f[k] = len(re.findall(pat, q, flags=re.I))
    return f

Xh_tr = pd.DataFrame([features(q) for q in train.question])
Xh_te = pd.DataFrame([features(q) for q in test.question])
scaler = StandardScaler().fit(Xh_tr)
Xh_tr_s, Xh_te_s = scaler.transform(Xh_tr), scaler.transform(Xh_te)

tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
Xt_tr, Xt_te = tfidf.fit_transform(train.question), tfidf.transform(test.question)
Xc_tr = hstack([Xt_tr, csr_matrix(Xh_tr_s)]).tocsr()
Xc_te = hstack([Xt_te, csr_matrix(Xh_te_s)]).tocsr()

y_tr, y_te = train.level, test.level
models = {
    "Majority-class baseline": (DummyClassifier(strategy="most_frequent"), Xh_tr_s, Xh_te_s),
    "Linguistic features (logistic)": (LogisticRegression(max_iter=2000, class_weight="balanced"), Xh_tr_s, Xh_te_s),
    "TF-IDF n-grams (logistic)": (LogisticRegression(max_iter=2000, C=2, class_weight="balanced"), Xt_tr, Xt_te),
    "TF-IDF + linguistic (logistic)": (LogisticRegression(max_iter=2000, C=2, class_weight="balanced"), Xc_tr, Xc_te),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
results, preds = [], {}
for name, (m, Xtr, Xte) in models.items():
    cvf1 = cross_val_score(m, Xtr, y_tr, cv=cv, scoring="f1_macro")
    m.fit(Xtr, y_tr)
    p = m.predict(Xte); preds[name] = p
    results.append({"model": name, "cv_macro_f1": cvf1.mean(), "cv_sd": cvf1.std(),
                    "test_macro_f1": f1_score(y_te, p, average="macro"),
                    "test_accuracy": accuracy_score(y_te, p)})
res = pd.DataFrame(results)

# Regression on exact step count (Spearman correlation)
reg = Ridge(alpha=3).fit(Xc_tr, train.steps)
step_pred = reg.predict(Xc_te)
rho, pval = spearmanr(step_pred, test.steps)
mae = mean_absolute_error(test.steps, step_pred)
base_mae = mean_absolute_error(test.steps, np.full(len(test), train.steps.median()))

# Single-feature check: does word count alone predict difficulty?
rho_len, _ = spearmanr(Xh_te.n_words, test.steps)
rho_nums, _ = spearmanr(Xh_te.n_numbers, test.steps)

# Interpretability: top n-grams pushing toward "hard" vs "easy"
lr = models["TF-IDF n-grams (logistic)"][0]
vocab = np.array(tfidf.get_feature_names_out())
cls = list(lr.classes_)
diff = lr.coef_[cls.index("hard")] - lr.coef_[cls.index("easy")]
top_hard = vocab[np.argsort(diff)[-15:][::-1]]
top_easy = vocab[np.argsort(diff)[:15]]

# --- Outputs ---
labels = ["easy", "medium", "hard"]
best = res.iloc[res.test_macro_f1.idxmax()].model
cm = confusion_matrix(y_te, preds[best], labels=labels)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
train.steps.clip(upper=8).value_counts().sort_index().plot.bar(ax=axes[0], color="#4C72B0")
axes[0].set_title("Solution steps per problem (train)"); axes[0].set_xlabel("steps (8 = 8+)"); axes[0].set_ylabel("problems")
r = res.set_index("model")
axes[1].barh(r.index, r.test_macro_f1, color=["#999999", "#4C72B0", "#4C72B0", "#DD8452"])
axes[1].set_xlim(0, 1); axes[1].set_title("Test macro-F1 (3 difficulty levels)"); axes[1].invert_yaxis()
for i, v in enumerate(r.test_macro_f1): axes[1].text(v + 0.01, i, f"{v:.2f}", va="center")
im = axes[2].imshow(cm, cmap="Blues")
axes[2].set_xticks(range(3), labels); axes[2].set_yticks(range(3), labels)
axes[2].set_xlabel("predicted"); axes[2].set_ylabel("actual"); axes[2].set_title(f"Confusion matrix: {best}", fontsize=9)
for i in range(3):
    for j in range(3): axes[2].text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout(); plt.savefig(OUT / "results.png", dpi=150)

res.round(3).to_csv(OUT / "model_comparison.csv", index=False)
summary = {
    "n_train": len(train), "n_test": len(test),
    "level_share_train": train.level.value_counts(normalize=True).round(3).to_dict(),
    "best_model": best,
    "spearman_steps": round(rho, 3), "spearman_p": float(pval),
    "mae_steps": round(mae, 2), "baseline_mae_steps": round(base_mae, 2),
    "spearman_word_count_only": round(rho_len, 3), "spearman_number_count_only": round(rho_nums, 3),
    "top_hard_ngrams": top_hard.tolist(), "top_easy_ngrams": top_easy.tolist(),
}
json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
print(res.round(3).to_string(index=False)); print(json.dumps(summary, indent=2))
