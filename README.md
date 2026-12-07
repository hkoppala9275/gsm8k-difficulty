# How Hard Is This Math Problem? Predicting Word-Problem Difficulty from Text

Teachers and adaptive-learning systems need to know how demanding a problem is before a student sees it. This project asks a simple question: **can the wording of a grade-school math word problem alone predict how many reasoning steps it takes to solve?**

## Data
[GSM8K](https://github.com/openai/grade-school-math) (OpenAI, MIT license): 8,792 grade-school math word problems with step-by-step reference solutions.

- **Label:** number of calculation steps in the reference solution (each `<<...>>` annotation is one step), grouped into **easy (1–2)**, **medium (3–4)** and **hard (5+)**.
- Problems whose solutions had no step annotations were dropped (95 train, 18 test), leaving 7,378 train and 1,301 test problems.
- Class balance (train): 35% easy, 48% medium, 17% hard.

## Method
Four models, all evaluated with 5-fold stratified cross-validation on the training set and once on GSM8K's held-out test set:

1. **Majority-class baseline** (always predicts "medium")
2. **Linguistic features** + logistic regression: word, sentence and number counts, average word length, and counts of cue words for fractions, percents, comparisons ("twice", "more than"), rates ("each", "per"), time units and money
3. **TF-IDF unigrams and bigrams** + logistic regression
4. **TF-IDF + linguistic features combined** + logistic regression

Logistic models use balanced class weights so the rarer "hard" class is not ignored. A ridge regression on the exact step count is reported as well.

## Results

| Model | CV macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|
| Majority-class baseline | 0.22 | 0.22 | 0.50 |
| Linguistic features | 0.52 | 0.48 | 0.48 |
| TF-IDF n-grams | 0.48 | 0.48 | 0.49 |
| **TF-IDF + linguistic** | **0.57** | **0.56** | **0.56** |

![results](results/results.png)

- The combined model **reaches 2.5× the baseline's macro-F1** (0.56 vs 0.22); the two feature sets carry complementary signal.
- Predicted step counts correlate with actual steps at **Spearman ρ = 0.60** (p < 0.001), cutting mean absolute error from 1.04 to 0.84 steps.
- Length alone is a weak proxy: word count (ρ = 0.35) and number count (ρ = 0.37) explain much less than the full model.
- Words pushing toward "hard" describe multi-part relationships: *each, twice, half, remaining, more than, per, also*. Words pushing toward "easy" mark short direct questions: *how old, what is, spent, John buys*.
- Most errors are between adjacent levels; easy and hard problems are rarely confused with each other (41 of 647).

## Limitations
- "Steps in one reference solution" is a proxy for difficulty, not a measure of how hard students find a problem; real student response data would be the better label.
- GSM8K is written for evaluating AI models, not drawn from a classroom curriculum, so results may not carry over to a specific grade-level program.
- Bag-of-words features ignore word order and meaning; a sentence-embedding or fine-tuned language model is the natural next step and would likely improve the medium class, which is hardest to separate.

## Run it
```bash
pip install -r requirements.txt
python analysis.py path/to/gsm8k/data   # folder containing train.jsonl and test.jsonl
```
Outputs go to `results/`: the figure, `model_comparison.csv` and `summary.json`.
