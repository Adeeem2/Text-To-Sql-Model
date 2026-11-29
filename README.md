# Text-to-SQL with T5-small and NLP Schema Linking

Turn an English question into a SQL query for a given database schema, using a fine-tuned **T5-small** model plus a small **embedding model** that picks the relevant tables.

```
Question: "What is the average salary per department?"
Schema:   CREATE TABLE employees (id INT, name TEXT, department TEXT, salary REAL);
SQL:      SELECT department, AVG(salary) FROM employees GROUP BY department;
```

- **Model on Hugging Face:** https://huggingface.co/ed4mee/Text-to-SQL-t5small
- **Dataset:** `gretelai/synthetic_text_to_sql` (BIRD used in some experiments)
- **Goal:** a small model (about 60M parameters) that runs on a CPU or a 4 GB GPU.
- **Best pipeline (C5):** dense schema linking + beam search (6 beams, 4 candidates) + execution reranking, with **49.2% Execution Accuracy** on the scored Gretel rows (43.0% for the clean-schema control).

## Contents

1. [Interactive web explainer](#interactive-web-explainer)
2. [How it works](#how-it-works)
3. [Results](#results)
4. [Quick start](#quick-start)
5. [Repository layout](#repository-layout)
6. [Limitations and next steps](#limitations-and-next-steps)

## Interactive web explainer

`webapp/` contains a small web app, in the spirit of the [Transformer Explainer](https://poloclub.github.io/transformer-explainer/), that shows how a question becomes a query. It uses plain HTML, CSS and JavaScript with a Flask backend, and no front-end framework.

You get an editable demo schema (SQLite, 4 tables), an input field with example questions, and the generated SQL with its result. Below that, six steps explain what happened:

| Step | What you see |
|---|---|
| 1. Schema linking | Cosine-similarity bars per table, with the adaptive threshold line. |
| 2. Prompt format | The colour-coded prompt: task prefix, schema, question. |
| 3. Tokenization | The tokens and a meter for the 512-token window. |
| 4. Attention | Hover an output token to highlight the input tokens it attended to, plus a heatmap (last layer or average of all layers). |
| 5. Decoding | Click an output token to see the top-5 next-token probabilities. |
| 6. Reranking | The 4 beam candidates, their execution results, and the chosen one. |

### Run the website

```bash
cd webapp
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000.

- The T5 model is loaded from `kaggle/artifacts/final/` if that folder exists, otherwise from `ed4mee/Text-to-SQL-t5small` on Hugging Face.
- Set `MODEL_PATH` to use another local folder or Hugging Face id.
- The first start downloads `sentence-transformers/all-MiniLM-L6-v2` (the embedder).
- The attention and probability views come from re-running the model on the chosen SQL as the target. They are not taken from the beam search itself.

| File | Role |
|---|---|
| `webapp/app.py` | Flask server: loads the models and exposes `/api/demo` and `/api/generate`. |
| `webapp/static/index.html` | Page structure and explanations. |
| `webapp/static/style.css` | Styling. |
| `webapp/static/app.js` | Rendering of the visualisations. |
| `webapp/requirements.txt` | Python dependencies. |

## How it works

### Prompt format
T5 is text-to-text. Every example is one input string and one target string:

```
Input : translate English to SQL: <CREATE TABLE statements>
        question: <natural-language question>
Target: <SQL query>
```

T5-small reads at most **512 tokens**. With many tables the prompt is truncated and the model loses the question.

### Dense schema linking
1. Describe each table as text: `table: name | columns: a, b, c`.
2. Embed the question and the descriptions with `all-MiniLM-L6-v2` (mean pooling, L2 normalisation).
3. Rank tables by cosine similarity.
4. Always keep the best table. Keep another one only if `score >= 0.85 * best` and `score >= 0.50`.
5. Build the T5 prompt from the kept tables only.

No regex or keyword lists are used, so synonyms and paraphrases are handled by the embeddings.

### Beam search and execution reranking
T5 generates 4 candidates from a 6-beam search. Each is executed on SQLite. The first one that runs and returns rows wins. If none returns rows, the first one that runs is used.

#### What is a beam?
T5 writes SQL one token (word piece) at a time. At each step it gives a probability to every possible next token. There are two simple ways to pick:

- **Greedy decoding:** always take the single most likely token. It is fast, but one early wrong choice can't be undone. A token that looks best now may lead to a bad query later.
- **Beam search:** keep several partial queries alive at once. Each partial query is a **beam** (a "hypothesis"). At every step, each beam is extended with its best next tokens. All the extended versions are scored, and only the best ones survive.

A beam's score is the sum of the log-probabilities of its tokens, so it measures how likely the whole sequence is, not just the last token.

#### What does `num_beams=6` mean?
It is the **beam width**: at every step the model keeps the 6 best partial queries and drops the rest. A larger width explores more alternatives and is slower and uses more memory. `num_beams=1` is greedy decoding.

#### Example
Question: *"How many employees are in each department?"*

Simplified, with 3 beams to keep it short:

```
Step 1   candidates after the first token
         SELECT                        0.90   <- kept
         WITH                          0.05   <- dropped (low score)

Step 2   extend each beam, keep the best 3 overall
         SELECT department             0.40   <- kept
         SELECT COUNT                  0.35   <- kept
         SELECT *                      0.15   <- kept
         SELECT name                   0.05   <- dropped

Step 3...  continue until every beam produces the end token (</s>)
         SELECT department, COUNT(*) FROM employees GROUP BY department
         SELECT COUNT(*) FROM employees
         SELECT department FROM employees
```

Greedy decoding would follow only one path. If it took `SELECT COUNT` at step 2 it would never reach the version with `GROUP BY department`. Beam search keeps both paths until the end and ranks them by total score.

#### How are 4 candidates produced from 6 beams?
Two settings are involved:

| Setting | Value | Meaning |
|---|---|---|
| `num_beams` | 6 | The search keeps 6 partial queries at every step. |
| `num_return_sequences` | 4 | When the search ends, return the 4 best finished queries out of the 6. |

So the search is 6 wide, and we return the top 4 by model score, best first. The last 2 are discarded, and the model's own ranking is only a starting point.

#### Why not just take the best one?
The model's top-scoring query can be invalid or wrong, for example a misspelled column. Among the 4 candidates, another one is often correct. So we **rerank by execution**:

```
Candidate 1 (score best)  SELECT dept, COUNT(*) FROM employees GROUP BY dept
                          -> error: no such column "dept"          x
Candidate 2               SELECT department, COUNT(*) FROM employees GROUP BY department
                          -> returns rows                           OK  <- chosen
Candidate 3               SELECT COUNT(*) FROM employees
                          -> returns 1 row                          OK
Candidate 4               SELECT department FROM employees
                          -> returns rows                           OK
```

The first candidate that runs and returns rows is used. This is why C5 (beam + rerank) has fewer invalid queries than C4 (20 vs 29) and a higher accuracy (49.2% vs 46.9%). The cost is speed: beam search with 6 beams is slower than greedy decoding, because the model tracks 6 sequences at each step.

## Results

Numbers are on the 179 scored Gretel rows. The stress test adds 30 distractor tables to each database.

| Condition | Description | EX | Validity | Invalid SQL |
|---|---|---|---|---|
| C0 | Clean schema (control) | 43.0% | 81.6% | 33 |
| C1 | Bloated schema, no linker | 0.0% | 0.0% | 179 |
| C2 | Bloated + lexical linker (Top-2) | 35.2% | 59.2% | 73 |
| C3 | Bloated + dense linker (Top-1) | 48.0% | 86.0% | 25 |
| C4 | Bloated + dense linker (adaptive) | 46.9% | 83.8% | 29 |
| **C5** | **Dense adaptive + beam 6x4 rerank** | **49.2%** | **88.8%** | **20** |
| C6 | C5 + intent hints | 47.5% | 87.7% | 22 |

- The linker is essential: without it, 30 distractors give 0% EX.
- Dense linking beats lexical linking by about 12 points.
- Hints do not help, because the model was not trained with them.
- Table recall drops from about 81% to about 68%, which limits multi-table questions.
- With 179 rows, differences under about 3 points are not statistically meaningful.

## Quick start

### Use the model only

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

name = "ed4mee/Text-to-SQL-t5small"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name)

prompt = (
    "translate English to SQL: CREATE TABLE employees (id INT, name TEXT, department TEXT, salary REAL);\n"
    "question: What is the average salary per department?"
)
inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=512)
out = model.generate(**inputs, num_beams=6, max_new_tokens=200)
print(tok.decode(out[0], skip_special_tokens=True))
```

### Use the full pipeline
- **Website:** see [Run the website](#run-the-website).
- **Notebook:** open `nlp_c5_simple_demo.ipynb` for a beginner-friendly C5 demo.

## Repository layout

| Path | Content |
|---|---|
| `webapp/` | Interactive web explainer (Flask + plain HTML/CSS/JS). |
| `text2sql_t5_small.ipynb` | First fine-tuning notebook. |
| `text2sql_t5_kaggle.ipynb` | Main Kaggle training and evaluation notebook. |
| `text2sql_t5_kaggle.*.ipynb` | Earlier snapshots, kept for history. |
| `nlp_dense_schema_linking.ipynb` | Full ablation of the schema linker (C0 to C6). |
| `nlp_c5_simple_demo.ipynb` | Short beginner notebook for the C5 pipeline. |
| `kaggle/` | Kaggle copies of notebooks, result JSON files and training artifacts. |
| `kaggle/artifacts/final/` | Final checkpoint (config, `model.safetensors`, tokenizer files). |
| `kaggle/artifacts/results.json` | Evaluation results of the retrained model. |
| `dense_schema_linking_results.json` | Results of the linker ablation. |
| `PROJECT_SUMMARY.md` | Longer written summary of the project. |

## Limitations and next steps

- The test distractors are random tables from other rows. Real distractors are closer in meaning, so the gain may be smaller.
- Linker table recall (about 68%) limits multi-table queries.
- Known model weaknesses: dropped `GROUP BY`, invented joins, value mismatches ("the States" vs `'USA'`), numbers written as words.
- Ideas: compress the schema in the prompt, retrain with multi-table schemas and distractors, evaluate on more rows and BIRD, add dependency-parser checks, and ground values with embeddings.
