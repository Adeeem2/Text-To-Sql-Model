"""Text-to-SQL explainer: Flask backend (no front-end framework).

Run:  python app.py   then open http://127.0.0.1:5000
Env:  MODEL_PATH  local folder or HF id (default: ../kaggle/artifacts/final if present, else ed4mee/Text-to-SQL-t5small)
"""
import os
import sqlite3
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_from_directory
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

HERE = Path(__file__).parent
LOCAL = HERE.parent / "kaggle" / "artifacts" / "final"
T5_NAME = os.environ.get("MODEL_PATH") or (str(LOCAL) if LOCAL.exists() else "ed4mee/Text-to-SQL-t5small")
EMBED_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN, RATIO, MIN_SCORE, BEAMS, N_RETURN = 512, 0.85, 0.50, 6, 4

app = Flask(__name__, static_folder="static", static_url_path="/static")

print(f"Loading T5 from {T5_NAME} on {DEVICE} ...")
t5_tok = AutoTokenizer.from_pretrained(T5_NAME)
t5 = AutoModelForSeq2SeqLM.from_pretrained(T5_NAME, attn_implementation="eager").to(DEVICE).eval()
print(f"Loading embedder {EMBED_NAME} ...")
emb_tok = AutoTokenizer.from_pretrained(EMBED_NAME)
embedder = AutoModel.from_pretrained(EMBED_NAME).to(DEVICE).eval()

DEMO_SCHEMA = """CREATE TABLE employees (id INT, name TEXT, department TEXT, salary REAL);
CREATE TABLE products (product_id INT, product_name TEXT, price REAL, category TEXT);
CREATE TABLE weather (city TEXT, temperature REAL, day TEXT);
CREATE TABLE library_books (book_id INT, title TEXT, author TEXT, year INT);
INSERT INTO employees VALUES (1, 'Ann', 'Sales', 5000), (2, 'Bob', 'Sales', 4000), (3, 'Cid', 'IT', 7000);
INSERT INTO products VALUES (1, 'Pen', 1.5, 'Office'), (2, 'Laptop', 900, 'Tech');
INSERT INTO weather VALUES ('Paris', 21.5, 'Mon'), ('Rome', 25.0, 'Mon');
INSERT INTO library_books VALUES (1, 'Dune', 'Herbert', 1965);"""


def clean(tok):
    return tok.replace("\u2581", "") or "\u2423"


@torch.no_grad()
def embed(texts):
    b = emb_tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
    h = embedder(**b).last_hidden_state
    m = b["attention_mask"].unsqueeze(-1)
    return torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1)


def get_tables(con):
    out = {}
    for name, ddl in con.execute("SELECT name, sql FROM sqlite_master WHERE type='table'").fetchall():
        out[name] = {"ddl": ddl, "columns": [c[1] for c in con.execute(f'PRAGMA table_info("{name}")')]}
    return out


def link(question, tables):
    names = list(tables)
    if len(names) == 1:
        return [{"table": names[0], "score": 1.0, "kept": True}]
    desc = [f"table: {n} | columns: {', '.join(tables[n]['columns'])}" for n in names]
    scores = (embed([question]) @ embed(desc).T)[0].tolist()
    ranked = sorted(zip(names, scores), key=lambda x: -x[1])
    best = ranked[0][1]
    res = []
    for i, (n, s) in enumerate(ranked):
        kept = i == 0 or (i < 3 and s >= RATIO * best and s >= MIN_SCORE)
        res.append({"table": n, "score": round(s, 4), "kept": kept})
    return res


def run_sql(con, sql):
    try:
        return con.execute(sql).fetchall()
    except Exception as e:  # noqa: BLE001
        return str(e)


@torch.no_grad()
def explain(prompt, sql):
    """Teacher-forced pass over the chosen SQL: cross-attention + next-token probabilities."""
    enc = t5_tok(prompt, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(DEVICE)
    labels = t5_tok(sql, return_tensors="pt", truncation=True, max_length=200).input_ids.to(DEVICE)
    out = t5(**enc, labels=labels, output_attentions=True)
    # cross_attentions: layers x (1, heads, tgt, src) -> mean over heads, last layer and all layers
    last = out.cross_attentions[-1][0].mean(0)
    allm = torch.stack([a[0].mean(0) for a in out.cross_attentions]).mean(0)
    probs = out.logits[0].softmax(-1)
    steps = []
    for i in range(labels.shape[1]):
        p, idx = probs[i].topk(5)
        steps.append([{"token": clean(t5_tok.convert_ids_to_tokens(int(j))), "p": round(float(v), 4)} for v, j in zip(p, idx)])
    return {
        "in_tokens": [clean(t) for t in t5_tok.convert_ids_to_tokens(enc.input_ids[0])],
        "out_tokens": [clean(t) for t in t5_tok.convert_ids_to_tokens(labels[0])],
        "attn_last": [[round(float(v), 4) for v in row] for row in last],
        "attn_all": [[round(float(v), 4) for v in row] for row in allm],
        "steps": steps,
    }


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/demo")
def demo():
    return jsonify({"schema": DEMO_SCHEMA, "questions": [
        "What is the average salary of employees in each department?",
        "Which product has the highest price?",
        "List the books published after 1950.",
        "What is the highest temperature recorded in Rome?",
    ]})


@app.post("/api/generate")
def generate():
    data = request.get_json(force=True)
    schema, question = data.get("schema", ""), (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Please type a question."}), 400
    try:
        con = sqlite3.connect(":memory:")
        con.executescript(schema)
        tables = get_tables(con)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"Invalid schema: {e}"}), 400
    if not tables:
        return jsonify({"error": "The schema has no CREATE TABLE statement."}), 400

    linking = link(question, tables)
    kept = [r["table"] for r in linking if r["kept"]]
    prompt = "translate English to SQL: " + "\n".join(tables[n]["ddl"] for n in kept) + f"\nquestion: {question}"
    full_len = len(t5_tok(prompt).input_ids)

    enc = t5_tok(prompt, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(DEVICE)
    with torch.no_grad():
        outs = t5.generate(**enc, num_beams=BEAMS, num_return_sequences=N_RETURN, max_new_tokens=200)
    cands = t5_tok.batch_decode(outs, skip_special_tokens=True)

    results, chosen, fallback = [], None, None
    for sql in cands:
        rows = run_sql(con, sql)
        if isinstance(rows, str):
            status = "error"
        elif rows:
            status = "rows"
        else:
            status = "empty"
        results.append({"sql": sql, "status": status,
                        "result": rows if isinstance(rows, str) else [list(r) for r in rows[:10]]})
        if status == "rows" and chosen is None:
            chosen = sql
        if status == "empty" and fallback is None:
            fallback = sql
    chosen = chosen or fallback or cands[0]
    for r in results:
        r["chosen"] = r["sql"] == chosen
    # mark only the first match
    seen = False
    for r in results:
        if r["chosen"] and seen:
            r["chosen"] = False
        seen = seen or r["chosen"]

    return jsonify({
        "tables": {n: t["columns"] for n, t in tables.items()},
        "linking": linking, "ratio": RATIO, "min_score": MIN_SCORE,
        "prompt": prompt, "prompt_tokens": full_len, "max_len": MAX_LEN,
        "candidates": results, "sql": chosen,
        "explain": explain(prompt, chosen),
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
