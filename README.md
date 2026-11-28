# ATS Checker (CrewAI + Groq)

Scores a resume against a job description. Deterministic similarity metrics computed in Python are combined with structured LLM reviews, so the score is reproducible rather than just an LLM's guess.

## How the score is built

| Signal | How it's computed | Where |
|---|---|---|
| Keyword coverage | LLM extracts hard-skill keywords from both docs → share of JD keywords found in the resume (normalised: `Node.js` = `nodejs`) | `scoring.py` |
| TF-IDF cosine | scikit-learn TF-IDF (1–2-grams) cosine similarity | `scoring.py` |
| Semantic similarity | `all-MiniLM-L6-v2` embeddings; each JD chunk matched to its best resume chunk, averaged | `scoring.py` |
| Content / format / section reviews | 3 CrewAI agents returning validated Pydantic JSON | `crews/` |

```
computed = 100 × (0.4·keyword + 0.4·semantic + 0.2·tfidf)
content  = 0.6·computed + 0.4·LLM content score
overall  = 0.5·content + 0.2·format + 0.3·mean(section scores)
```

The weighted sum is done in Python, not by an LLM.

## Setup

```bash
cd src/ATS
pip install -r ../../requirements.txt
cp .env.example .env        # add your GROQ_API_KEY
```

## Run

```bash
python main.py --resume path/to/resume.pdf --job https://company.com/careers/123
python main.py --resume resume.docx --job jd.txt      # for LinkedIn / login-only pages, paste the JD into a .txt
```

Supported resume formats: `.pdf`, `.docx` (including tables), `.html`, `.txt`. The full report is saved to `ats_report.json`.

## Evaluate against human labels

```bash
cp eval/pairs.example.jsonl eval/pairs.jsonl   # then add 20+ real resume/JD pairs with your 0-100 rating
python evaluate.py
```

Reports Spearman correlation and mean absolute error for both the full score and the computed-only score.

## Limitations

- Scanned (image) PDFs have no text layer and are rejected; OCR is not included.
- The format reviewer sees extracted text only, so it cannot judge visual layout.
