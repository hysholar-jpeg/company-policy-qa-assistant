# Company Policy Q&A Assistant

Answers employee questions about the policies of Kestrel Nova Ltd (a fictional company).
It uses only the documents in `policies/`, quotes the lines it relied on, and says so
when the documents do not contain the answer.

## Setup

You need Python 3.12 (tested with 3.12.10 on Windows 11), Git, an Anthropic API key
and an internet connection.

Windows (PowerShell):

```powershell
git clone https://github.com/hysholar-jpeg/company-policy-qa-assistant.git
cd company-policy-qa-assistant
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env        # put your key after ANTHROPIC_API_KEY= and save
.venv\Scripts\python -m app.main
```

macOS / Linux (not tested by me):

```bash
git clone https://github.com/hysholar-jpeg/company-policy-qa-assistant.git
cd company-policy-qa-assistant
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env        # then add your key to .env
.venv/bin/python -m app.main
```

The service runs on http://127.0.0.1:8000. The first start downloads a small search
model (about 67 MB). If that fails, the service uses keyword search only and logs a warning.

Settings in `.env`: `ANTHROPIC_API_KEY`, `LLM_MODEL` (default `claude-sonnet-5-5`),
`PORT` (default `8000`).

## Try it

PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" -Body '{"question": "How much paternity leave do I get?"}'
```

macOS / Linux:

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"question": "How much paternity leave do I get?"}'
```

## Tests and evaluation

```powershell
.venv\Scripts\python -m pytest -q                    # 14 tests, no API key, no cost
.venv\Scripts\python -m eval.retrieval_check         # checks the search only, no cost
.venv\Scripts\python -m eval.evaluate                # asks all 15 questions (service must be running)
.venv\Scripts\python -m eval.evaluate --from-saved   # re-grades the saved replies, no cost
```

A new `eval.evaluate` run overwrites `results.csv`, and the wording will differ.
The submitted file comes from run `2026-12-10T14:03:15Z`: replies are in
`eval/last_run.json` and my changed grades in `eval/manual_review.json`.

## Models used

- Writing answers: `claude-sonnet-5-5` (Anthropic API)
- Meaning search: `BAAI/bge-small-en-v1.5` through `fastembed`, running on your own computer

## Design choices

**How documents are split.** One piece per numbered section (48 pieces from 10 files).
A section is usually one complete rule, and it is what a citation has to name. Whole files
would give the AI a lot of unrelated text.

**Search.** Two searches are combined: keyword search (BM25) and meaning search (embeddings).
Keyword search can miss a question worded differently from the policy. Meaning search can
miss an exact term or number. The two rankings are merged with Reciprocal Rank Fusion, so a
section placed high in either list scores well. With only 48 pieces, everything fits in
memory and no vector database is needed.

**Embedding model.** It is free, needs no second API key, is small enough for a laptop and
is good enough for 48 short English sections.

**How many sections are retrieved: 10.** I measured this with `eval/retrieval_check.py`
against my own answer key:

| Sections retrieved | Needed sections found | Questions with everything needed |
|---|---|---|
| 4, 6 or 8 | 13 of 14 | 11 of 12 |
| 10 or 12 | 14 of 14 | 12 of 12 |

With 8, the approval rule needed for question 11 ranked 10th and was missed. Sending all 48
would cost more, be slower and add distracting text.

**Citations.** The AI only points to a section and a line number. The code copies the quote
from the policy file, so a quote cannot be invented. Pointers to lines that do not exist are
dropped, and an answer with no valid citation is not returned.

**How refusal works.** The AI is told that related text is not an answer. If the retrieved
sections do not state what was asked, the service returns a fixed sentence with no citations.
I do not refuse based on a search score, because text can be closely related to a question
without answering it.

**Errors.** Bad input returns 422. If the AI cannot be reached or gives no usable reply, the
service returns 500. A failure is never shown as a refusal.

## Limitations

- Only 15 test questions. I adjusted both the number of sections and the AI's instructions
  using them, so the results are probably better than they would be on new questions.
- Only 3 questions test refusal, and none is a near-miss where closely related text exists.
- The code guarantees that a quote is real, not that it supports the sentence written.
- Question 5 adds a stretched detail and question 11 is confusing (see `results.csv`).
- Answers vary between runs.
- Policy header lines (version, effective date, owner) cannot be searched or cited.
- Policies are read at startup, so restart after editing them.
- No login, rate limiting or caching. Protection against instructions hidden in a question
  is basic.

## What I would do next

- Write new test questions, including near-misses, and never tune on them.
- Search each part of a multi-part question separately.
- Check automatically that each statement is supported by its quote.

## Results

Run `2026-12-10T14:03:15Z`. A script gives a first grade by simple rules, then I read all 15 answers against the policies.. I marked questions 5 and 11 as partially correct. All 26 quotes were found word for
word in the policy files. The slowest request took 7.1 seconds.

- Correct answers: 10
- Correct refusals: 3
- Failures: 2