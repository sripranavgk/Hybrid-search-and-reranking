# Build plan: hybrid search + reranking in Antigravity

The brief says one week. This plan puts the must-haves first so you can stop at the
line after Phase 5 and still have a complete, defensible project.

## Setup
1. Put `AGENTS.md` and this file in your repo root. Commit what you have.
2. Open the repo folder as a project in Antigravity.
3. Keep permissions on **Request Review**, not Turbo. Approve package installs and
   model downloads when asked.
4. Model: Orchestrator if your plan includes it, otherwise the default.
5. Use a new conversation for each phase. Start with `/plan`, read the plan, then approve.
   Commit after each phase passes.

## Phase 0: Audit
```
/plan Read @PLAN.md and the whole repo. Do not edit anything. List what already exists
for chunking, vector search, BM25, hybrid fusion, reranking, test questions and eval.
Say which phases of PLAN.md are done, partly done or missing.
```
**You check:** the list matches what you know you built. Skip finished phases.

## Phase 1: One corpus, two indexes
```
/plan Phase 1 of @PLAN.md. Write all chunks to data/chunks.jsonl (id, doc, page, text).
Start every chunk with its subject name and subject code, so a chunk about a module
can still be found by code. Build the vector index and a BM25 index from that file
only. The BM25 tokenizer must lowercase and keep codes such as CS-301, 21AI71 and
4.2(b) searchable, both as whole tokens and as parts. Add pytest tests for the
tokenizer. Check that no chunk exceeds the embedding model's token limit and report
the count that do.
```
**You check:** search one exact code with BM25 and see the right chunk.

## Phase 2: 50 test questions (the part that decides your credibility)
```
/plan Phase 2 of @PLAN.md. Draft data/questions.jsonl with 50 questions:
25 paraphrased meaning questions, 15 with exact codes, IDs or names, 10 with rare terms.
Fields: id, question, golds (a list of {doc, code, text}, where code is the subject
code or null for scheme documents, and text is a short exact span from the source),
type, split. Put 20 in dev and 30 in test, with each type in both. Spread them across
documents. Verify every {doc, code, text} in golds appears in data/chunks.jsonl.
```
**You check all 50 by hand.** Rewrite meaning questions in your own words: generated
questions copy the passage's wording, which unfairly favours BM25. A result counts as
a hit if the chunk matches any entry in golds (same doc, same subject code, and
contains its text).

If you already have about 50 questions, keep them and only add the missing fields.

## Phase 3: Baseline
```
/plan Phase 3 of @PLAN.md. Write src/eval.py that runs a named setup over a split and
saves per-question ranks and a summary to results/. Metrics: recall@5, MRR@10, p95
latency (warm up first, one query at a time, 3 repeats, include query embedding),
and zero-result queries (for BM25: no query token appears in any chunk).
Unit-test recall and MRR on a tiny hand-made example. Run vector and bm25 on both splits.
```
**You check:** open three misses in results/ and confirm they are real misses, not a
bad gold span. Commit these baseline numbers before going further.

## Phase 4: Hybrid with reciprocal rank fusion
```
/plan Phase 4 of @PLAN.md. Add a hybrid setup: take the top 30 from vector and BM25,
score each chunk as sum of weight / (60 + rank). Grid the BM25 weight from 0 to 1 in
steps of 0.1 (vector weight = 1 - BM25 weight) on the dev split only. Save the grid,
pick the best by recall@5 then MRR, then run it once on test.
```

## Phase 5: Reranker
```
/plan Phase 5 of @PLAN.md. Add hybrid_rerank: rerank the hybrid candidates with the
cross-encoder and return the best 5 (keep the top 10 order for MRR@10). Compare
candidate counts 20, 30 and 50 on dev, pick one, then run it on test.
```
**Then produce the comparison:**
```
/goal Run all four setups on the test split and write results/comparison.md: one table
of recall@5, MRR@10, p95 latency and zero-result queries, plus a breakdown by question
type. Done when every number traces to a file in results/ and pytest passes.
```
The goal is a finished, honest table, never "hybrid must beat vector".

--- **Minimum complete project ends here (add a short README)** ---

## Phase 6: API and chart
```
/plan Phase 6 of @PLAN.md. Add FastAPI GET /search?q=&mode=vector|bm25|hybrid|rerank
returning chunks, sources, scores and latency. Load models once at startup. Plot
recall@5 against p95 latency to results/tradeoff.png. If there is a Streamlit app,
make it use the same retrieval functions.
```

## Phase 7: README
```
/plan Phase 7 of @PLAN.md. Write README.md: problem, pipeline diagram, how to run,
results table and chart, 3 real examples where BM25 or reranking fixed a vector miss,
any cases where they made things worse, and limitations.
```
Limitations to state: the test set is small (on 30 questions, one question is about
3 points of recall), one person wrote or checked it, and latency is from one machine.

Rerank cost: the local cross-encoder has no API fee, so its cost is the added latency.
Cohere Rerank is an optional later comparison; take its price from Cohere's own page.

## Interview line (use only if your numbers support it)
"Vector search missed exact codes and names. Adding BM25 and a reranker raised
recall@5 from X to Y on held-out questions, at Z ms extra p95 latency."

Know how to explain: why RRF uses ranks instead of raw scores, why a cross-encoder is
more accurate but slower than an embedding model, and why you tuned on a separate split.
