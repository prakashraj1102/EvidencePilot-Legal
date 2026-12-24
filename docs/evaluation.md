# EvidencePilot Legal: Evaluation Results

This document describes the tests run on EvidencePilot Legal using a small set of fictional legal documents. The aim was to check how well the application finds relevant information, answers questions and refers users to the correct source passages.

The results are useful for understanding the current system. They should not be treated as evidence of legal accuracy or performance on real cases.

## 1. Test data

The evaluation uses six fictional PDF documents describing one property-sale matter.

| Item | Count |
|---|---:|
| PDF documents | 6 |
| Physical PDF pages | 10 |
| Eligible indexed chunks | 29 |
| Total questions | 50 |
| Hybrid retrieval questions | 43 |
| Identifier lookup questions | 7 |
| Answerable questions | 44 |
| Questions with insufficient evidence | 6 |

The documents include a sale agreement, an amendment, payment receipts, a late-charge waiver and a handover certificate.

The questions cover direct facts, tables, identifiers, calculations, chronology, conflicting terms and cases where the documents do not contain enough information.

All names, addresses, references and transactions are fictional.

## 2. Benchmark version and setup

The latest full evaluation used **benchmark v1.3**.

Version 1.3 keeps the same 50 questions and evidence references as the earlier benchmark. It makes two limited scoring changes:

- LQ001 no longer requires the redundant word "seller" in addition to the seller's name.
- LQ030 accepts a question-specific wording alias for the phrase "Amendment No. 1 prevails".

These aliases are limited to the relevant question. The scoring logic does not apply general fuzzy matching across the benchmark.

The benchmark runner also supports selecting a ground-truth file with `--ground-truth`. Each run records the selected benchmark version and schema version in its manifest.

The full run used:

| Setting | Value |
|---|---|
| Benchmark | `benchmark_v1.3.json` |
| Answer model | `phi4-mini:3.8b` |
| Answer provider | Local Ollama |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Hybrid candidates | 20 |
| Final reranked passages | 5 |

No online answer-generation provider was used in this run.

## 3. Full benchmark results

**Run ID:** `20261224T113331Z_phi4_answers`
**Run date:** 24 December 2026

### Retrieval

| Metric | Result |
|---|---:|
| Hybrid Hit@20 | 100.00% |
| Hybrid Recall@20 | 99.15% |
| Hybrid MRR@20 | 83.48% |
| Reranked Hit@5 | 100.00% |
| Reranked Recall@5 | 95.68% |
| Reranked MRR@5 | 89.19% |

Hybrid retrieval combines dense semantic search and BM25 keyword search. Reciprocal Rank Fusion (RRF) brings the two result lists together. A cross-encoder then reranks the candidates.

Hit Rate measures whether at least one relevant passage was found. Recall measures how much of the expected evidence was retrieved. MRR gives more credit when relevant evidence appears near the top of the results.

### Answer generation

| Metric | Result |
|---|---:|
| Required-fact completeness | 38/44 (86.36%) |
| Correct abstentions | 6/6 (100%) |
| Answer-generation failures | 0 |
| Exact gold-chunk citation precision | 71.86% |
| Evidence-chunk coverage | 86.06% |

Required-fact completeness checks whether an answer contains all facts listed for a question. Abstention accuracy checks whether the application correctly avoids answering when the documents do not contain the requested information.

Citation precision measures how many cited chunks exactly match the benchmark's expected chunks. Evidence coverage measures how much of the expected evidence was cited.

These are benchmark matching measures. They do not independently prove that every cited passage supports every statement in an answer.

## 4. What the full run showed

Retrieval performed well: every hybrid question found relevant evidence within the first 20 candidates, and every question with a retrieval target retained at least one relevant passage in the reranked top five.

Answer generation was less consistent. The following cases explain some of the remaining gaps:

| Question | Observation |
|---|---|
| LQ002 | The answer gave the correct buyer's name, but the strict scorer also expected the role label. |
| LQ009 | The answer gave the 0.05% daily rate but did not reproduce the expected "per calendar day" wording. |
| LQ017 | The answer gave INR 31,00,000 but did not clearly identify it as the final balance. |
| LQ034 | The answer said Amendment No. 1 "prevails", while the required-fact rule expected "controls". The meaning was the same. |
| LQ020 | The answer did not provide the required total received from the initial receipt. |
| LQ043 | The answer returned an incorrect one-day late-charge calculation. |

These cases do not all represent the same kind of failure. LQ002 gave the correct buyer's name but omitted the role label expected by the scorer. LQ034 used "prevails" instead of "controls", although the meaning was the same. LQ009 omitted the explicit calendar-day detail, while LQ017 returned an amount without identifying it as the final balance. LQ020 omitted the requested total received, and LQ043 calculated INR 155 instead of INR 1,550. The benchmark's strict required-fact scoring treats these cases as incomplete, even though their underlying problems are different.

## 5. Targeted follow-up: LQ020 and LQ043

After the full benchmark, two deterministic answer paths were added for narrowly defined cases. These paths use explicitly labelled evidence instead of asking a language model to reconstruct the answer.

A separate run checked both questions:

**Run ID:** `20261224T131420Z_phi4_answers`

| Metric | Result |
|---|---:|
| Questions evaluated | 2 |
| Required-fact completeness | 2/2 (100%) |
| Answer correctness | 2/2 (100%) |
| Exact gold-chunk citation precision | 100% |
| Evidence-chunk coverage | 75% |
| Generation failures | 0 |

### LQ020 — Total received

The application returned INR 17,50,000 from the initial payment receipt, using the record labelled "Total received" as at 20 February 2026.

The answer used the exact supporting chunk. Required facts, citation precision and evidence coverage were all 100%. No answer-generation model was called.

### LQ043 — One-day late charge

The application returned INR 1,550 for one day's late charge on INR 31,00,000 at 0.05% per day.

The deterministic path checks the overdue amount, rate, delay period and recorded calculation. It requires these fields to appear together in the same evidence chunk and verifies the arithmetic before returning an answer.

Required facts and exact citation precision were 100%. Evidence coverage was 50% for this question because the benchmark mapped two acceptable evidence chunks, while the cited calculation chunk contained all the fields needed for the answer.

**These two targeted results are not included in the full 50-question results above.** They are reported separately so that the original benchmark figures remain unchanged.

## 6. Other reliability checks

LQ001 and LQ030 were also checked separately after the benchmark v1.3 scoring changes. Both passed their required-fact checks in the targeted run. These results are separate from the full benchmark aggregate.

An earlier targeted check of LQ036 tested deterministic chronology extraction. It produced all five requested events in the correct order, with 100% required-fact completeness and 100% exact gold-chunk citation precision. That result was also a separate targeted check, not part of the full benchmark aggregate.

## 7. Gemini evaluation

Google Gemini is integrated as an optional answer-generation provider.

During earlier targeted tests, the Gemini API repeatedly returned HTTP 503 (`service_unavailable`) errors. Retrieval itself worked, but answer generation was unavailable.

For that reason, Gemini answer quality has not been measured and no quality comparison with Phi-4-mini is reported. The application does not silently switch to the local model when Gemini fails.

## 8. Automated tests

After EP-11 was merged into `main`, the complete project regression suite passed:

**318 tests passed in 5.48 seconds.**

The tests cover document registration and processing, extraction, chunk preparation, review and quarantine, indexing, retrieval, identifier lookup, answer generation, reliability checks, Gemini integration and benchmark scoring.

This result is a software test result, not a measure of legal answer accuracy.

## 9. Limitations

The evaluation has several important limits:

- It uses only six fictional documents from one property-sale scenario.
- The 50 questions cover selected retrieval and answer-generation cases, not the full range of legal documents or questions.
- Required-fact scoring is strict and can penalise equivalent wording.
- Exact gold-chunk citation precision measures chunk matching, not full semantic support for every claim.
- The targeted results for LQ001, LQ020, LQ030, LQ036 and LQ043 are not part of the full-run aggregate.
- Gemini answer quality remains unmeasured.
- The application still needs human review of answers against the original PDFs.

The results show that the current system can retrieve relevant passages reliably on this small test set. They also show that answer wording, citation selection and multi-document reasoning still need careful review.

EvidencePilot Legal is a research prototype. These results do not establish performance on real legal matters and should not be used as a guarantee of legal correctness.
