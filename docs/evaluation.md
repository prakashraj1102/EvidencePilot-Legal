# EvidencePilot-Legal: Evaluation Results

## 1. Test setup

The system was evaluated using a synthetic legal corpus.

| Item | Count |
|---|---:|
| Fictional legal documents | 6 |
| Indexed chunks | 29 |
| Total questions | 50 |
| Hybrid retrieval questions | 43 |
| Identifier lookup questions | 7 |
| Answerable questions | 44 |
| Unanswerable questions | 6 |

The benchmark uses fictional documents. It does not represent real legal cases.

## 2. Retrieval results

| Metric | Result |
|---|---:|
| Hybrid Hit@20 | 100.00% |
| Hybrid Recall@20 | 99.15% |
| Hybrid MRR@20 | 83.48% |
| Reranked Hit@5 | 94.87% |
| Reranked Recall@5 | 90.34% |
| Reranked MRR@5 | 84.06% |

Hybrid retrieval combines dense semantic search and BM25 keyword search. Reciprocal Rank Fusion combines their results, and a Cross-Encoder reranks the candidates.

Recall@20 measures how much relevant evidence is found in the first 20 results. Recall@5 measures how much relevant evidence remains in the top five after reranking.

## 3. Phi-4-mini answer results

| Metric | Result |
|---|---:|
| Required-fact completeness | 36/44 (81.82%) |
| Abstention accuracy | 6/6 (100%) |
| Answer-generation failures | 1 |
| Exact gold-chunk citation precision | 63.14% |
| Evidence-chunk coverage | 79.81% |

Required-fact completeness checks whether an answer includes the facts expected by the benchmark. Abstention accuracy measures whether the system correctly refuses to answer questions that cannot be answered from the available evidence.

Citation precision uses exact matching against the benchmark's expected evidence chunks. It does not independently check whether a passage semantically supports a claim.

## 4. How the updated answer results were calculated

The answer results above use the original 50-question Phi-4-mini benchmark with a targeted correction:

- LQ035 initially failed because the answer confused the original and amended payment deadlines.
- The reliability logic was corrected to identify the amended deadline and compare it with the receipt date.
- LQ035 was rerun and passed with the corrected answer.
- LQ025 was also rerun and remained passing.
- The updated LQ035 result replaced its earlier failed record in the aggregate. The other original benchmark records were retained.

Therefore, these are updated aggregate results, not a fresh single-run evaluation of all 50 questions.

The original LQ036 run was unresolved because it required information from several events spread across multiple evidence chunks. After EP-07, LQ036 was rerun individually and passed using deterministic chronology extraction. This targeted result is reported separately below and is not included in the historical 50-question aggregate.

## 5. Gemini evaluation

Gemini was integrated as an optional online answer-generation provider alongside local Phi-4-mini.

During targeted answer-generation tests, the Gemini API repeatedly returned HTTP 503 (`service_unavailable`) errors.

Retrieval succeeded for the tested questions, but answer generation was unavailable. Therefore, Gemini's answer quality has not yet been measured, and no numerical comparison with Phi-4-mini is reported.

## 6. Automated tests

The project regression suite completed with:

**295 tests passed** after EP-08 deterministic answer UI integration.

## 7. Limitations

- The benchmark contains only six fictional legal documents.
- Results do not establish performance on real legal documents or legal accuracy.
- The full 50-question benchmark has not been rerun after EP-07. LQ036 has passed a separate targeted rerun.
- Citation ID validation does not guarantee semantic support for every claim.
- Gemini answer-generation quality remains unmeasured because of API availability issues.
- Answers should be checked against the original documents by a human reviewer.

## 8. Targeted chronology follow-up (EP-07)

LQ036 asks for the chronological order of five recorded events. Its targeted
post-EP-07 answer-generation rerun produced:

| Metric | Result |
|---|---:|
| Required facts present | 5/5 (100%) |
| Answer correctness under required-fact rule | 100% |
| Exact gold-chunk citation precision | 100% |
| Evidence-chunk coverage | 41.67% (5/12) |
| Answer generation | Deterministic chronology |
| Model calls | 0 |
| External API calls | 0 |

The answer cited one exact gold evidence chunk for each event. Evidence coverage
is lower than 100% because the benchmark maps multiple acceptable evidence chunks
to the question; the answer did not need to cite every mapped chunk.

This was a single-question targeted rerun against the existing indexed synthetic
corpus. It is not a fresh full 50-question benchmark and must not be combined with
the historical aggregate metrics above.
