# Document Retrieval Lab

[![Python tests](https://github.com/BRAHMAREDDY-MADDIREDDY/document-retrieval-lab/workflows/Python%20tests/badge.svg?branch=main&event=push)](https://github.com/BRAHMAREDDY-MADDIREDDY/document-retrieval-lab/actions/workflows/tests.yml)
**Information retrieval learning prototype** · Python standard library only · Runs offline

Compare two retrieval strategies on fictional workplace policies, then retrieve a cited passage or abstain when the top match is weak. This is a semantic-search and evaluation demo, not a generative RAG system: it does not call an LLM or synthesize answers.

## Interactive demo

[Try the document retrieval demo](https://brahmareddy-maddireddy.github.io/#retrieval). This browser-local JavaScript implementation mirrors the published Python retrieval logic and synthetic corpus. It uses no LLM, account or external model service.

## Quick start
Requires Python 3.9+. No installation, accounts, API keys, or network access.

```sh
python3 retrieval.py ask "Can an erased document be restored?"
python3 retrieval.py ask "What is the cafeteria lunch menu?"
python3 retrieval.py eval --details
python3 -m unittest -v
```

The first command returns D04 and the source passage about restoring deleted files. The second returns an abstention. Add `--mode lexical` to an `ask` command to use the baseline. Use `eval` without `--details` for aggregate metrics only.

## Design
1. Index the title and text of each synthetic document.
2. Compare token-level TF-IDF cosine similarity against the same algorithm with an explicit synonym map (e.g. *erased* → *deleted*).
3. Return the top source verbatim with its document ID and score, or abstain if the score is below 0.20. Scores are similarity values, not confidence probabilities.

## Evaluation data integrity

Before indexing, the Python CLI checks that each document has a unique non-blank ID, title and text. Evaluation questions must be non-blank; their `expected` labels must be unique IDs present in the indexed corpus (an empty list still denotes an unanswerable question). Malformed inputs exit with a validation error rather than producing misleading metrics. Unit tests cover duplicate and malformed records, invalid expected labels, and the original demo scores.

## Reproduced demo results
| Mode | Hit@3 | MRR@3 | Abstention on unanswerable |
| --- | ---: | ---: | ---: |
| Lexical | 0.50 | 0.50 | 2/2 |
| Concept-expanded | 1.00 | 1.00 | 2/2 |

Hit@3 counts answerable questions with at least one relevant result in the top three; MRR@3 averages the reciprocal rank of the first relevant result, counting misses as zero. The data consists of eight synthetic documents, ten answerable questions and two unanswerable questions. The concept list and questions were developed together. These numbers verify the demonstration, not out-of-distribution performance, with no comparison against learned embeddings or any production system. The 0.20 threshold is illustrative and will not reliably reject unrelated questions that use in-domain vocabulary. Supported means a passage was retrieved above the cutoff, not that every detail asked for is shown.

## Extend it honestly
Hold out independently written queries and include harder negatives that share in-domain terms. Then compare a multilingual embedding model to the offline baselines and tune the abstention cutoff only on a separate development split. If adding a response generator, score whether each claim is supported by its cited passage separately from retrieval accuracy.

## Provenance
The implementation, toy corpus, tests and documentation were created with OpenAI assistant assistance. The policies, people and organization are fictional; no personal records or employer data are used.
