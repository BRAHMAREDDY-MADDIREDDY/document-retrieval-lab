"""Offline lexical and concept-expanded retrieval, with evidence or abstention."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

DATA = Path(__file__).resolve().parent / "data"
STOP = set("a am an and are as at be by can do does for from has have how i in is it me my of on or the to up was what when where which who with you your must not does".split())
GROUPS = (
    "badge credential credentials", "lost missing", "travel trip trips",
    "repayment reimbursement reimburse", "reserve reservation reservations book booking",
    "room rooms venue", "meeting conference", "deleted erased",
    "file files document documents", "recovered recovery restored restore",
    "maintenance downtime", "planned scheduled", "stipend funding",
    "guest guests visitor visitors", "escort escorted accompany",
    "refresh refreshed update updated", "dataset datasets",
)
ALIASES = {word: group.split()[0] for group in GROUPS for word in group.split()}


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def counts(content, mode):
    tokens = re.findall(r"[a-z0-9]+", content.lower())
    return Counter(ALIASES.get(token, token) if mode == "concept" else token
                   for token in tokens if token not in STOP)


class Search:
    def __init__(self, docs, mode="concept"):
        if mode not in {"lexical", "concept"}:
            raise ValueError("Unknown search mode")
        self.docs, self.mode = docs, mode
        counters = [counts(doc["title"] + " " + doc["text"], mode) for doc in docs]
        document_freq = Counter(term for terms in counters for term in terms)
        self.idf = {term: 1 + math.log((1 + len(docs)) / (1 + df))
                    for term, df in document_freq.items()}
        self.index = [self.vector(terms) for terms in counters]

    def vector(self, terms):
        weights = {term: (1 + math.log(freq)) * self.idf[term]
                   for term, freq in terms.items() if term in self.idf}
        length = math.sqrt(sum(w * w for w in weights.values()))
        return {term: w / length for term, w in weights.items()} if length else {}

    def rank(self, question, k=3):
        if k < 1:
            raise ValueError("k must be positive")
        query = self.vector(counts(question, self.mode))
        scores = [sum(w * vec.get(t, 0) for t, w in query.items()) for vec in self.index]
        results = [(score, doc) for score, doc in zip(scores, self.docs) if score > 0]
        return sorted(results, key=lambda x: (-x[0], x[1]["id"]))[:k]

    def answer(self, question):
        candidates = self.rank(question, k=1)
        if not candidates or candidates[0][0] < 0.20:
            return {"status": "abstain", "answer": "No sufficiently relevant source found."}
        score, doc = candidates[0]
        return {"status": "supported", "citation": doc["id"], "title": doc["title"],
                "answer": doc["text"], "score": round(score, 4)}


def evaluate(engine, cases):
    n = hits = reciprocal = abstained = unanswerable = 0
    details = []
    for case in cases:
        query, ids = case["question"], case["expected"]
        retrieved = [doc["id"] for _, doc in engine.rank(query)]
        rank = next((i for i, current in enumerate(retrieved, 1) if current in ids), 0)
        decision = engine.answer(query)["status"]
        if ids:
            n += 1
            hits += int(bool(rank))
            reciprocal += 1 / rank if rank else 0
        else:
            unanswerable += 1
            abstained += int(decision == "abstain")
        details.append({"question": query, "expected": ids, "retrieved": retrieved, "decision": decision})
    return {"answerable": n, "unanswerable": unanswerable,
            "hit_at_3": round(hits / n, 3) if n else None,
            "mrr_at_3": round(reciprocal / n, 3) if n else None,
            "abstention_rate_on_unanswerable": round(abstained / unanswerable, 3) if unanswerable else None,
            "cases": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    ask = cmd.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=["lexical", "concept"], default="concept")
    ev = cmd.add_parser("eval")
    ev.add_argument("--details", action="store_true")
    args = parser.parse_args()
    docs = load("docs.json")
    if args.command == "ask":
        result = Search(docs, args.mode).answer(args.question)
    else:
        cases = load("eval.json")
        result = {mode: evaluate(Search(docs, mode), cases) for mode in ("lexical", "concept")}
        if not args.details:
            for metrics in result.values():
                metrics.pop("cases")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
