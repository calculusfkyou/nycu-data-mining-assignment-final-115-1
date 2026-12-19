"""Text-only evidence, including words that distinguish a question from its siblings."""

from functools import lru_cache
from collections import Counter
from itertools import chain
import re
import numpy as np
import pandas as pd
import snowballstemmer
from inputs import CACHE, nd, read

STEMMER = snowballstemmer.stemmer("english")
STOP = nd.STOPWORDS | set(
    "q mr mrs ms president want like think go say said ask know going look see much let make get thing gonna well there person sort lot regarding tell asking whether guy lady thank sir today question".split()
)


@lru_cache(None)
def stem(w):
    return STEMMER.stemWord(w)


def words(t):
    return [
        w for w in re.findall("[a-z]+(?:'[a-z]+)?|[0-9]+", t.lower().replace("’", "'"))
    ]


def content(ts):
    return [stem(w) for w in ts if len(w) > 1 and w not in STOP]


def ratio(u, v):
    return len(u & v) / max(1, len(u))


def cosine(u, v):
    return len(u & v) / max(1, np.sqrt(len(u) * len(v)))


def qa_sets(a):
    sents = [set(content(words(s))) for s in nd.split_sentences(a)]
    aw = words(a)
    cw = content(aw)
    return (
        set(cw),
        set(map(tuple, zip(cw, cw[1:]))),
        sents,
        set(cw[:10]),
        set(cw[:30]),
        set(cw[-20:]),
        Counter(cw),
    )


def make(df):
    feats = [{} for _ in df.index]
    for idx in df.groupby("turn_key", sort=False).indices.values():
        a = df.interview_answer.iat[idx[0]]
        doc, ab, sents, first, lead, last, hist = qa_sets(a)
        src = set(content(words(df.interview_question.iat[idx[0]])))
        qseqs = [content(words(df.question.iat[i])) for i in idx]
        allq = Counter(chain.from_iterable(set(q) for q in qseqs))
        for i, ql in zip(idx, qseqs):
            q = set(ql)
            other = {w for w in allq if w not in q or allq[w] > 1}
            unique = q - other
            qb = set(zip(ql, ql[1:]))
            freq = [hist[w] for w in q]
            question = df.question.iat[i].strip().lower()
            opt = bool(re.search(r"\bor\b", question))
            binary = bool(
                re.match(
                    r"^(do|does|did|is|are|was|were|will|would|can|could|have|has|had|should|whether)\b",
                    question,
                )
            )
            why = bool(re.search(r"\bwhy\b", question))
            how = bool(re.match(r"^how\b", question))
            when = bool(re.search(r"\bwhen\b|what time|how long|how soon", question))
            num = bool(re.search(r"how many|how much|how often|what percent", question))
            yes = bool(
                re.match(
                    r"^(?:well[, ]+)?(?:yes|no|yeah|nope|sure|absolutely|definitely|correct|right|of course)\b",
                    a.strip(),
                    re.I,
                )
            )
            cause = bool(re.search(r"\b(?:because|reason|since)\b", a, re.I))
            temporal = bool(
                re.search(
                    r"\b(?:today|tomorrow|yesterday|weeks?|months?|years?|days?|soon|never|last|19\d\d|20\d\d)\b",
                    a,
                    re.I,
                )
            )
            number = bool(
                re.search(
                    r"\b(?:\d+|one|two|three|four|five|million|billion|percent|none)\b",
                    a,
                    re.I,
                )
            )
            cs = [cosine(q, s) for s in sents] or [0.0]
            us = [cosine(unique, s) for s in sents] or [0.0]
            dis = [cosine(unique, s) - cosine(other, s) for s in sents] or [0.0]
            feats[i] = dict(
                stems=np.log1p(len(q)),
                miss=np.log1p(len(q - doc)),
                hit=np.log1p(len(q & doc)),
                stem_cov=ratio(q, doc),
                exclusive=ratio(unique, doc),
                exclusive_n=np.log1p(len(unique & doc)),
                shared=ratio(q, other),
                lead_cov=ratio(q, lead),
                early=ratio(q, first),
                tail_cov=ratio(q, last),
                repeated=sum(c >= 2 for c in freq) / max(1, len(q)),
                mentions=np.log1p(sum(freq) / max(1, len(q))),
                local=max(cs),
                local_unique=max(us),
                local_dis=max(dis),
                local_first=cs[0],
                unique_early=ratio(unique, lead),
                stem_pair=ratio(qb, ab),
                iq_coverage=ratio(q, src),
                binary=int(binary),
                either=int(opt),
                how=int(how),
                why=int(why),
                yn_yes=int(binary and yes),
                gives_reason=int(why and cause),
                missing=int((num and not number) or (when and not temporal)),
                vague=int(len(q) == 0),
            )
    return pd.DataFrame(feats)


@lru_cache(None)
def get(split):
    p = CACHE / (split + "_evidence.csv")
    if not p.exists():
        z = read(split)
        f = make(z[["question", "interview_answer", "interview_question", "turn_key"]])
        assert np.isfinite(f.to_numpy()).all()
        f.to_csv(p, index=False)
    return pd.read_csv(p, float_precision="round_trip")


if __name__ == "__main__":
    for s in ("train", "dev"):
        print(s, get(s).shape, flush=True)
