"""Features available from the query before any model response."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from data import DEFAULT_SET  # Also adds the benchmark prompt module to sys.path.
import prompts


@dataclass(frozen=True)
class Features:
    dataset: np.ndarray
    group: np.ndarray
    query: np.ndarray
    subtype: np.ndarray
    style: np.ndarray
    views: 'QueryViews | None' = None
    signal: np.ndarray | None = None
    retrieval: np.ndarray | None = None

    def take(self, rows):
        return Features(self.dataset[rows], self.group[rows], self.query[rows], self.subtype[rows],
                        self.style[rows], self.views.take(rows) if self.views is not None else None,
                        self.signal[rows] if self.signal is not None else None,
                        self.retrieval[rows] if self.retrieval is not None else None)


@dataclass(frozen=True)
class QueryViews:
    body: np.ndarray
    choice: np.ndarray
    choice_stats: np.ndarray
    lexical: np.ndarray

    def take(self, rows):
        return QueryViews(self.body[rows], self.choice[rows], self.choice_stats[rows], self.lexical[rows])


def lexical_features(text, dimension=1024):
    words = re.findall(r'\\?[a-z]{2,}|\d+(?:\.\d+)?', text.lower())
    words = [word if not word[0].isdigit() else '<num>' for word in words]
    counts = Counter(words)
    counts.update(f'{first} {second}' for first, second in zip(words, words[1:]))
    vector = np.zeros(dimension, dtype=np.float32)
    for word, count in counts.items():
        digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
        column = int.from_bytes(digest[:4], 'little') % dimension
        vector[column] += (1 if digest[4] & 1 else -1) * (1 + np.log(count))
    return vector / max(np.linalg.norm(vector), 1e-12)


def question_features(row):
    record = row['record']
    dataset = row['dataset']
    if dataset == 'livebench':
        question = record['turns'][0]
        options = ()
        subtype = record['task']
    else:
        question, options = record['question'], record['options']
        subtype = record.get('subfield', '') if dataset == 'supergpqa' else ''
    prompt = prompts.build(row)
    option_lengths = np.array([len(option) for option in options] or [0])
    measurements = [len(prompt), len(prompt.split()), len(question), len(question.split()),
                    question.count('\n'), len(re.findall(r'\d+(?:\.\d+)?', question)),
                    len(re.findall(r'[=+*/\\^$%<>]', question)), len(re.findall(r'[^\x00-\x7f]', question)),
                    len(re.findall(r'\b[A-Z]{2,}\b', question)), len(options),
                    option_lengths.mean(), option_lengths.std()]
    return f'{row["task_group"]}/{subtype}' if subtype else '', np.log1p(measurements)


def load_question_features(ids):
    selected = set(ids)
    with DEFAULT_SET.open() as source:
        rows = (json.loads(line) for line in source)
        features = {row['sample_id']: question_features(row) for row in rows
                    if row['sample_id'] in selected}
    subtype, style = zip(*(features[sample_id] for sample_id in ids))
    return np.array(subtype), np.stack(style)
