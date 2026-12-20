"""Reconstruct small-model language-modeling inputs from public sources.

Run: python data/prepare_data.py [--out data]
Dependencies: requests, pyarrow. Data are retrieved on demand and hash checked.
Outputs are for local research; do not redistribute source texts with the code.

WikiText-2 raw v1: Merity et al. (2017), Pointer Sentinel Mixture Models,
ICLR, https://arxiv.org/abs/1609.07843. Wikipedia contributors, via
https://huggingface.co/datasets/Salesforce/wikitext (CC BY-SA 3.0, GFDL).
GSM8K: Cobbe et al. (2021), Training Verifiers to Solve Math Word Problems,
https://arxiv.org/abs/2110.14168, https://github.com/openai/grade-school-math.
LAMBADA: Paperno et al. (2016), The LAMBADA dataset: Word prediction
requiring a broad discourse context, ACL, https://aclanthology.org/P16-1144/.
OpenAI's processed test file supplies the passages. The derived partitions
are for next-token language modeling, not official task evaluation.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import itertools
import json
from pathlib import Path
import re
import time

import pyarrow.parquet as pq
import requests

WIKI = 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/'
GSM = 'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/'
SOURCES = {
    'wiki_valid': (WIKI + 'validation-00000-of-00001.parquet',
                   '204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'),
    'wiki_test': (WIKI + 'test-00000-of-00001.parquet',
                  '5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'),
    'gsm8k_train': (GSM + 'train.jsonl',
                    '17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'),
    'gsm8k_test': (GSM + 'test.jsonl',
                   '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'),
    'lambada_test': ('https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl',
                     '4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226'),
}
SEED = 17981


def fetch(name, out):
    url, digest = SOURCES[name]
    path = out / (name + '.raw')
    if not path.exists():
        for i in range(3):
            try:
                response = requests.get(url, timeout=90)
                response.raise_for_status()
                if sha256(response.content).hexdigest() != digest:
                    raise ValueError(f'Unexpected file hash for {url}. Check source version.')
                path.write_bytes(response.content)
                break
            except requests.RequestException:
                if i == 2:
                    raise
                time.sleep(2**i)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected file hash for {path}. Remove stale cache and retry.')
    return path


def order(key):
    return sha256(f'{SEED}|{key}'.encode('utf-8')).digest()


def wiki_rows(path, split):
    """Keep long paragraphs, equalize article coverage near the top of the list."""
    texts = [s.strip() for s in pq.read_table(path)['text'].to_pylist()]
    article = 0
    groups = defaultdict(list)
    for i, s in enumerate(texts):
        # Blank lines distinguish true article titles from two equations in test.
        if (re.fullmatch(r'= (?![=]).+?(?<![=]) =', s) and not s.endswith(' = =')
                and not texts[i - 1] and not texts[i + 1]):
            article += 1
        elif len(s.split()) >= 64:
            if not article:
                raise ValueError('Missing WikiText article title.')
            group = f'wiki_{split}_{article:04d}'
            groups[group].append({'id': f'{group}:{i:05d}', 'text': s})
    if len(groups) != 60 or article != 60:
        raise ValueError('Unexpected WikiText article count.')
    streams = [sorted(groups[group], key=lambda row: order(row['id']))
               for group in sorted(groups, key=order)]
    return [row for batch in itertools.zip_longest(*streams) for row in batch if row]


def json_rows(path, key, prefix, min_words=0):
    """Remove exact duplicates and return a reproducible ordering of records."""
    rows, seen = [], set()
    with path.open(encoding='utf-8') as f:
        for i, line in enumerate(f):
            text = json.loads(line)[key].strip()
            if text in seen or len(text.split()) < min_words:
                continue
            seen.add(text)
            rows.append({'id': f'{prefix}_{i:05d}', 'text': text})
    return sorted(rows, key=lambda row: order(row['id']))


def prepare(out='data'):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = {name: fetch(name, out) for name in SOURCES}
    lambada = json_rows(raw['lambada_test'], 'text', 'lambada', min_words=64)
    cut = len(lambada) // 5
    splits = {
        'wiki_valid': wiki_rows(raw['wiki_valid'], 'valid'),
        'wiki_test': wiki_rows(raw['wiki_test'], 'test'),
        'gsm8k_valid': json_rows(raw['gsm8k_train'], 'question', 'gsm8k_train'),
        'gsm8k_test': json_rows(raw['gsm8k_test'], 'question', 'gsm8k_test'),
        'lambada_valid': lambada[:cut],
        'lambada_test': lambada[cut:],
    }
    for task in ('wiki', 'gsm8k', 'lambada'):
        valid = {row['text'] for row in splits[task + '_valid']}
        test = {row['text'] for row in splits[task + '_test']}
        if valid & test:
            raise ValueError(f'Duplicate {task} text across splits.')
    for name, rows in splits.items():
        path = out / (name + '.jsonl')
        tmp = path.with_suffix('.tmp')
        with tmp.open('w', encoding='utf-8', newline='\n') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=True) + '\n')
        tmp.replace(path)
        print(name, len(rows), sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='data')
    prepare(parser.parse_args().out)
