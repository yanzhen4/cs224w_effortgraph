"""Extract query-only uncertainty features with a frozen model on the local machine."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from data import ROOT
from sol_views import MANIFEST, load_questions


MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
OUTPUT = ROOT / 'runs/router/sol_3h_20261205/query_signal.json'
NAMES = ('body_nll_mean', 'body_nll_sd', 'body_nll_p80', 'choice_entropy', 'choice_margin',
         'choice_confidence', 'choice_jsd', 'choice_vote_agreement', 'choice_log_letter_mass')
LETTERS = 'ABCDEFGHIJ'


def load_signal(ids):
    payload = json.loads(OUTPUT.read_text())
    assert payload['ids'] == ids and payload['revision'] == REVISION
    assert tuple(payload['features']) == NAMES
    return np.array(payload['values'], dtype=np.float64)


def entropy(probabilities):
    return -(probabilities * np.log(np.maximum(probabilities, 1e-12))).sum(axis=-1)


def ordered_batches(rows, tokenizer, torch, batch_size):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        batch = tokenizer.pad({'input_ids': [rows[i] for i in indices]}, return_tensors='pt')
        yield np.array(indices), batch.to('cuda')


def body_surprisal(texts, model, tokenizer, torch):
    tokens = tokenizer(texts, add_special_tokens=False, max_length=1280, truncation=True)['input_ids']
    output = np.zeros((len(tokens), 3))
    tokenizer.padding_side = 'right'
    with torch.inference_mode():
        for indices, batch in ordered_batches(tokens, tokenizer, torch, batch_size=8):
            hidden = model.model(**batch, use_cache=False).last_hidden_state
            lengths = batch['attention_mask'].sum(axis=1).cpu().numpy()
            for i, (row, length) in enumerate(zip(indices, lengths)):
                if length <= 1:
                    continue
                positions = np.linspace(0, length - 2, min(length - 1, 32), dtype=int)
                logits = model.get_output_embeddings()(hidden[i, positions]).float()
                next_tokens = batch['input_ids'][i, positions + 1]
                nll = torch.logsumexp(logits, dim=1) - logits[torch.arange(len(positions)), next_tokens]
                nll = nll.cpu().numpy()
                output[row] = [nll.mean(), nll.std(), np.quantile(nll, 0.8)]
    return output


def permutations(count):
    order = np.arange(count)
    return (order, order[::-1], np.roll(order, max(1, count // 3)))


def make_choice_prompt(tokenizer, body, choices):
    formatted = '\n'.join(f'{letter}. {choice}' for letter, choice in zip(LETTERS, choices))
    request = f'Choose the best option. Reply with just its letter.\n\n{body}\n\n{formatted}'
    turns = [{'role': 'user', 'content': request}]
    return tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True) + 'Answer:'


def summarize_choice(prob, mass):
    alternatives = prob.shape[1]
    average = prob.mean(0)
    h = entropy(prob)
    ranked = np.sort(prob, axis=1)
    vote = np.bincount(prob.argmax(1), minlength=alternatives).max() / len(prob)
    return [h.mean() / np.log(alternatives), (ranked[:, -1] - ranked[:, -2]).mean(),
            average.max(), (entropy(average) - h.mean()) / np.log(alternatives), vote, np.mean(mass)]


def choice_signal(questions, model, tokenizer, torch):
    prompts = []
    layout = []
    for i, (body, options) in enumerate(questions):
        if len(options) >= 2:
            assert len(options) <= len(LETTERS)
            for order in permutations(len(options)):
                prompts.append(make_choice_prompt(tokenizer, body, [options[j] for j in order]))
                layout.append((i, order))
    tokenizer.padding_side = 'left'
    tokenizer.truncation_side = 'left'
    tokens = tokenizer(prompts, add_special_tokens=False, max_length=1920, truncation=True)['input_ids']
    letters = [tokenizer.encode(' ' + letter, add_special_tokens=False) for letter in LETTERS]
    assert all(len(encoded) == 1 for encoded in letters)
    letter_tokens = torch.tensor(letters, device='cuda').flatten()
    aligned = [[] for _ in questions]
    letter_mass = [[] for _ in questions]
    with torch.inference_mode():
        for indices, batch in ordered_batches(tokens, tokenizer, torch, batch_size=16):
            logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            letter_logits = logits[:, letter_tokens].cpu().numpy()
            normalizer = logits.logsumexp(dim=1).cpu().numpy()
            for i, original in enumerate(indices):
                row, permutation = layout[original]
                values = letter_logits[i, :len(permutation)]
                exp = np.exp(values - values.max())
                reordered = np.empty_like(values)
                reordered[permutation] = exp / exp.sum()
                aligned[row].append(reordered)
                letter_mass[row].append(float(np.log(exp.sum()) + values.max() - normalizer[i]))
    return np.array([summarize_choice(np.stack(prob), mass) if prob else [0] * 6
                     for prob, mass in zip(aligned, letter_mass)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true', help='Only cache public model weights.')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    cache = ROOT.parent / '.cache/huggingface'
    os.environ['HF_HOME'] = str(cache)
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    if args.prepare:
        from huggingface_hub import snapshot_download
        directory = snapshot_download(MODEL, revision=REVISION, cache_dir=cache / 'hub', token=False,
                                      allow_patterns=['*.json', '*.txt', '*.safetensors'])
        print(directory, flush=True)
        return
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.monotonic()
    torch.set_num_threads(4)
    config = {'revision': REVISION, 'cache_dir': str(cache / 'hub'), 'local_files_only': True, 'token': False}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **config)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, **config).to('cuda').eval()
    manifest = json.loads(MANIFEST.read_text())
    ids = manifest['train_ids'] + manifest['test_ids']
    questions = load_questions(ids)
    body = body_surprisal([question for question, _ in questions], model, tokenizer, torch)
    print(f'Body surprisal complete at {time.monotonic() - started:.1f}s', flush=True)
    choice = choice_signal(questions, model, tokenizer, torch)
    values = np.concatenate((body, choice), axis=1)
    assert values.shape == (len(ids), len(NAMES)) and np.isfinite(values).all()
    payload = {'model': MODEL, 'revision': REVISION, 'features': NAMES, 'ids': ids,
               'values': values.round(7).tolist(), 'elapsed_seconds': round(time.monotonic() - started, 3)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    file = args.output.with_suffix('.tmp')
    file.write_text(json.dumps(payload, separators=(',', ':'), allow_nan=False) + '\n')
    file.replace(args.output)
    print(f'{len(ids)} queries → {args.output}', flush=True)


if __name__ == '__main__':
    main()
