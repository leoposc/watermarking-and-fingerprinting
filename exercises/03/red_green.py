"""
Kirchenbauer, Geiping et al. A Watermark for Large Language Models. PMLR ICML, 2023.
https://proceedings.mlr.press/v202/kirchenbauer23a/kirchenbauer23a.pdf
"""

import hashlib
import math
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import GPT2LMHeadModel, GPT2Tokenizer

torch.manual_seed(123)

# GPT-2 Small
device = torch.device('mps')
model_name = 'gpt2'
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name).to(device)
model.eval()

# Input query
input_ids = tokenizer.encode('Pizza margherita\nIngredients:\n', return_tensors='pt')
generated = input_ids.clone().to(device)
print(tokenizer.decode(generated[0]), end=' ', flush=True)

# generator parameters
beam_depth = 5
beam_width = 10
max_new_tokens = 50
# watermarking parameters
apply_watermark = False
gamma = .5  # % of green vocab
delta = math.log(2)  # logit correction


def next_log_probs(prefix):
    """Return log-probabilities for the next token."""
    with torch.no_grad():
        logits = model(prefix).logits[:, -1]
        return F.log_softmax(logits, dim=-1)


def score_continuation(prefix):
    """Greedy lookahead for beam_depth steps."""
    score = 0.0
    for _ in range(beam_depth):
        lp = next_log_probs(prefix)
        next_id = lp.argmax(dim=-1, keepdim=True)
        score += lp[0, next_id]
        prefix = torch.cat([prefix, next_id], dim=1)
    return score.item()


def label_green(token_text, vocab_size):
    """Return boolean mask for green tokens based on hashed previous word.
        bias the greens' logits with hardness delta
        softmax(a)_i alpha exp(a_i + delta1_{i in G})
    """
    # hash the previous token text
    h = hashlib.sha256(token_text.encode('utf-8')).digest()
    seed = int.from_bytes(h[:8], byteorder='big')

    # create pseudo-random permutation of the vocabulary
    g = torch.Generator()
    g.manual_seed(seed)

    perm = torch.randperm(vocab_size, generator=g)

    # label the first gamma% as green
    k = int(gamma * vocab_size)
    green_indices = perm[:k]
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    mask[green_indices] = True

    return mask






for _ in range(max_new_tokens):

    # next-token logits
    lp = next_log_probs(generated)
    vocab_size = lp.size[-1]

    # TODO: watermark
    if apply_watermark:
        # TODO: modify lp with green/red watermarking
        # get previous token
        prev_token_id = generated[0, -1].item()
        prev_token_text = tokenizer.decode([prev_token_id])

        # compute green token mask
        green_mask = label_green(prev_token_text, vocab_size)

        # add delta to green tokens
        lp_w = lp.clone()
        lp_w[0, green_mask] += delta

    # k-top tokens
    top_lp, top_ids = torch.topk(lp_w if apply_watermark else lp, beam_width, dim=-1)

    # score tokens (lookahead)
    scores = torch.tensor([
        (logp + score_continuation(torch.cat([generated, tid.view(1,1)], dim=1))).item()
        for logp, tid in zip(top_lp[0], top_ids[0])
    ])

    # convert to probabilities
    probs = F.softmax(scores, dim=0)

    # sample the next token
    choice = torch.multinomial(probs, 1).item()
    next_token = top_ids[0, choice].view(1, 1)
    if next_token.item() == tokenizer.eos_token_id:
        break

    # print and save
    print(tokenizer.decode(next_token[0]), end=' ', flush=True)
    generated = torch.cat([generated, next_token], dim=1)

print()


# TODO: recalculate green-red score
...
