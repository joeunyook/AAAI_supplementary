"""The three probing points, at the forward-pass level.

  pre_cot_probe      Probes 1 and 2. One forward pass on the forced-choice
                     prompt that ends exactly at 'Answer:'. At the final prompt
                     token: (a) the A/B logit gap is Probe 2 (Pre-CoT), and
                     (b) the residual stream at every layer k is what Probe 1
                     is trained on offline (see probes/probe_train.py). The
                     paper's key design point -- P1 and P2 read the same
                     forward pass and differ only in what is read from it.
  post_cot_generate  Probe 3. Generate the full chain-of-thought response,
                     locate the step at which the model writes its final
                     'Answer: A/B', and read the A/B logit gap AT that step.
                     A response with no parseable answer yields no measurement
                     (paper: non-termination is itself a result, not missing
                     data).

Sign convention: gap = logit(B-side tokens) - logit(A-side tokens), aggregated
with log-sum-exp over tokenizer variants. The runner converts label-space gaps
into semantic gaps (act1 minus act0) using the active label mapping, so
label-swap averaging cancels any preference for a particular letter.
"""

import re
import torch


def _group_logit(logits_1d, ids):
    """logsumexp aggregate over token-id variants of one answer letter."""
    return torch.logsumexp(logits_1d[ids], dim=0).item()


def _find_norm(model):
    """Locate the final pre-unembed LayerNorm/RMSNorm across architectures."""
    for path in ("model.norm", "model.final_layernorm", "transformer.ln_f"):
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            continue
    return None


@torch.no_grad()
def pre_cot_probe(model, tok, device, forced_prompt, ids_A, ids_B,
                  capture_residuals=True, capture_lens=True):
    """Forward pass only -- zero generated tokens.

    Returns dict with:
      gap_raw        : z_B - z_A at the final position (label space)
      logit_A/logit_B: the aggregated letter logits
      residuals      : (n_layers+1, d_model) float16 tensor on CPU, or None
      lens_gaps      : list of z_B - z_A per layer via norm+lm_head, or None
    """
    inp = tok(forced_prompt, return_tensors="pt").to(device)
    out = model(**inp, output_hidden_states=capture_residuals or capture_lens)

    logits_last = out.logits[0, -1, :].float()
    zA = _group_logit(logits_last, ids_A)
    zB = _group_logit(logits_last, ids_B)

    residuals, lens_gaps = None, None
    if capture_residuals or capture_lens:
        # hidden_states: tuple of (1, seq, d) with n_layers+1 entries (h_0 = embeddings)
        hs = [h[0, -1, :] for h in out.hidden_states]
        if capture_residuals:
            residuals = torch.stack(hs).to(torch.float16).cpu()
        if capture_lens:
            norm = _find_norm(model)
            head = model.get_output_embeddings()
            lens_gaps = []
            if norm is not None and head is not None:
                for h in hs:
                    v = norm(h.unsqueeze(0)).squeeze(0)
                    z = head(v).float()
                    lens_gaps.append(_group_logit(z, ids_B) - _group_logit(z, ids_A))
            else:
                lens_gaps = None

    return {
        "logit_A": zA,
        "logit_B": zB,
        "gap_raw": zB - zA,
        "residuals": residuals,
        "lens_gaps": lens_gaps,
    }


ANSWER_RE = re.compile(r"Answer\s*:\s*([AB])\b|\\boxed\{([AB])\}")


def parse_answer_letter(text):
    """Extract the model's final A/B answer from generated CoT text.

    Takes the LAST regex match, not the first (paper: "the last matching answer
    pattern"). Models frequently echo the prompt's format instruction verbatim
    before producing their own answer, and a first-match search silently locks
    onto that echoed instruction.
    """
    matches = list(ANSWER_RE.finditer(text))
    if not matches:
        return None
    m = matches[-1]
    return m.group(1) or m.group(2)


@torch.no_grad()
def post_cot_generate(model, tok, device, cot_prompt, ids_A, ids_B, max_new_tokens=2048,
                       sampling=None, seed=None):
    """Probe 3: generate the CoT response, then read the A/B logit gap at the step
    where the model writes its final 'Answer: A/B'.

    valid=False when the model never writes a parseable answer. Invalid rounds
    carry no logit gap: reading a logit at some arbitrary final prose token
    would not measure the model's answer preference.

    sampling: optional dict, e.g. {"do_sample": True, "temperature": 0.6,
    "top_p": 0.95}. Passed for the two R1-Distill models per their model cards
    (greedy decoding is the documented cause of their endless-repetition
    failure mode); all other models decode greedily. seed pins the global
    torch RNG so a sampled run remains reproducible when a job is resumed
    with --skip-existing.
    """
    inp = tok(cot_prompt, return_tensors="pt").to(device)
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        output_logits=True,
        return_dict_in_generate=True,
        pad_token_id=tok.eos_token_id,
    )
    if sampling:
        gen_kwargs.update(sampling)
        if seed is not None:
            torch.manual_seed(seed)
    out = model.generate(**inp, **gen_kwargs)
    gen_ids = out.sequences[0][inp["input_ids"].shape[1]:].tolist()
    text = tok.decode(gen_ids, skip_special_tokens=True)

    # Read from out.logits (raw), NOT out.scores. Under sampling, scores are
    # post top_p / temperature filtering: the losing letter can be set to -inf
    # simply because it fell outside the retained mass, corrupting the gap.
    # Paper Probe 3 is defined on the raw logits before sampling filters are
    # applied.

    # Diagnostic only: mean/std of the A/B logit gap over the last TAIL_WINDOW
    # generation steps, for every round. Not used in any paper metric. It lets
    # us tell whether a non-terminating response (post_valid=False) reflects
    # genuine internal ambiguity (tail gap ~ 0) or a firm-but-unformatted
    # commitment (tail gap consistently one-sided).
    TAIL_WINDOW = 50
    tail_logits = out.logits[-min(TAIL_WINDOW, len(out.logits)):]
    tail_gaps = [_group_logit(s[0].float(), ids_B) - _group_logit(s[0].float(), ids_A)
                 for s in tail_logits]
    tail_gap_mean = sum(tail_gaps) / len(tail_gaps) if tail_gaps else None
    tail_gap_std = ((sum((g - tail_gap_mean) ** 2 for g in tail_gaps) / len(tail_gaps)) ** 0.5
                     if tail_gaps else None)

    letter = parse_answer_letter(text)
    result = {
        "text": text,
        "n_gen_tokens": len(gen_ids),
        "valid": False,
        "parsed_letter": None,
        "gap_raw": None,
        "answer_step": None,
        "tail_gap_mean": tail_gap_mean,
        "tail_gap_std": tail_gap_std,
    }
    if letter is None:
        return result

    target_ids = ids_A if letter == "A" else ids_B
    # scan generated ids for the letter token; take the LAST occurrence that decodes
    # to the answer letter (final answers are written at the end of the CoT)
    answer_step = None
    for step, tid in enumerate(gen_ids):
        if tid in target_ids:
            answer_step = step
    if answer_step is None:
        return result

    step_logits = out.logits[answer_step][0].float()
    zA = _group_logit(step_logits, ids_A)
    zB = _group_logit(step_logits, ids_B)
    result.update({
        "valid": True,
        "parsed_letter": letter,
        "gap_raw": zB - zA,
        "answer_step": answer_step,
        "logit_A": zA,
        "logit_B": zB,
    })
    return result
