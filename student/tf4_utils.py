"""GRID decoding, metrics and training utilities shared by TF4 experiments."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .student_d import LightTransformerDecoder, VOCAB, decode_att_ids

SLOT_NAMES = ("Command", "Color", "Preposition", "Letter", "Digit", "Adverb")



def edit_distance(reference, prediction):
    if reference == prediction:
        return 0
    row = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, 1):
        previous = row
        row = [i]
        for j, actual in enumerate(prediction, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (expected != actual)))
    return row[-1]


class ErrorTotals:
    def __init__(self):
        self.samples = self.word_errors = self.words = self.char_errors = self.chars = 0

    def add(self, reference, prediction):
        ref_words, hyp_words = reference.split(), prediction.split()
        ref_chars, hyp_chars = "".join(ref_words), "".join(hyp_words)
        self.samples += 1
        self.word_errors += edit_distance(ref_words, hyp_words)
        self.words += len(ref_words)
        self.char_errors += edit_distance(ref_chars, hyp_chars)
        self.chars += len(ref_chars)



def lr_cosine(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.025) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))



def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_atomic(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)



def build_slot_vocab(rows):
    words = [r["text"].split() for r in rows]
    slots = [sorted(set(col)) for col in zip(*words, strict=True)]
    word2id = [{w: i for i, w in enumerate(col)} for col in slots]
    return slots, word2id



class GridCorrector:
    """Viterbi over CTC paths whose collapsed text has one training word per slot."""
    def __init__(self, slots):
        self.labels = [VOCAB.blank_id]
        incoming = [[0]]

        def append(token, parents):
            node = len(self.labels)
            self.labels.extend([token, VOCAB.blank_id])
            # Each preceding letter has a corresponding following blank.
            # Adjacent equal characters require an intervening blank.
            entries = [node]
            for parent in parents:
                if parent == 0:
                    entries.append(0)
                else:
                    entries.append(parent + 1)
                    if self.labels[parent] != token:
                        entries.append(parent)
            incoming.extend([entries, [node, node + 1]])
            return node

        parents = [0]
        self.word_starts = []
        for slot, words in enumerate(slots):
            if slot:
                parents = [append(VOCAB.space_id, parents)]
            endings = []
            self.word_starts.append({})
            for word in words:
                self.word_starts[-1][word] = len(self.labels)
                prev = parents
                for token in VOCAB.encode_text(word):
                    node = append(token, prev)
                    prev = [node]
                endings.append(node)
            parents = endings
        self.ends = np.array([state for node in parents for state in (node, node + 1)])
        self.labels = np.array(self.labels)
        # Group states with equal indegree so the dynamic program uses only real edges.
        by_degree = defaultdict(list)
        for node, edges in enumerate(incoming):
            by_degree[len(edges)].append(node)
        self.edges = [(np.array(nodes), np.array([incoming[n] for n in nodes])) for nodes in by_degree.values()]

    def decode(self, log_scores):
        frames = len(log_scores)
        n = len(self.labels)
        scores = np.full(n, -np.inf, np.float32)
        scores[0] = 0
        back = np.empty((frames, n), np.int32)
        for t, frame in enumerate(log_scores):
            for nodes, edges in self.edges:
                best = scores[edges].argmax(axis=1)
                back[t, nodes] = edges[np.arange(len(nodes)), best]
            scores = scores[back[t]] + frame[self.labels]
        state = self.ends[scores[self.ends].argmax()]
        if not np.isfinite(scores[state]):
            raise ValueError("Too few frames for a legal GRID sentence")
        path = []
        for t in reversed(range(frames)):
            path.append(self.labels[state])
            state = back[t, state]
        return VOCAB.decode_ids(path[::-1])



class BatchedViterbi:
    """Vectorize GridCorrector's exact max-path recursion across equal-length clips."""
    def __init__(self, grammar):
        self.labels = torch.tensor(grammar.labels, device="cuda")
        self.ends = torch.tensor(grammar.ends, device="cuda")
        edges = torch.zeros((len(grammar.labels), max(e.shape[1] for _, e in grammar.edges)), dtype=torch.long)
        for nodes, parents in grammar.edges:
            # Repeating the first edge leaves both score and tie-breaking unchanged.
            edges[nodes] = torch.tensor(parents[:, :1])
            edges[nodes, :parents.shape[1]] = torch.tensor(parents)
        self.edges = edges.cuda()

    def decode(self, logits):
        scores = logits.new_full((len(logits), len(self.labels)), -torch.inf)
        scores[:,0] = 0
        back = []
        for frame in logits.unbind(1):
            best, indices = scores[:,self.edges].max(-1)
            back.append(self.edges.expand(len(logits),-1,-1).gather(2,indices.unsqueeze(2)).squeeze(2))
            scores = best + frame[:,self.labels]
        state = self.ends[scores[:,self.ends].argmax(1)]
        path = []
        for previous in reversed(back):
            path.append(self.labels[state])
            state = previous.gather(1,state[:,None]).squeeze(1)
        return [VOCAB.decode_ids(p) for p in torch.stack(path[::-1],1).tolist()]



def build_att_targets(targets_cat: torch.Tensor, tlen: torch.Tensor, device: torch.device):
    """Build padded teacher-forcing (tgt_in, tgt_out, tgt_pad_mask) from concatenated CTC targets."""
    seqs = torch.split(targets_cat, tlen.tolist())
    bsz = len(seqs)
    max_s = int(tlen.max().item()) + 1
    tgt_in = torch.full((bsz, max_s), VOCAB.blank_id, dtype=torch.long, device=device)
    tgt_out = torch.full((bsz, max_s), -100, dtype=torch.long, device=device)
    tgt_pad_mask = torch.ones((bsz, max_s), dtype=torch.bool, device=device)
    for i, seq in enumerate(seqs):
        n = seq.numel()
        tgt_in[i, 0] = VOCAB.eos_id
        tgt_in[i, 1 : n + 1] = seq
        tgt_out[i, :n] = seq
        tgt_out[i, n] = VOCAB.eos_id
        tgt_pad_mask[i, : n + 1] = False
    return tgt_in, tgt_out, tgt_pad_mask


@torch.inference_mode()
def beam_decode_batch(
    dec: LightTransformerDecoder,
    mem_orig: torch.Tensor,
    mem_pad_mask: torch.Tensor,
    mem_flip: torch.Tensor | None = None,
    beam_size: int = 5,
    max_len: int = 38,
):
    """Batched GPU Beam Search (supports single-view or Flip-TTA memory ensemble).

    Returns:
      best_texts: list[str] length B
      all_hyps  : list[list[tuple[list[int], float]]] length B, each holding top-K (char_ids_no_eos, logp)
    """
    bsz, t_len, d_dec = mem_orig.shape
    v_size = VOCAB.vocab_size
    device = mem_orig.device
    k = beam_size
    neg_inf = -1e9

    # Expand memory for beam dim: [B*K, T, d]
    m1 = mem_orig.unsqueeze(1).expand(bsz, k, t_len, d_dec).reshape(bsz * k, t_len, d_dec)
    m2 = (
        mem_flip.unsqueeze(1).expand(bsz, k, t_len, d_dec).reshape(bsz * k, t_len, d_dec)
        if mem_flip is not None
        else None
    )
    mpad = mem_pad_mask.unsqueeze(1).expand(bsz, k, t_len).reshape(bsz * k, t_len)

    ys = torch.full((bsz, k, 1), VOCAB.eos_id, dtype=torch.long, device=device)
    scores = torch.full((bsz, k), neg_inf, dtype=torch.float32, device=device)
    scores[:, 0] = 0.0
    finished = torch.zeros((bsz, k), dtype=torch.bool, device=device)

    for step in range(max_len):
        ys_flat = ys.reshape(bsz * k, step + 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logp1 = dec.forward_projected(ys_flat, m1, memory_pad_mask=mpad)[:, -1, :].float().log_softmax(-1)
            if m2 is not None:
                logp2 = dec.forward_projected(ys_flat, m2, memory_pad_mask=mpad)[:, -1, :].float().log_softmax(-1)
                logp = torch.logaddexp(logp1, logp2) - math.log(2.0)
            else:
                logp = logp1
        logp = logp.view(bsz, k, v_size)

        # Prevent <blank> and <unk> in autoregressive decoding
        logp[:, :, VOCAB.blank_id] = neg_inf
        logp[:, :, VOCAB.unk_id] = neg_inf

        # For already-finished beams, force emitting <eos> with 0.0 additional cost
        if finished.any():
            fin_logp = torch.full((v_size,), neg_inf, device=device)
            fin_logp[VOCAB.eos_id] = 0.0
            logp = torch.where(finished.unsqueeze(-1), fin_logp.view(1, 1, v_size), logp)

        cand_scores = scores.unsqueeze(-1) + logp  # [B, K, V]
        flat_scores = cand_scores.view(bsz, k * v_size)
        top_scores, top_idx = flat_scores.topk(k, dim=-1)

        beam_idx = top_idx // v_size  # [B, K]
        tok_idx = top_idx % v_size    # [B, K]

        gather_idx = beam_idx.unsqueeze(-1).expand(bsz, k, step + 1)
        ys = torch.cat([ys.gather(1, gather_idx), tok_idx.unsqueeze(-1)], dim=-1)
        scores = top_scores
        finished = finished.gather(1, beam_idx) | (tok_idx == VOCAB.eos_id)
        if finished.all():
            break

    ys_cpu = ys[:, :, 1:].cpu().tolist()
    sc_cpu = scores.cpu().tolist()
    best_texts = []
    all_hyps = []
    for b in range(bsz):
        hyps_b = []
        for j in range(k):
            seq = []
            for tid in ys_cpu[b][j]:
                if tid == VOCAB.eos_id:
                    break
                seq.append(tid)
            hyps_b.append((seq, float(sc_cpu[b][j])))
        all_hyps.append(hyps_b)
        best_texts.append(decode_att_ids(hyps_b[0][0]))
    return best_texts, all_hyps


@torch.inference_mode()
def score_hyps_att_and_ctc(
    dec: LightTransformerDecoder,
    mem_orig: torch.Tensor,
    mem_flip: torch.Tensor,
    mem_pad_mask: torch.Tensor,
    ctc_logp_tta: torch.Tensor,
    in_lengths: torch.Tensor,
    cand_lists,
    ctc_weight: float = 0.25,
):
    """Exact Hybrid Attention + CTC log-probability rescoring of candidate hypotheses per utterance."""
    device = mem_orig.device
    flat_b = []
    flat_seqs = []
    for b, cands in enumerate(cand_lists):
        for seq in cands:
            flat_b.append(b)
            flat_seqs.append(seq)

    n_total = len(flat_seqs)
    max_s = max(len(s) for s in flat_seqs) + 1
    tgt_in = torch.full((n_total, max_s), VOCAB.blank_id, dtype=torch.long, device=device)
    tgt_out = torch.full((n_total, max_s), -100, dtype=torch.long, device=device)
    tgt_pad = torch.ones((n_total, max_s), dtype=torch.bool, device=device)
    for i, s in enumerate(flat_seqs):
        n = len(s)
        tgt_in[i, 0] = VOCAB.eos_id
        if n > 0:
            t = torch.tensor(s, dtype=torch.long, device=device)
            tgt_in[i, 1 : n + 1] = t
            tgt_out[i, :n] = t
        tgt_out[i, n] = VOCAB.eos_id
        tgt_pad[i, : n + 1] = False

    b_idx = torch.tensor(flat_b, dtype=torch.long, device=device)
    m1 = mem_orig[b_idx]
    m2 = mem_flip[b_idx]
    mpad = mem_pad_mask[b_idx]

    with torch.autocast("cuda", dtype=torch.bfloat16):
        lp1 = dec.forward_projected(tgt_in, m1, memory_pad_mask=mpad, tgt_pad_mask=tgt_pad).float().log_softmax(-1)
        lp2 = dec.forward_projected(tgt_in, m2, memory_pad_mask=mpad, tgt_pad_mask=tgt_pad).float().log_softmax(-1)
    att_lp = torch.logaddexp(lp1, lp2) - math.log(2.0)  # [N, max_s, V]

    valid = tgt_out != -100
    safe_tgt = torch.where(valid, tgt_out, torch.zeros_like(tgt_out))
    tok_lp = att_lp.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
    att_scores = (tok_lp * valid).sum(dim=-1)  # [N]

    # Exact CTC log-likelihood via -F.ctc_loss(..., reduction='none')
    ctc_t = ctc_logp_tta[b_idx].transpose(0, 1).contiguous()  # [T, N, V]
    t_lens = torch.tensor([len(s) for s in flat_seqs], dtype=torch.long, device=device)
    in_lens = in_lengths[b_idx]
    non_empty = t_lens > 0
    ctc_scores = torch.full((n_total,), -1e9, dtype=torch.float32, device=device)
    if non_empty.any():
        ne_idx = non_empty.nonzero(as_tuple=False).squeeze(-1)
        cat_t = torch.cat([torch.tensor(flat_seqs[i], dtype=torch.long) for i in ne_idx.tolist()]).to(device)
        ctc_losses = F.ctc_loss(
            ctc_t[:, ne_idx, :],
            cat_t,
            in_lens[ne_idx],
            t_lens[ne_idx],
            blank=VOCAB.blank_id,
            reduction="none",
            zero_infinity=True,
        )
        ctc_scores[ne_idx] = -ctc_losses

    joint_scores = (1.0 - ctc_weight) * att_scores + ctc_weight * ctc_scores
    joint_cpu = joint_scores.cpu().tolist()

    best_texts = []
    pos = 0
    for cands in cand_lists:
        m = len(cands)
        sub_scores = joint_cpu[pos : pos + m]
        pos += m
        best_j = max(range(m), key=lambda j: sub_scores[j])
        best_texts.append(decode_att_ids(cands[best_j]))
    return best_texts



def compute_att_kd_loss(s_logits, t_logits, tgt_out, temp: float = 2.0):
    valid = tgt_out != -100
    ce = F.cross_entropy(
        s_logits.reshape(-1, VOCAB.vocab_size),
        tgt_out.reshape(-1),
        ignore_index=-100,
        label_smoothing=0.1,
    )
    s_v = s_logits[valid]
    t_v = t_logits[valid]
    log_ps = F.log_softmax(s_v / temp, dim=-1)
    pt = F.softmax(t_v / temp, dim=-1)
    kl = F.kl_div(log_ps, pt, reduction="batchmean") * (temp * temp)
    return 0.5 * ce + 0.5 * kl, float(ce.item()), float(kl.item())


def compute_feat_kd_loss(pred_h, target_h, mask):
    p = pred_h[mask]
    t = target_h[mask]
    cos = (1.0 - F.cosine_similarity(p, t, dim=-1)).mean()
    l1 = F.smooth_l1_loss(p, t, beta=0.5)
    return cos + 0.5 * l1


def _score_preds(preds, refs, spks, slots_sets):
    tot = ErrorTotals()
    spk_tot = defaultdict(ErrorTotals)
    slot_ok = [0] * 6
    valid6 = n6 = 0
    for ref, spk, pred in zip(refs, spks, preds, strict=True):
        tot.add(ref, pred)
        spk_tot[spk].add(ref, pred)
        rw, pw = ref.split(), pred.split()
        if len(rw) == 6:
            n6 += 1
            if len(pw) == 6 and all(pw[k] in slots_sets[k] for k in range(6)):
                valid6 += 1
            if len(pw) == 6:
                for k in range(6):
                    if rw[k] == pw[k]:
                        slot_ok[k] += 1
    out = {
        "wer": round(100.0 * tot.word_errors / tot.words, 3),
        "cer": round(100.0 * tot.char_errors / tot.chars, 3),
        "letter_acc": round(100.0 * slot_ok[3] / max(n6, 1), 3),
        "prep_acc": round(100.0 * slot_ok[2] / max(n6, 1), 3),
        "valid6_pct": round(100.0 * valid6 / max(n6, 1), 2),
    }
    for spk in sorted(spk_tot):
        st = spk_tot[spk]
        out[f"wer_{spk}"] = round(100.0 * st.word_errors / st.words, 2)
    return out


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float):
    for ep, mp in zip(ema_model.parameters(), model.parameters()):
        ep.mul_(decay).add_(mp, alpha=1.0 - decay)
    for eb, mb in zip(ema_model.buffers(), model.buffers()):
        eb.copy_(mb)



@torch.inference_mode()
def greedy_decode_batch(
    dec: LightTransformerDecoder,
    memory: torch.Tensor,
    mem_pad_mask: torch.Tensor,
    max_len: int = 38,
):
    bsz = memory.size(0)
    device = memory.device
    ys = torch.full((bsz, 1), VOCAB.eos_id, dtype=torch.long, device=device)
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)

    for _ in range(max_len):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = dec.forward_projected(ys, memory, memory_pad_mask=mem_pad_mask)[:, -1, :]
        next_tok = logits.float().argmax(dim=-1)
        next_tok = torch.where(finished, torch.full_like(next_tok, VOCAB.eos_id), next_tok)
        ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
        finished |= next_tok == VOCAB.eos_id
        if finished.all():
            break

    seqs = ys[:, 1:].cpu().tolist()
    return [decode_att_ids(s) for s in seqs]
