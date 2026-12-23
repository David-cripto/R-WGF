"""LM1B generation perplexity and mean within-sequence unigram entropy."""
import torch
import torch.nn.functional as F

GPT2_REVISION = "32b71b12589c2f8d625668d2335a01cac3249519"


def _totals(logits, ids, eos):
    # The paper's scorer counts the first EOS, then ignores repeated EOS padding.
    is_eos = ids.eq(eos)
    valid = (~is_eos | is_eos.cumsum(-1).eq(1))[:, 1:]
    nll = F.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
    return (nll * valid).sum(), valid.sum()


def build_metric(device, tokenizer=None, reference=None, tiny=False):
    """Load the frozen scorer once. Each call evaluates a new panel of BERT token IDs."""
    if not tiny:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        gpt = AutoTokenizer.from_pretrained("gpt2-large", revision=GPT2_REVISION)
        gpt.pad_token = gpt.eos_token
        scorer = AutoModelForCausalLM.from_pretrained(
            "gpt2-large", revision=GPT2_REVISION, use_safetensors=True
        ).to(device).eval()

    @torch.inference_mode()
    def evaluate(ids, per_rank=None):
        # Training validation pads on each rank. Table 4 pads the full panel once.
        total = torch.zeros(3, dtype=torch.float64, device=device)
        for panel in ids.split(per_rank or len(ids)):
            entropy = torch.zeros((), device=device)
            for row in panel.to(device):
                counts = row.unique(return_counts=True)[1]
                entropy += torch.special.entr(counts.float() / row.numel()).sum()

            if tiny:
                # Offline test of the same reduction with a fixed bigram scorer.
                tokens = panel.long().remainder(31)
                mask, eos = torch.ones_like(tokens), 31
            else:
                texts = tokenizer.batch_decode(panel, skip_special_tokens=False)
                encoded = gpt(texts, return_tensors="pt", padding=True, truncation=True,
                              max_length=128, return_token_type_ids=False)
                tokens, mask, eos = encoded.input_ids, encoded.attention_mask, gpt.eos_token_id

            nll = torch.zeros((), device=device)
            count = torch.zeros((), device=device)
            for x, m in zip(tokens.split(8), mask.split(8)):
                x = x.to(device)
                logits = (F.one_hot(x, 32).float() if tiny else
                          scorer(x, attention_mask=m.to(device), use_cache=False).logits)
                loss, weight = _totals(logits, x, eos)
                nll += loss
                count += weight
            total += torch.stack((nll, count, entropy))
        if not total[1] or not torch.isfinite(total).all():
            raise ValueError("Expected finite scores and at least one next-token target")
        return {"gen_ppl": (total[0] / total[1]).exp().item(), "entropy": total[2].item() / len(ids)}

    return evaluate
