"""AI@UMS reproduction: labels, sliding windows, loss, model. Run this file for self-checks."""
import torch
import torch.nn as nn
import torch.nn.functional as F

CLARITY = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
EVASION = ["Explicit", "Implicit", "Dodging", "General", "Deflection", "Partial/half-answer",
           "Declining to answer", "Claims ignorance", "Clarification"]
LABELS = {"task1": CLARITY, "task2": EVASION}
SPECIAL = ["<question>", "</question>", "<answer>", "</answer>"]


def qa_text(question, answer):
    return f"<question> {question.strip()} </question> <answer> {answer.strip()} </answer>"


def window_starts(n, win, step):
    """Starts of consecutive windows covering all n tokens; the last one may be short (padded later)."""
    starts = [0]
    while starts[-1] + win < n:
        starts.append(starts[-1] + step)
    return starts


def make_windows(ids, tok, win=510, step=255, max_len=512):
    """Paper: W=512, S=256. We keep 510 content tokens + <s></s> = 512, step 255 (50% overlap)."""
    out = []
    for s in window_starts(len(ids), win, step):
        w = [tok.cls_token_id] + ids[s:s + win] + [tok.sep_token_id]
        out.append(w + [tok.pad_token_id] * (max_len - len(w)))
    return out


def focal_ls_loss(logits, y, class_weight, gamma=1.0, eps=0.05):
    """loss_i = w[y_i] * (1 - p_t)^gamma * CE_labelsmoothed_i, averaged over the batch."""
    logp = F.log_softmax(logits.float(), dim=-1)
    k = logits.size(-1)
    target = torch.full_like(logp, eps / k).scatter_(1, y[:, None], 1 - eps + eps / k)
    ce = -(target * logp).sum(-1)
    pt = logp.gather(1, y[:, None]).squeeze(1).exp()
    return (class_weight[y] * (1 - pt).pow(gamma) * ce).mean()


class Classifier(nn.Module):
    def __init__(self, encoder, n_labels, dropout=0.3):
        super().__init__()
        self.encoder = encoder
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(encoder.config.hidden_size, n_labels)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(self.drop(h))


def _selftest():
    # windows cover every token, have the right step, and fixed length
    for n in [1, 509, 510, 511, 765, 766, 2000]:
        st = window_starts(n, 510, 255)
        assert st[-1] + 510 >= n and all(b - a == 255 for a, b in zip(st, st[1:])), n
        assert len(st) == 1 or st[-2] + 510 < n, n
    class T: cls_token_id, sep_token_id, pad_token_id = 0, 2, 1
    ws = make_windows(list(range(3, 1003)), T)
    assert all(len(w) == 512 and w[0] == 0 for w in ws) and len(ws) == 3
    # with gamma=0, eps=0, unit weights the loss equals plain cross-entropy
    torch.manual_seed(0)
    lg, y = torch.randn(8, 3), torch.randint(0, 3, (8,))
    assert torch.allclose(focal_ls_loss(lg, y, torch.ones(3), 0.0, 0.0), F.cross_entropy(lg, y))
    # focal term shrinks the loss
    assert focal_ls_loss(lg, y, torch.ones(3), 1.0, 0.0) < F.cross_entropy(lg, y)
    print("core self-test OK")


if __name__ == "__main__":
    _selftest()
