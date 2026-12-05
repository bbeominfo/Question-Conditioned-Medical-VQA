"""All models. Every model has the same four shared parts; only the "middle" differs.

    question feature ──► QuestionProjection ──► z ──────────────────────────────┐
                                                                                │
    global tokens ──► ExpertProjection ─┐                                       │
                                        ├─► middle ─► QuestionPooling ─► AnswerHead ─► answer
    local tokens  ──► ExpertProjection ─┘   (H, z)    (one per expert)   [r_g; r_l; z]

    middle = None           : baselines (question_only, global_only, local_only, concat)
    middle = Communication  : ours ("comm") and its controls (comm_noq, comm_qindep, joint_attn)
    middle = TokenRefine    : concat_matched, a parameter-matched control with no exchange

Notation (same as Eq. 1 in the proposal):
    H[e] : tokens of expert e ("global" or "local"), shape [batch, num_tokens, d]
    z    : projected question vector, shape [batch, d]
    i, j : receiving expert and sending expert

Note: module attribute names (proj, pool, wq, wk, ...) must stay the same, otherwise the
trained model.pt files in the runs folder can no longer be loaded.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EXPERTS = ("global", "local")
PAIRS = (("global", "local"), ("local", "global"))     # (receiver i, sender j)


# =============================================================================
# Shared parts
# =============================================================================

def sincos_2d(grid, d, ref=32):
    """Fixed 2D sine-cosine position embeddings, shape [grid*grid, d]. No parameters.

    Positions are patch centers in (0, 1), scaled by `ref`. So a 16x16 grid (global) and a
    32x32 grid (local) over the same image use the same coordinates: a global patch and the
    4 local patches it covers get similar embeddings.
    """
    assert d % 4 == 0, "d must be divisible by 4"
    centers = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid * ref
    yy, xx = torch.meshgrid(centers, centers, indexing="ij")
    freqs = 1.0 / (10000 ** (torch.arange(d // 4, dtype=torch.float32) / (d // 4)))
    x = xx.reshape(-1, 1) * freqs
    y = yy.reshape(-1, 1) * freqs
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], dim=1)


class ExpertProjection(nn.Module):
    """Image tokens [B, n, image_dim] -> [B, n, d], plus position embeddings."""

    def __init__(self, in_dim, d, dropout=0.1):
        super().__init__()
        self.d = d
        self.proj = nn.Linear(in_dim, d)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self._pos = {}                       # cache of position embeddings per (grid, device)

    def pos(self, num_tokens, device):
        grid = math.isqrt(num_tokens)
        assert grid * grid == num_tokens, f"expected a square token grid, got {num_tokens} tokens"
        key = (grid, device)
        if key not in self._pos:
            self._pos[key] = sincos_2d(grid, self.d).to(device)
        return self._pos[key]

    def forward(self, x):
        return self.drop(self.norm(self.proj(x)) + self.pos(x.shape[1], x.device))


class QuestionProjection(nn.Module):
    """Cached question vector [B, text_dim] -> z [B, d]."""

    def __init__(self, in_dim, d, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.Dropout(dropout))

    def forward(self, q):
        return self.net(q)


class QuestionPooling(nn.Module):
    """Turn an expert's tokens into one vector, weighting tokens by relevance to the question.

    score_k = (H_k W_k) . (z W_q) / sqrt(d);   a = softmax(score);   r = sum_k a_k H_k
    Returns (r [B, d], attention weights a [B, n]).
    """

    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.scale = d ** -0.5

    def forward(self, H, z):
        scores = (self.k(H) @ self.q(z).unsqueeze(-1)).squeeze(-1) * self.scale   # [B, n]
        attn = scores.softmax(dim=-1)
        pooled = (attn.unsqueeze(-1) * H).sum(1)                                   # [B, d]
        return pooled, attn


class AnswerHead(nn.Module):
    """MLP classifier over the answer list."""

    def __init__(self, in_dim, hidden, num_answers, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, num_answers))

    def forward(self, x):
        return self.net(x)


class VQAModel(nn.Module):
    """The full model.

    experts: which image views the model uses, a subset of ("global", "local").
             () gives the question-only baseline.
    middle:  optional module middle(H, z) -> (H, info) applied between projection and
             pooling. None means the experts never interact.

    forward(batch) returns (logits [B, num_answers], info). `info` holds the pooling
    attention per expert and anything the middle module reports (used by analysis.py).
    """

    def __init__(self, num_answers, experts=EXPERTS, middle=None, d=256,
                 image_dim=384, text_dim=768, hidden=512, dropout=0.1, head_dropout=0.3):
        super().__init__()
        self.experts = tuple(experts)
        self.q_proj = QuestionProjection(text_dim, d, dropout)
        self.proj = nn.ModuleDict({e: ExpertProjection(image_dim, d, dropout)
                                   for e in self.experts})
        self.pool = nn.ModuleDict({e: QuestionPooling(d) for e in self.experts})
        self.middle = middle
        self.head = AnswerHead(d * (len(self.experts) + 1), hidden, num_answers, head_dropout)

    @property
    def inputs(self):
        """Image views this model reads from a batch."""
        return self.experts

    def forward(self, batch):
        z = self.q_proj(batch["question"])
        H = {e: self.proj[e](batch[e]) for e in self.experts}

        info = {}
        if self.middle is not None:
            H, info = self.middle(H, z)

        pooled = []
        info["pool_attn"] = {}
        for e in self.experts:
            r, info["pool_attn"][e] = self.pool[e](H[e], z)
            pooled.append(r)
        logits = self.head(torch.cat(pooled + [z], dim=-1))
        return logits, info


# =============================================================================
# Middle modules
# =============================================================================

def per_expert_linear(d):
    """One d x d linear layer for each expert."""
    return nn.ModuleDict({e: nn.Linear(d, d) for e in EXPERTS})


def attend(q, k, v, keep_attn):
    """Single-head attention softmax(q k^T / sqrt(d)) v. Returns (output, weights or None).
    The weights are computed explicitly only when asked for (analysis); otherwise the
    faster built-in kernel is used."""
    if keep_attn:
        attn = (q @ k.transpose(1, 2) * q.shape[-1] ** -0.5).softmax(-1)
        return attn @ v, attn
    return F.scaled_dot_product_attention(q, k, v), None


class Communication(nn.Module):
    """Message passing between the global and local experts (Eq. 1) and its controls.

    Each round, both experts update at the same time from the previous states:
        H_i <- LayerNorm_i( H_i + M_{i<-j} W_O,i )
    The same weights are reused in every round.

    How the message M_{i<-j} is built depends on `mode`:
      "cross"   OURS. Question-conditioned cross-attention:
                Q = (H_i + z) W_Q,i,  K = H_j W_K,j,  V = H_j W_V,j,  M = softmax(Q K^T / sqrt d) V
      "cross_noq"  H3 control. Exactly Eq. 1 with the question removed from the queries:
                Q = H_i W_Q,i  (everything else identical to "cross"). Only the messages lose
                the question; pooling and the answer head still use z.
      "joint"   Same queries, but attend over BOTH experts' tokens [H_i; H_j]
                (joint-attention control).
      "uniform" Weaker question-independent control: no z AND no attention. The sender's tokens are
                averaged: p_j = mean_k H_j[k];  M = GELU(H_i W_Q,i + p_j W_K,j) W_V,j.
    All modes use the same matrices, so they have exactly the same parameter count.

    Switches used only by analysis.py:
      remove_messages = True  drops the message term: H_i <- LayerNorm_i(H_i)
      keep_attn = True        stores each round's attention maps in info["comm_attn"]
    """

    def __init__(self, d, rounds=1, mode="cross"):
        super().__init__()
        assert mode in ("cross", "cross_noq", "joint", "uniform")
        self.rounds = rounds
        self.mode = mode
        self.wq = per_expert_linear(d)      # used when the expert RECEIVES
        self.wk = per_expert_linear(d)      # used when the expert SENDS
        self.wv = per_expert_linear(d)      # used when the expert SENDS
        self.wo = per_expert_linear(d)      # used when the expert RECEIVES
        self.norm = nn.ModuleDict({e: nn.LayerNorm(d) for e in EXPERTS})
        self.remove_messages = False
        self.keep_attn = False

    def message(self, H, z, i, j):
        """Message from sender j to receiver i. Returns (M [B, n_i, d], attention or None)."""
        if self.mode == "uniform":
            pooled_sender = self.wk[j](H[j].mean(1, keepdim=True))           # [B, 1, d]
            return self.wv[j](F.gelu(self.wq[i](H[i]) + pooled_sender)), None

        if self.mode == "cross_noq":                                          # H3: no question
            return attend(self.wq[i](H[i]), self.wk[j](H[j]), self.wv[j](H[j]), self.keep_attn)

        queries = self.wq[i](H[i] + z.unsqueeze(1))                           # z added to every token
        if self.mode == "cross":
            keys, values = self.wk[j](H[j]), self.wv[j](H[j])
        else:  # "joint": the receiver's own tokens first, then the sender's
            keys = torch.cat([self.wk[i](H[i]), self.wk[j](H[j])], dim=1)
            values = torch.cat([self.wv[i](H[i]), self.wv[j](H[j])], dim=1)
        return attend(queries, keys, values, self.keep_attn)

    def forward(self, H, z):
        info = {"comm_attn": []}
        for _ in range(self.rounds):
            new_H, attn = {}, {}
            for i, j in PAIRS:
                if self.remove_messages:
                    new_H[i], attn[i] = self.norm[i](H[i]), None
                    continue
                m, attn[i] = self.message(H, z, i, j)
                new_H[i] = self.norm[i](H[i] + self.wo[i](m))
            H = new_H                       # both experts updated simultaneously
            if self.keep_attn:
                info["comm_attn"].append(attn)
        return H, info


class TokenRefine(nn.Module):
    """Parameter-matched control for H1: same extra capacity as Communication, but each
    expert only refines its OWN tokens (no exchange between experts).

        H_e <- LayerNorm_e( H_e + W2 GELU(W1 (H_e + z)) ),  hidden size 2d

    263,424 parameters per expert vs 263,680 for Communication (0.05% fewer).
    """

    def __init__(self, d, rounds=1):
        super().__init__()
        self.rounds = rounds
        self.mlp = nn.ModuleDict({e: nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(),
                                                   nn.Linear(2 * d, d))
                                  for e in EXPERTS})
        self.norm = nn.ModuleDict({e: nn.LayerNorm(d) for e in EXPERTS})

    def forward(self, H, z):
        for _ in range(self.rounds):
            H = {e: self.norm[e](h + self.mlp[e](h + z.unsqueeze(1))) for e, h in H.items()}
        return H, {}


# =============================================================================
# Model registry: name used on the command line -> how to build it
# =============================================================================

def cross_attention(d, rounds):
    return Communication(d, rounds, "cross")


def cross_attention_noq(d, rounds):
    return Communication(d, rounds, "cross_noq")


def joint_attention(d, rounds):
    return Communication(d, rounds, "joint")


def uniform_messages(d, rounds):
    return Communication(d, rounds, "uniform")


def token_refine(d, rounds):
    return TokenRefine(d, rounds)


# name -> (experts used, function that builds the middle module, or None)
MODELS = {
    "question_only":  ((),          None),              # baseline 1
    "global_only":    (("global",), None),              # baseline 2
    "local_only":     (("local",),  None),              # baseline 3
    "concat":         (EXPERTS,     None),              # baseline 4 (= 0 rounds)
    "concat_matched": (EXPERTS,     token_refine),      # H1 control (same params, no exchange)
    "comm_qindep":    (EXPERTS,     uniform_messages),  # weaker H3 control (no z, no attention)
    "comm_noq":       (EXPERTS,     cross_attention_noq),  # H3 control (Eq. 1 without z)
    "joint_attn":     (EXPERTS,     joint_attention),   # joint-attention control
    "comm":           (EXPERTS,     cross_attention),   # OURS
}
BASELINES = {name: experts for name, (experts, middle) in MODELS.items() if middle is None}
MODEL_NAMES = tuple(MODELS)


def build_model(name, num_answers, model_cfg, image_dim, text_dim):
    """Build model `name` from the "model" section of the config.
    model_cfg["rounds"] (default 1) sets the number of rounds; 0 means no middle module."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    experts, make_middle = MODELS[name]
    rounds = model_cfg.get("rounds", 1)
    # The middle module is created before the rest of the model. Keep this order: it fixes
    # how the random seed initializes the weights, so reruns give identical results.
    middle = make_middle(model_cfg["d"], rounds) if make_middle and rounds > 0 else None
    return VQAModel(num_answers, experts=experts, middle=middle, d=model_cfg["d"],
                    hidden=model_cfg["hidden"], dropout=model_cfg["dropout"],
                    head_dropout=model_cfg["head_dropout"], image_dim=image_dim,
                    text_dim=text_dim)


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
