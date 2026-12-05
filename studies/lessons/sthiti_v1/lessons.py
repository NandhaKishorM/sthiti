"""Lessons: what a learner knows, written into the model's own forward pass.

A lesson acts on the hidden state h at one layer, at the last token of each answer option:

    h  <-  h + g * tanh((lo_right(h) - lo_pick(h)) / 2) * sigmoid(lo_subject(h)) * d

- lo_right is a probe's log-odds that this option is the right answer, learned from questions with known answers;
- lo_pick is a second probe's log-odds that the model, as it now stands, will pick this option. Their difference is
  the part the model is missing: zero where the model already agrees with what is right, positive for a right option
  it would pass over, negative for a wrong option it would pick;
- lo_subject is a third probe's log-odds that the option belongs to the subject the lesson was learned on, so the
  lesson fades out on everything else;
- d is the lever: the direction in which the model's answer actually moves, measured as the gradient of the model's
  answer with respect to that state (the right option's gradient minus the mean of the wrong options'), averaged
  over questions. The direction that merely separates right from wrong options is nearly orthogonal to it and
  barely moves the answer;
- g is the strength, chosen by the check (see `sthiti_v1.run`).

Every probe is linear in h, so a lesson is a handful of dot products per option. Lessons are applied in the order
they were kept, each on the state left by the ones before it, and each is stored separately, so any one of them can
be listed, tested alone or removed.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class Lessons:
    """Every kept lesson, applied in order inside one layer.

    where="opt" applies them at the option states of the current batch (positions set by `Model.read`); "all" at
    every token. `upto` limits them to the first k, to reproduce an earlier model."""

    def __init__(self, model, layer: int, where: str = "opt"):
        self.items, self.where, self.pos, self.on, self.upto = [], where, None, True, None
        model.layer(layer).register_forward_hook(self._hook)

    @staticmethod
    def signal(it, x):
        lo = x @ it["w"] + it["c"]
        if "wp" in it:
            lo = lo - (x @ it["wp"] + it["cp"])
        s = torch.tanh(lo / 2)
        if "wf" in it:
            s = s * torch.sigmoid(x @ it["wf"] + it["cf"])
        return s

    def _hook(self, mod, inp, out):
        items = self.items[:self.upto] if self.upto is not None else self.items
        if not self.on or not items or (self.where == "opt" and self.pos is None):
            return out
        h = out[0] if isinstance(out, tuple) else out
        if self.where == "all":
            hf = h.float()
            for it in items:
                hf = hf + it["g"] * self.signal(it, hf)[..., None] * it["d"]
            h2 = hf.to(h.dtype)
        else:
            bi, pi = self.pos
            hs = h[bi, pi].float()
            for it in items:
                hs = hs + it["g"] * self.signal(it, hs)[:, None] * it["d"]
            h2 = h.clone()
            h2[bi, pi] = hs.to(h.dtype)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    def state(self):
        """The lessons as plain tensors, for saving with torch.save."""
        return [{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in it.items() if k != "d_np"} for it in self.items]


class Capture:
    """The layer's output after the lessons (registered after `Lessons`, so it sees their effect)."""

    def __init__(self, model, layer: int):
        self.on, self.h = False, None
        model.layer(layer).register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        if self.on:
            self.h = out[0] if isinstance(out, tuple) else out


def lever(model, rows, metas, y, lessons, layer: int, bs: int = 4) -> np.ndarray:
    """The direction the model's answer follows at `layer`, through the model as it now stands (lessons on).

    For each question: the gradient of log p(right letter | offered letters) with respect to the state after the
    right option, minus the mean gradient at the wrong options; averaged over the questions given."""
    box = {}

    def hook(mod, inp, out):
        t = (out[0] if isinstance(out, tuple) else out).detach().requires_grad_(True)
        box["t"] = t
        return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t

    handle = model.layer(layer).register_forward_hook(hook)
    total, n = None, 0
    try:
        for idx, ids, attn, bi, pi in model.batches(rows, metas, bs):
            lessons.pos = (bi, pi)
            with torch.enable_grad():
                logits = model.model(input_ids=ids, attention_mask=attn, logits_to_keep=1).logits.float()[:, -1]
                loss = 0.0
                for b, i in enumerate(idx):
                    codes = torch.tensor(model.codes(rows[i]), device=model.device)
                    loss = loss + F.log_softmax(logits[b, codes], -1)[int(y[i])]
                loss.backward()
            G = box["t"].grad
            T = ids.shape[1]
            for b, i in enumerate(idx):
                pad = T - len(metas[i][0])
                gi = G[b, torch.tensor([p + pad for p in metas[i][1]], device=model.device)].double()
                k = int(y[i])
                v = gi[k] - torch.cat([gi[:k], gi[k + 1:]]).mean(0)
                total = v if total is None else total + v
                n += 1
            box.clear()
    finally:
        handle.remove()
        lessons.pos = None
    return (total / max(n, 1)).float().cpu().numpy()
