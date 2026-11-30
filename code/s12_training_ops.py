"""S12 training operations."""
import copy
import io
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import torch.utils.checkpoint
from PIL import Image, ImageFile
from torch.utils.data import Dataset
ImageFile.LOAD_TRUNCATED_IMAGES = True

class TrainDS(Dataset):

    def __init__(self, paths, labels, tf, degrade_p, res, sw=None):
        self.p, self.y, self.tf = (paths, labels, tf)
        self.degrade_p, self.res = (degrade_p, res)
        self.sw = np.ones(len(paths), np.float32) if sw is None else sw

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        try:
            with Image.open(self.p[i]) as im:
                im = im.convert('RGB')
                if self.degrade_p > 0 and random.random() < self.degrade_p:
                    ls = random.choice([440, 470, 500, 500, 530])
                    q = random.choice([65, 70, 75, 75, 80, 85])
                    w, h = im.size
                    s = ls / max(w, h)
                    if s < 1.0:
                        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
                    buf = io.BytesIO()
                    im.save(buf, 'JPEG', quality=q)
                    buf.seek(0)
                    im = Image.open(buf).convert('RGB')
                return (self.tf(im), int(self.y[i]), float(self.sw[i]))
        except Exception:
            return (torch.zeros(3, self.res, self.res), int(self.y[i]), float(self.sw[i]))

class EvalDS(Dataset):

    def __init__(self, paths, tf, res):
        self.p, self.tf, self.res = (paths, tf, res)

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        try:
            with Image.open(self.p[i]) as im:
                return (self.tf(im.convert('RGB')), i)
        except Exception:
            return (torch.zeros(3, self.res, self.res), i)

def soft_ce(logits, target, sw=None):
    per = -(target * Fn.log_softmax(logits, dim=1)).sum(1)
    if sw is None:
        return per.mean()
    return (per * sw).sum() / sw.sum().clamp_min(1e-08)

def layer_id_of(name, n_blocks):
    if name.startswith(('conv1', 'class_embedding', 'positional_embedding', 'ln_pre')):
        return 0
    if name.startswith('transformer.resblocks.'):
        return int(name.split('.')[2]) + 1
    return n_blocks + 1

def build_param_groups(visual, base_lr, decay, wd):
    n = len(visual.transformer.resblocks)
    top = n + 1
    groups, info = ({}, {})
    for nm, p_ in visual.named_parameters():
        if not p_.requires_grad:
            continue
        lid = layer_id_of(nm, n)
        lr = base_lr * decay ** (top - lid)
        key = (lid, p_.ndim > 1)
        groups.setdefault(key, []).append(p_)
        info[lid] = lr
    out = [{'params': ps, 'lr': base_lr * decay ** (top - lid), 'weight_decay': wd if is_w else 0.0} for (lid, is_w), ps in sorted(groups.items())]
    return (out, info)

class DropPath(nn.Module):

    def __init__(self, p=0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x):
        if self.p <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        shape = [1] * x.ndim
        shape[1] = x.shape[1]
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep

def _dp_block_forward(self, x):
    x = x + self._dp_attn(self.attention(self.ln_1(x)))
    x = x + self._dp_mlp(self.mlp(self.ln_2(x)))
    return x

def apply_drop_path(visual, p):
    import types
    blocks = visual.transformer.resblocks
    n = len(blocks)
    rates = []
    for i, blk in enumerate(blocks):
        dp = p * i / max(n - 1, 1)
        blk._dp_attn = DropPath(dp)
        blk._dp_mlp = DropPath(dp)
        blk.forward = types.MethodType(_dp_block_forward, blk)
        rates.append(dp)
    return rates

def _ckpt_transformer_forward(self, x):
    if self.training and torch.is_grad_enabled():
        for blk in self.resblocks:
            x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
        return x
    return self.resblocks(x)

def apply_grad_ckpt(visual):
    import types
    visual.transformer.forward = types.MethodType(_ckpt_transformer_forward, visual.transformer)

class EMA:

    def __init__(self, module, decay):
        self.decay = decay
        self.shadow = copy.deepcopy(module).eval()
        for p_ in self.shadow.parameters():
            p_.requires_grad_(False)

    @torch.no_grad()
    def update(self, module):
        d = self.decay
        for s, m in zip(self.shadow.state_dict().values(), module.state_dict().values()):
            if s.dtype.is_floating_point:
                s.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                s.copy_(m)

def _resize_pos_embed(old, g_new):
    width = old.shape[1]
    g_old = int(math.sqrt(old.shape[0] - 1))
    if g_old == g_new:
        return old
    cls_pe, grid = (old[:1].float(), old[1:].float())
    grid = grid.reshape(g_old, g_old, width).permute(2, 0, 1).unsqueeze(0)
    grid = Fn.interpolate(grid, size=(g_new, g_new), mode='bicubic', align_corners=False)
    grid = grid.squeeze(0).permute(1, 2, 0).reshape(g_new * g_new, width)
    return torch.cat([cls_pe, grid], 0).to(old.dtype)

def interpolate_pos_embed(model, new_res):
    v = model.visual
    old = v.positional_embedding.data
    width = old.shape[1]
    g_old = int(math.sqrt(old.shape[0] - 1))
    g_new = new_res // 32
    if g_new == g_old:
        return (g_old, g_new)
    v.positional_embedding = nn.Parameter(_resize_pos_embed(old, g_new))
    v.input_resolution = new_res
    return (g_old, g_new)

def advance_batch_rng(x):
    """Advance the fixed S12 batch random streams without changing the inputs."""
    if np.random.rand() > 0.7:
        return
    torch.randperm(x.size(0), device=x.device)
    np.random.rand()
