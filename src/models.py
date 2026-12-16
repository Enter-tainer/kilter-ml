"""Set encoder for Kilter climb difficulty (v2: flag-configurable blocks).

Flags (all default off = plain pre-norm GELU transformer):
- qk_norm   : per-head RMS normalization on Q and K (stability)
- swiglu    : gated MLP (SiLU gate)
- emb_norm  : LayerNorm on concatenated token embedding before projection
- layerscale: learnable per-block residual gate init 1
- attnres   : block input = softmax-weighted mix of all previous block outputs
- shortconv : depthwise conv1d (k=3) over the token sequence before the encoder
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

ANGLE_VOCAB = 15   # 0,5,...,70
N_PLACEMENTS = 692
N_ROLES = 4
N_SETS = 2
N_BINS = 24        # grade ids 10..33


def rms_norm(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class Attention(nn.Module):
    def __init__(self, dim, heads, dropout=0.1, qk_norm=False):
        super().__init__()
        self.heads = heads; self.hd = dim // heads; self.dim = dim
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.dropout = dropout
        self.qk_norm = qk_norm

    def forward(self, x, attn_mask=None):
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.heads, self.hd).transpose(1, 2)
        k = k.view(B, L, self.heads, self.hd).transpose(1, 2)
        v = v.view(B, L, self.heads, self.hd).transpose(1, 2)
        if self.qk_norm:
            q = rms_norm(q); k = rms_norm(k)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.dropout if self.training else 0.0,
                                           is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        return self.out(y)


class Block(nn.Module):
    def __init__(self, dim, heads, ff_mult=4, dropout=0.1, qk_norm=False, swiglu=False,
                 layerscale=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, dropout, qk_norm)
        self.norm2 = nn.LayerNorm(dim)
        hidden = dim * ff_mult
        if swiglu:
            self.w12 = nn.Linear(dim, hidden * 2, bias=False)
            self.w3 = nn.Linear(hidden, dim, bias=False)
        else:
            self.fc1 = nn.Linear(dim, hidden)
            self.fc2 = nn.Linear(hidden, dim)
        self.swiglu = swiglu
        self.drop = nn.Dropout(dropout)
        self.layerscale = layerscale
        if layerscale:
            self.g1 = nn.Parameter(torch.ones(dim))
            self.g2 = nn.Parameter(torch.ones(dim))

    def mlp(self, x):
        if self.swiglu:
            a, b = self.w12(x).chunk(2, dim=-1)
            return self.w3(F.silu(a) * b)
        return self.fc2(F.gelu(self.fc1(x)))

    def forward(self, x, attn_mask=None):
        h = self.norm1(x)
        a = self.attn(h, attn_mask=attn_mask)
        if self.layerscale:
            x = x + self.drop(a) * self.g1
        else:
            x = x + self.drop(a)
        h = self.norm2(x)
        m = self.mlp(h)
        if self.layerscale:
            x = x + self.drop(m) * self.g2
        else:
            x = x + self.drop(m)
        return x


class SetEncoder(nn.Module):
    def __init__(self, dim=128, layers=4, heads=4, dropout=0.1, ff_mult=4,
                 placement_dropout=0.0, use_ids=True, pool='cls_mean',
                 qk_norm=False, swiglu=False, emb_norm=False, layerscale=False,
                 attnres=False, shortconv=False, angle_film=False, use_mask_flag=False,
                 nll=False, use_grade_cond=False, n_placements=N_PLACEMENTS, n_sets=N_SETS,
                 angle_linear=False, vision_table=None, sample_pid_dropout=0.0, cfeat_dim=6,
                 vis_proj_dim=32, hold_table=None, hold_film=False, vis_feat_dropout=0.0,
                 vis_mlp=False):
        super().__init__()
        self.cfg = dict(dim=dim, layers=layers, heads=heads, dropout=dropout, ff_mult=ff_mult,
                        placement_dropout=placement_dropout, use_ids=use_ids, pool=pool,
                        qk_norm=qk_norm, swiglu=swiglu, emb_norm=emb_norm, layerscale=layerscale,
                        attnres=attnres, shortconv=shortconv, angle_film=angle_film,
                        use_mask_flag=use_mask_flag, nll=nll, use_grade_cond=use_grade_cond,
                        use_vision=vision_table is not None)
        self.use_grade_cond = use_grade_cond
        self.angle_linear = angle_linear
        self.use_ids = use_ids
        self.use_vision = vision_table is not None
        self.vis_proj_dim = vis_proj_dim
        self.vis_mlp = vis_mlp
        self.vis_dropout = nn.Dropout(vis_feat_dropout)
        self.hold_dim = int(hold_table.shape[1]) if hold_table is not None else 0
        self.hold_film_flag = bool(hold_film)
        self.sample_pid_dropout = sample_pid_dropout
        if self.use_vision:
            self.register_buffer('vis_table', vision_table.float())
            if vis_mlp:
                hid = 64
                self.vis_fc1 = nn.Linear(int(vision_table.shape[1]), hid)
                self.vis_norm = nn.LayerNorm(hid)
                self.vis_fc2 = nn.Linear(hid, vis_proj_dim)
                self.vis_adapter_drop = nn.Dropout(dropout)
            else:
                self.vis_proj = nn.Linear(int(vision_table.shape[1]), vis_proj_dim)
        if self.hold_dim > 0:
            self.register_buffer('hold_table', hold_table.float())
            if self.hold_film_flag:
                self.hold_film = nn.Sequential(nn.Linear(self.hold_dim, 32), nn.GELU(),
                                               nn.Linear(32, dim * 2))
                nn.init.zeros_(self.hold_film[2].weight); nn.init.zeros_(self.hold_film[2].bias)
            else:
                self.hold_proj = nn.Linear(self.hold_dim, dim)
        self.nll = nll
        self.placement_dropout = placement_dropout
        self.pool = pool
        self.attnres = attnres
        self.angle_film = angle_film
        self.use_mask_flag = use_mask_flag

        self.role_emb = nn.Embedding(N_ROLES, 16)
        self.set_emb = nn.Embedding(n_sets, 8)
        self.pid_emb = nn.Embedding(n_placements, 32) if use_ids else None
        tok_in = (6 + 16 + 8 + (32 if use_ids else 0) + (1 if use_mask_flag else 0)
                  + (self.vis_proj_dim if self.use_vision else 0))
        self.emb_norm = nn.LayerNorm(tok_in) if emb_norm else None
        self.tok_proj = nn.Linear(tok_in, dim)

        self.angle_emb = nn.Embedding(ANGLE_VOCAB, 32)
        if angle_film:
            self.angle_film_mlp = nn.Linear(32, dim * 2)
            nn.init.zeros_(self.angle_film_mlp.weight); nn.init.zeros_(self.angle_film_mlp.bias)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.cls, std=0.02)
        self.grade_emb = nn.Embedding(25, 32) if use_grade_cond else None   # bins 0..23 + 24=unknown
        self.cfeat_dim = cfeat_dim
        self.glob_proj = nn.Linear(cfeat_dim + 32 + 1 + (32 if use_grade_cond else 0), dim)

        self.shortconv = shortconv
        if shortconv:
            self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)

        self.blocks = nn.ModuleList([
            Block(dim, heads, ff_mult=ff_mult, dropout=dropout, qk_norm=qk_norm,
                  swiglu=swiglu, layerscale=layerscale) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        if attnres:
            self.ar_w = nn.ParameterList([nn.Parameter(torch.zeros(i + 1)) for i in range(layers)])

        pooled_dim = 2 * dim if pool == 'cls_mean' else dim
        self.head = nn.Sequential(
            nn.LayerNorm(pooled_dim), nn.Linear(pooled_dim, dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim, dim // 2), nn.GELU())
        self.reg = nn.Linear(dim // 2, 2 if (nll or angle_linear) else 1)
        self.cls_head = nn.Linear(dim // 2, N_BINS)

    def encode(self, tf, ids, cfeat, aidx, ascal, mask, masked=None, grade_idx=None):
        parts = [tf, self.role_emb(ids[..., 1]), self.set_emb(ids[..., 2])]
        if self.use_ids:
            pe = self.pid_emb(ids[..., 0])
            if self.training and self.sample_pid_dropout > 0:
                kk = (torch.rand(pe.shape[0], 1, 1, device=pe.device) > self.sample_pid_dropout).to(pe.dtype)
                pe = pe * kk
            if self.training and self.placement_dropout > 0:
                keep = (torch.rand(pe.shape[0], pe.shape[1], 1, device=pe.device)
                        > self.placement_dropout).to(pe.dtype)
                pe = pe * keep
            parts.append(pe)
        if self.use_mask_flag:
            if masked is None:
                masked = torch.zeros(ids.shape[0], ids.shape[1], dtype=torch.bool, device=ids.device)
            parts.append(masked.unsqueeze(-1).to(tf.dtype))
        if self.use_vision:
            vv = self.vis_table[ids[..., 0]]
            if self.vis_mlp:
                vv = self.vis_fc2(self.vis_adapter_drop(F.silu(self.vis_norm(self.vis_fc1(vv)))))
            else:
                vv = self.vis_proj(vv)
            parts.append(self.vis_dropout(vv))
        # hold features are added after tok_proj (separate residual) so emb_norm is not diluted
        e = torch.cat(parts, dim=-1)
        if masked is not None:
            e = e * (~masked).unsqueeze(-1).to(e.dtype)
        if self.emb_norm is not None:
            e = self.emb_norm(e)
        x = self.tok_proj(e)
        if self.hold_dim > 0:
            hfx = self.hold_table[ids[..., 0]].to(x.dtype)
            if self.hold_film_flag:
                gb = self.hold_film(hfx)
                gam, bet = gb.chunk(2, dim=-1)
                x = x * (1 + gam) + bet
            else:
                x = x + self.hold_proj(hfx)
        ae = self.angle_emb(aidx)
        if self.angle_film:
            gb = self.angle_film_mlp(ae).unsqueeze(1)
            gam, bet = gb.chunk(2, dim=-1)
            x = x * (1 + gam) + bet
        g_in = [cfeat, ae, ascal.unsqueeze(-1)]
        if self.use_grade_cond:
            if grade_idx is None:
                grade_idx = torch.full((ids.shape[0],), 24, dtype=torch.long, device=ids.device)
            g_in.append(self.grade_emb(grade_idx))
        g = self.glob_proj(torch.cat(g_in, dim=-1))
        cls = self.cls.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, g.unsqueeze(1), x], dim=1)
        pad = torch.cat([torch.zeros(x.shape[0], 2, dtype=torch.bool, device=x.device), mask], dim=1)
        attn_mask = (~pad)[:, None, None, :]  # SDPA bool mask: True = attend
        if self.shortconv:
            y = self.conv(x.transpose(1, 2)).transpose(1, 2)
            x = x + y
        if self.attnres:
            outs = [x]
            cur = x
            for i, blk in enumerate(self.blocks):
                w = torch.softmax(self.ar_w[i], dim=0)
                h_in = sum(w[j] * outs[j] for j in range(i + 1))
                cur = blk(h_in, attn_mask=attn_mask)
                outs.append(cur)
            h = cur
        else:
            h = x
            for blk in self.blocks:
                h = blk(h, attn_mask=attn_mask)
        h = self.norm(h)
        return h, pad

    def forward(self, tf, ids, cfeat, aidx, ascal, mask, grade_idx=None):
        h, pad = self.encode(tf, ids, cfeat, aidx, ascal, mask, grade_idx=grade_idx)
        if self.pool in ('cls_mean', 'mean'):
            valid = (~pad[:, 2:]).unsqueeze(-1).to(h.dtype)
            mean = (h[:, 2:] * valid).sum(1) / valid.sum(1).clamp(min=1)
            p = torch.cat([h[:, 0], mean], dim=-1) if self.pool == 'cls_mean' else mean
        else:
            p = h[:, 0]
        z = self.head(p)
        out = self.reg(z)
        if self.angle_linear:
            pred = out[:, 0] + out[:, 1] * ((ascal * 90.0 - 40.0) / 10.0)
            return pred, torch.zeros(out.shape[0], device=out.device), self.cls_head(z)
        if self.nll:
            return out[:, 0], out[:, 1], self.cls_head(z)
        return out.squeeze(-1), torch.zeros(out.shape[0], device=out.device), self.cls_head(z)
