"""Train/evaluate the set encoder on Kilter difficulty prediction."""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import KilterDataset, FastKilterDataset
from models import SetEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results' / 'runs.csv'

# grade id (10..33) -> V grade int (vector of length 40)
def build_grade_to_v():
    import pandas as pd
    g = pd.read_csv(OUT / 'difficulty_grades.csv')
    g['v'] = g['v_grade'].str.extract(r'V(\d+)')[0].astype(int).fillna(0)
    mp = np.zeros(40, dtype=np.int64)
    for _, r in g.iterrows():
        if r['difficulty'] < 40:
            mp[int(r['difficulty'])] = int(r['v'])
    return mp

GRADE_TO_V = build_grade_to_v()


def metrics(pred, y, v_true):
    pid = np.clip(np.rint(pred), 10, 33).astype(int)
    tid = np.clip(np.rint(y), 10, 33).astype(int)
    pv = GRADE_TO_V[pid]; tv = GRADE_TO_V[tid]
    return dict(
        mae=float(np.abs(pred - y).mean()),
        within1_id=float(np.mean(np.abs(pid - tid) <= 1)),
        exact_v=float(np.mean(pv == tv)),
        within1_v=float(np.mean(np.abs(pv - tv) <= 1)),
    )


def make_interval_tables(samples_path, climbs_path, grades_db, n_angles=15):
    """Per (climb_idx, angle_idx) soft-target interval [grade_low+1, grade_high+1] on the local grade scale."""
    import sqlite3
    import pandas as pd
    s = pd.read_parquet(samples_path); c = pd.read_parquet(climbs_path)
    if 'climb_uuid' not in s.columns:
        s = s.merge(c[['climb_idx', 'uuid']].rename(columns={'uuid': 'climb_uuid'}), on='climb_idx', how='left')
    con = sqlite3.connect(grades_db)
    g = pd.read_sql_query('select climb_uuid, angle as g_angle, grade_low, grade_high from board_climb_grades', con)
    con.close()
    m = s[['climb_idx', 'climb_uuid']].merge(g, on='climb_uuid', how='inner')
    m = m[m.g_angle.between(0, 70) & (m.g_angle % 5 == 0)]
    n = int(max(s.climb_idx.max(), c.climb_idx.max() if 'climb_idx' in c else 0)) + 1
    lo = np.zeros((n, n_angles), dtype=np.float32); hi = np.zeros_like(lo)
    ci = m.climb_idx.to_numpy(); ai = (m.g_angle.to_numpy() // 5).astype(int)
    lo[ci, ai] = (m.grade_low.to_numpy() + 1).astype(np.float32)
    hi[ci, ai] = (m.grade_high.to_numpy() + 1).astype(np.float32)
    return torch.from_numpy(lo), torch.from_numpy(hi), float((hi > 0).mean())


def interval_ce(logits, lo, hi, valid, s=0.8):
    centers = torch.arange(10, 34, dtype=logits.dtype, device=logits.device)
    d = torch.relu(lo[:, None] - centers[None, :]) + torch.relu(centers[None, :] - hi[:, None])
    q = torch.softmax(-(d * d) / (2 * s * s), dim=-1)
    return -(q * F.log_softmax(logits, dim=-1)).sum(-1), valid


def grade_ce(logits, y, grade, sigma=0.0):
    """Cross-entropy against hard grade bin (sigma=0) or a Gaussian-softened distribution (KL up to H(q))."""
    if sigma and sigma > 0:
        centers = torch.arange(10, 34, dtype=logits.dtype, device=logits.device)
        q = torch.softmax(-(centers.unsqueeze(0) - y.unsqueeze(1)).pow(2) / (2 * sigma * sigma), dim=-1)
        return -(q * F.log_softmax(logits, dim=-1)).sum(-1).mean()
    return F.cross_entropy(logits, grade)


@torch.no_grad()
def evaluate(model, loader, device, ce_w, nll=False, ce_sigma=0.0):
    model.eval()
    ps, ys, vs, losses, angs, scs = [], [], [], [], [], []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        pred, logb, logits = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
        if nll:
            lb = logb.clamp(-5, 3)
            l_loss = lb + (b['y'] - pred).abs() * torch.exp(-lb)
            loss = (l_loss * b['w']).mean()
        else:
            loss = (F.smooth_l1_loss(pred, b['y'], reduction='none', beta=1.0) * b['w']).mean()
        loss = loss + ce_w * grade_ce(logits, b['y'], b['grade'], ce_sigma)
        losses.append(float(loss) * len(pred))
        ps.append(pred.cpu().numpy()); ys.append(b['y'].cpu().numpy()); vs.append(b['v'].cpu().numpy())
        angs.append(b['angle'].cpu().numpy()); scs.append(torch.exp(logb.clamp(-5, 3)).cpu().numpy())
    p = np.concatenate(ps); y = np.concatenate(ys); v = np.concatenate(vs); ang = np.concatenate(angs)
    sc = np.concatenate(scs)
    m = metrics(p, y, v)
    m['loss'] = float(np.sum(losses) / len(p))
    m['scale_mean'] = float(sc.mean())
    pa = {}
    for a in np.unique(ang):
        sel = ang == a
        pa[int(a)] = [int(sel.sum()), round(float(np.abs(p[sel] - y[sel]).mean()), 3)]
    m['per_angle'] = pa
    return m


@torch.no_grad()
def collect(model, loader, device):
    model.eval()
    P, Y, CI, A = [], [], [], []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        p, _, _ = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
        P.append(p.cpu().numpy()); Y.append(b['y'].cpu().numpy())
        CI.append(b['climb_idx'].cpu().numpy()); A.append(b['angle'].cpu().numpy())
    return dict(pred=np.concatenate(P), y=np.concatenate(Y),
                climb_idx=np.concatenate(CI), angle=np.concatenate(A))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dim', type=int, default=128)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--ff-mult', type=int, default=4)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--pid-dropout', type=float, default=0.0)
    ap.add_argument('--no-ids', action='store_true')
    ap.add_argument('--pool', type=str, default='cls_mean')
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--warmup', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ce-weight', type=float, default=0.3)
    ap.add_argument('--min-asc', type=int, default=5)
    ap.add_argument('--weighting', type=str, default='sqrtlog', choices=['none', 'sqrtlog', 'log'])
    ap.add_argument('--qk-norm', action='store_true')
    ap.add_argument('--swiglu', action='store_true')
    ap.add_argument('--emb-norm', action='store_true')
    ap.add_argument('--layerscale', action='store_true')
    ap.add_argument('--attnres', action='store_true')
    ap.add_argument('--shortconv', action='store_true')
    ap.add_argument('--angle-film', action='store_true')
    ap.add_argument('--exclude-ood', action='store_true')
    ap.add_argument('--test-ood', action='store_true')
    ap.add_argument('--pretrained', type=str, default='')
    ap.add_argument('--freeze-encoder', action='store_true')
    ap.add_argument('--coord-mode', type=str, default='abs', choices=['abs', 'rel', 'world3d'])
    ap.add_argument('--role-mode', type=str, default='full', choices=['full', 'no_roles', 'no_foot_role', 'no_startfinish', 'heuristic'])
    ap.add_argument('--mirror-aug', type=float, default=0.0, help='prob of left-right mirror augmentation (needs mirror_perm.npy in data-dir)')
    ap.add_argument('--role-dropout', type=float, default=0.0, help='prob of replacing roles with ordinary-wall heuristic semantics during training')
    ap.add_argument('--train-angle', type=int, default=-1)
    ap.add_argument('--exclude-angle', type=int, default=-1, help='hold out this angle from train/val')
    ap.add_argument('--test-angle', type=int, default=-1, help='evaluate test only on this angle')
    ap.add_argument('--angle-param', type=str, default='std', choices=['std', 'linear'], help='linear: pred = base + slope*(angle-40)/10')
    ap.add_argument('--nll', action='store_true', help='heteroscedastic Laplace NLL regression head')
    ap.add_argument('--ce-target-sigma', type=float, default=0.0,
                    help='>0: KL to Gaussian-soft grade-bin target (sigma in grade-id units); 0: hard CE')
    ap.add_argument('--interval-loss', action='store_true', help='aux grade loss = KL to soft target over Boardsesh grade_low..grade_high interval')
    ap.add_argument('--interval-grades', type=str, default=str(ROOT / 'data/new_kilter1_grades.db'))
    ap.add_argument('--data-dir', type=str, default='')
    ap.add_argument('--fast', action='store_true', help='CSR token cache dataset + vectorised collate (abs/full only, no frac-train)')
    ap.add_argument('--frac-train', type=float, default=1.0)
    ap.add_argument('--asc-feat', action='store_true', help='append log1p(ascensionist_count)/5 as a 7th per-sample cfeat')
    ap.add_argument('--save-preds', type=str, default='')
    ap.add_argument('--save-model', type=str, default='')
    ap.add_argument('--eval-train', action='store_true')
    ap.add_argument('--tag', type=str, default='')
    ap.add_argument('--allow-tf32', action='store_true')
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda' and not args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True  # speed; fine for this scale

    tmode = 'exclude' if args.exclude_ood else 'all'
    t_ang = [args.train_angle] if args.train_angle >= 0 else None
    ddir = args.data_dir or None
    lo_tab = hi_tab = None
    if args.interval_loss:
        tp = (Path(ddir) if ddir else OUT) / 'samples.parquet'
        cp = (Path(ddir) if ddir else OUT) / 'climbs.parquet'
        lo_tab, hi_tab, cover = make_interval_tables(tp, cp, args.interval_grades)
        print(f'interval tables {tuple(lo_tab.shape)} coverage {cover:.3f}', flush=True)
    use_fast = (args.fast and args.role_mode == 'full' and args.coord_mode == 'abs'
                and args.frac_train >= 1.0 and args.mirror_aug == 0 and args.role_dropout == 0)
    DSC = FastKilterDataset if use_fast else KilterDataset

    def _dl(ds, bs, shuffle=False):
        if use_fast:
            return FastKilterDataset.make_loader(ds, batch_size=bs, shuffle=shuffle)
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, collate_fn=DSC.collate)

    ex_ang = [args.exclude_angle] if args.exclude_angle >= 0 else None
    te_ang = [args.test_angle] if args.test_angle >= 0 else None
    tr = DSC('train', args.min_asc, args.weighting, ood_mode=tmode,
             coord_mode=args.coord_mode, angles=t_ang, data_dir=ddir, role_mode=args.role_mode,
             mirror_aug=args.mirror_aug, role_dropout=args.role_dropout, angles_exclude=ex_ang,
             asc_feat=args.asc_feat)
    va = DSC('val', args.min_asc, args.weighting, ood_mode=tmode,
             coord_mode=args.coord_mode, angles=t_ang, data_dir=ddir, role_mode=args.role_mode,
             angles_exclude=ex_ang, asc_feat=args.asc_feat)
    te = DSC('test', args.min_asc, args.weighting,
             ood_mode='only' if args.test_ood else tmode,
             coord_mode=args.coord_mode, angles=te_ang, data_dir=ddir, role_mode=args.role_mode,
             asc_feat=args.asc_feat)
    if args.frac_train < 1.0:
        rng_ = np.random.default_rng(args.seed)
        idx_ = rng_.choice(len(tr), size=max(256, int(len(tr) * args.frac_train)), replace=False)
        tr = torch.utils.data.Subset(tr, idx_.tolist())
    dl_tr = _dl(tr, args.batch, True)
    dl_va = _dl(va, 512)
    dl_te = _dl(te, 512)

    pre_cfg = {}
    if args.pretrained:
        ck = torch.load(args.pretrained, map_location='cpu')
        if isinstance(ck, dict) and 'cfg' in ck:
            pre_cfg = ck['cfg']
    model = SetEncoder(dim=args.dim, layers=args.layers, heads=args.heads, dropout=args.dropout,
                       ff_mult=args.ff_mult, placement_dropout=args.pid_dropout,
                       use_ids=not args.no_ids, pool=args.pool, qk_norm=args.qk_norm,
                       swiglu=args.swiglu, emb_norm=args.emb_norm, layerscale=args.layerscale,
                       attnres=args.attnres, shortconv=args.shortconv,
                       angle_film=args.angle_film,
                       use_mask_flag=bool(args.pretrained), nll=args.nll,
                       use_grade_cond=bool(pre_cfg.get('use_grade_cond', False)),
                       angle_linear=(args.angle_param == 'linear'),
                       cfeat_dim=7 if args.asc_feat else 6).to(device)
    if args.pretrained:
        sd = ck['enc'] if isinstance(ck, dict) and 'enc' in ck else ck
        cur = model.state_dict()
        # keep only architecture-matched params; always re-init the task heads (they were untrained in MLM)
        keep = {}
        for k, v in sd.items():
            if k not in cur or (k.startswith('head.') or k.startswith('reg.') or k.startswith('cls_head.')):
                continue
            if cur[k].shape == v.shape:
                keep[k] = v
            elif (k == 'glob_proj.weight' and cur[k].shape[0] == v.shape[0]
                  and cur[k].shape[1] == v.shape[1] + 1):
                # cfeat gained a column: old layout [cfeat(6), angle(32), ascal(1)] -> [cfeat(7), angle(32), ascal(1)]
                w = torch.zeros_like(cur[k])
                w[:, :6] = v[:, :6]; w[:, 7:] = v[:, 6:]
                keep[k] = w
        sd = keep
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f'pretrained loaded: matched={len(sd)} missing={len(missing)} unexpected={len(unexpected)}', flush=True)
    if args.freeze_encoder:
        for n_, p_ in model.named_parameters():
            if not (n_.startswith('reg') or n_.startswith('cls_head') or n_.startswith('head')):
                p_.requires_grad = False
        print('encoder frozen; trainable params:', sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = args.epochs * len(dl_tr)
    warm = int(args.warmup * total_steps)

    def lr_at(step):
        if step < warm:
            return step / max(1, warm)
        t = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + np.cos(np.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    best = -1e9; best_state = None; best_val = None; t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        for b in dl_tr:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            pred, logb, logits = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
            if args.nll:
                lb = logb.clamp(-5, 3)
                l_reg = lb + (b['y'] - pred).abs() * torch.exp(-lb)
                loss = (l_reg * b['w']).mean()
            else:
                loss = (F.smooth_l1_loss(pred, b['y'], reduction='none', beta=1.0) * b['w']).mean()
            if args.interval_loss:
                lo = lo_tab[cpu_climb := b['climb_idx'].cpu(), b['aidx'].cpu()].to(device)
                hi = hi_tab[b['climb_idx'].cpu(), b['aidx'].cpu()].to(device)
                ce_int, valid = interval_ce(logits, lo, hi, (hi > 0).float())
                n_valid = valid.sum().clamp(min=1)
                loss = loss + args.ce_weight * ((ce_int * valid).sum() / n_valid)
            else:
                loss = loss + args.ce_weight * grade_ce(logits, b['y'], b['grade'], args.ce_target_sigma)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        vm = evaluate(model, dl_va, device, args.ce_weight, args.nll, args.ce_target_sigma)
        score = -vm['mae']
        if score > best:
            best = score; best_val = vm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[{args.tag or 'run'} s{args.seed} d{args.dim} L{args.layers}] ep{ep:02d} "
              f"val mae {vm['mae']:.3f} ±1V {vm['within1_v']:.3f} loss {vm['loss']:.3f} "
              f"lr {sched.get_last_lr()[0]:.2e} ({time.time()-t0:.0f}s)", flush=True)

    model.load_state_dict(best_state)
    tm = evaluate(model, dl_te, device, args.ce_weight, args.nll, args.ce_target_sigma)
    sec = time.time() - t0
    print(f"[{args.tag or 'run'} s{args.seed}] BEST val mae {best_val['mae']:.4f} "
          f"±1V {best_val['within1_v']:.4f} | TEST mae {tm['mae']:.4f} "
          f"±1id {tm['within1_id']:.4f} exactV {tm['exact_v']:.4f} ±1V {tm['within1_v']:.4f} | "
          f"params {n_params/1e6:.2f}M {sec:.0f}s", flush=True)
    print('  test per-angle:', {k: v for k, v in tm['per_angle'].items()}, flush=True)
    if args.save_model:
        torch.save(best_state, args.save_model)
        print('saved model', args.save_model, flush=True)
    if args.save_preds:
        dl_tr_ev = _dl(tr, 512)
        out = {}
        for nm, dl_ in [('train', dl_tr_ev), ('val', dl_va), ('test', dl_te)]:
            c = collect(model, dl_, device)
            for k, v in c.items():
                out[f'{nm}_{k}'] = v
        np.savez(args.save_preds, **out)
        print('saved preds', args.save_preds, flush=True)
    if args.eval_train:
        trm = evaluate(model, _dl(tr, 512), device, args.ce_weight, args.nll,
                       args.ce_target_sigma)
        print(f"  train-eval mae {trm['mae']:.4f} ±1V {trm['within1_v']:.4f} exactV {trm['exact_v']:.4f}", flush=True)

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    row = dict(tag=args.tag, seed=args.seed, dim=args.dim, layers=args.layers, heads=args.heads,
               ff_mult=args.ff_mult, dropout=args.dropout, pid_dropout=args.pid_dropout,
               use_ids=int(not args.no_ids), pool=args.pool, batch=args.batch, lr=args.lr,
               wd=args.wd, epochs=args.epochs, ce_weight=args.ce_weight, min_asc=args.min_asc,
               weighting=args.weighting, qk_norm=int(args.qk_norm), swiglu=int(args.swiglu),
               emb_norm=int(args.emb_norm), layerscale=int(args.layerscale),
               attnres=int(args.attnres), shortconv=int(args.shortconv),
               angle_film=int(args.angle_film),
               pretrained=int(bool(args.pretrained)), freeze_encoder=int(args.freeze_encoder),
               coord_mode=args.coord_mode, train_angle=args.train_angle, nll=int(args.nll),
               test_scale_mean=tm.get('scale_mean'),
               exclude_ood=int(args.exclude_ood), test_ood=int(args.test_ood),
               params=n_params, val_mae=best_val['mae'], val_within1_v=best_val['within1_v'],
               test_mae=tm['mae'], test_within1_id=tm['within1_id'], test_exact_v=tm['exact_v'],
               test_within1_v=tm['within1_v'], sec=round(sec, 1))
    jdir = RESULTS.parent / 'json'
    jdir.mkdir(exist_ok=True)
    (jdir / f"{args.tag or 'run'}_s{args.seed}_{int(time.time())}.json").write_text(json.dumps(row, indent=1))
    import pandas as pd
    df = pd.DataFrame([row])
    df.to_csv(RESULTS, mode='a', header=not RESULTS.exists(), index=False)
    print('saved', RESULTS)


if __name__ == '__main__':
    main()
