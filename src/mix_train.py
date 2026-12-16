"""Joint multi-board training: Kilter v2 + Tension (+ MoonBoard 2016), board-conditioned embeddings.

Boards get disjoint hold-id embedding ranges (offset pid) and offset set ids (so the set embedding acts as
an implicit board token). Optional --mirror-aug applies to boards that have mirror_perm.npy (Tension).
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset, WeightedRandomSampler
from dataset import KilterDataset
from models import SetEncoder
from train import metrics, grade_ce

ROOT = Path(__file__).resolve().parents[1]


class BoardDataset(Dataset):
    """Wrap a KilterDataset, offsetting placement/set ids so boards get disjoint embeddings."""
    def __init__(self, base, pid_offset=0, set_offset=0, weight_scale=1.0, mirror_aug=0.0, data_dir='', y_shift=0.0):
        self.base = base; self.po = pid_offset; self.so = set_offset
        self.ws = weight_scale; self.mirror_aug = mirror_aug; self.y_shift = y_shift
        self.perm = None; self.cx = 0.0
        mp = Path(data_dir) / 'mirror_perm.npy' if data_dir and mirror_aug > 0 else None
        if mp is not None and mp.exists():
            self.perm = torch.from_numpy(np.load(mp).astype(np.int64))
            meta = json.loads((Path(data_dir) / 'mirror_meta.json').read_text())
            self.cx = float(meta['cx_inch']) * 0.0254 / 4.0
    def __len__(self):
        return len(self.base)
    def __getitem__(self, i):
        b = self.base[i]
        tf, ids, cf, aidx, ascal, y, grade, w, v, ang, ci = b[:11]
        tf = tf.clone(); ids = ids.clone()
        if self.perm is not None and np.random.rand() < self.mirror_aug:
            tf[:, 0] = self.cx - tf[:, 0]
            ids[:, 0] = self.perm[ids[:, 0]]
        ids[:, 0] += self.po; ids[:, 2] += self.so
        if self.ws != 1.0:
            w = w * self.ws
        if self.y_shift != 0.0:
            y = y - self.y_shift
        return (tf, ids, cf, aidx, ascal, y, grade, w, v, ang, ci)


@torch.no_grad()
def evaluate(model, loader, device, ce_w):
    model.eval(); ps, ys, vs = [], [], []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        p, _, _ = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
        ps.append(p.cpu().numpy()); ys.append(b['y'].cpu().numpy()); vs.append(b['v'].cpu().numpy())
    return metrics(np.concatenate(ps), np.concatenate(ys), np.concatenate(vs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dim', type=int, default=128); ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--heads', type=int, default=4); ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--epochs', type=int, default=15); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ce-weight', type=float, default=0.3)
    ap.add_argument('--kilter-dir', default=str(ROOT / 'data/processed_v2'))
    ap.add_argument('--tension-dir', default=str(ROOT / 'data/cross/tension/processed'))
    ap.add_argument('--moonboard-dir', default='')
    ap.add_argument('--tension10-dir', default='')
    ap.add_argument('--tension11-dir', default='')
    ap.add_argument('--decoy-dir', default='')
    ap.add_argument('--grasshopper-dir', default='')
    ap.add_argument('--soill-dir', default='')
    ap.add_argument('--touchstone-dir', default='')
    ap.add_argument('--vision', action='store_true', help='add DINOv2 hold-patch vision features per placement (vision_dino.npy in each data dir; zeros for boards without)')
    ap.add_argument('--vision-only', action='store_true', help='no placement-id embeddings and no board/set conditioning: geometry+vision only (for unseen-board zero-shot tests)')
    ap.add_argument('--vis-proj-dim', type=int, default=32, help='width of the visual feature projection')
    ap.add_argument('--hold-feats', action='store_true', help='add engineered hold silhouette/size features (hold_size_feats.npy) per placement')
    ap.add_argument('--hold-scalar', action='store_true', help='use 3-d hold scale features [log diameter, border, empty] instead of raw 6-d silhouette stats')
    ap.add_argument('--hold-film', action='store_true', help='apply FiLM (scale-conditioned modulation) from hold features to every token')
    ap.add_argument('--geom-radius', action='store_true', help='use surface distances (center dist - r_i - r_j) for neighbour features in tokens')
    ap.add_argument('--balanced-boards', action='store_true', help='sample boards equally (inverse board size weights) instead of proportional to dataset size')
    ap.add_argument('--vis-dropout', type=float, default=0.0, help='dropout on the projected visual token features')
    ap.add_argument('--center-y', action='store_true', help='subtract each board train mean difficulty from y (learn board-invariant relative difficulty)')
    ap.add_argument('--vis-mlp', action='store_true', help='two-layer MLP visual adapter instead of single linear projection')
    ap.add_argument('--vision-file', default='vision_dino.npy', help='per-placement vision feature filename inside each data dir')
    ap.add_argument('--sample-pid-dropout', type=float, default=0.0, help='prob of zeroing pid embedding for the whole climb (forces vision use)')
    ap.add_argument('--ood-holdout', type=float, default=0.0, help='fraction of placements per board held out from train/val; test split reported seen vs ood (unseen pid rows zeroed)')
    ap.add_argument('--role-dropout', type=float, default=0.0, help='prob of ordinary-wall heuristic role semantics per training sample')
    ap.add_argument('--pretrained', default='')
    ap.add_argument('--tag', default='mix')
    ap.add_argument('--save-model', default='')
    ap.add_argument('--kilter-weight', type=float, default=1.0)
    ap.add_argument('--tension-weight', type=float, default=1.0)
    ap.add_argument('--moon-weight', type=float, default=1.0)
    ap.add_argument('--mirror-aug', type=float, default=0.0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True

    specs = []
    if args.kilter_dir and args.kilter_dir != '-':
        specs.append(('kilter', args.kilter_dir, args.kilter_weight))
    if args.tension_dir and args.tension_dir != '-':
        specs.append(('tension', args.tension_dir, args.tension_weight))
    for nm, dd in [('tension10', args.tension10_dir), ('tension11', args.tension11_dir),
                   ('decoy', args.decoy_dir), ('grasshopper', args.grasshopper_dir),
                   ('soill', args.soill_dir), ('touchstone', args.touchstone_dir)]:
        if dd:
            specs.append((nm, dd, 1.0))
    if args.moonboard_dir:
        specs.append(('moon', args.moonboard_dir, args.moon_weight))
    boards = []; po = 0; so = 0; vis_parts = []; hold_parts = []
    for name, d, ws in specs:
        npids = len(pd.read_csv(Path(d) / 'placements.csv'))
        raws = {split: KilterDataset(split, 5, 'sqrtlog', data_dir=d,
                                     role_dropout=args.role_dropout if split == 'train' else 0.0,
                                     geom_radius=args.geom_radius)
                for split in ('train', 'val', 'test')}
        unseen = None; has_unseen = None
        if args.ood_holdout > 0:
            rng_o = np.random.default_rng(args.seed * 1000 + len(boards))
            n_un = max(1, int(round(args.ood_holdout * npids)))
            unseen = np.sort(rng_o.choice(npids, n_un, replace=False)).astype(np.int64)
            off_, pid_ = raws['train'].off, raws['train'].pid
            mark = np.isin(pid_, unseen).astype(np.int32)
            has_unseen = np.add.reduceat(mark, off_[:-1]) > 0
            assert len(has_unseen) == len(off_) - 1
        def mk_base(split, want_ood=False):
            raw = raws[split]
            if unseen is None:
                return raw
            h = has_unseen[raw.climb_idx]
            keep = h if want_ood else ~h
            return Subset(raw, np.nonzero(keep)[0].tolist())
        bd = {}
        so_eff = 0 if args.vision_only else so
        yshift = float(raws['train'].y.mean()) if args.center_y else 0.0
        for split in ('train', 'val'):
            bd[split] = BoardDataset(mk_base(split, False), po, so_eff, ws if split == 'train' else 1.0,
                                     mirror_aug=args.mirror_aug if name != 'kilter' else 0.0, data_dir=d, y_shift=yshift)
        bd['test_seen'] = BoardDataset(mk_base('test', False), po, so_eff, 1.0,
                                       mirror_aug=args.mirror_aug if name != 'kilter' else 0.0, data_dir=d, y_shift=yshift)
        bd['test'] = bd['test_seen']
        if unseen is not None:
            bd['test_ood'] = BoardDataset(mk_base('test', True), po, so_eff, 1.0, data_dir=d, y_shift=yshift)
        if args.vision:
            vp = Path(d) / args.vision_file
            if vp.exists():
                vf = np.load(vp).astype(np.float32)
                assert len(vf) == npids, f'{name}: vision rows {len(vf)} != placements {npids}'
                vf = (vf - vf.mean(0, keepdims=True)) / (vf.std(0, keepdims=True) + 1e-5)
            else:
                vf = np.zeros((npids, 384), dtype=np.float32)
                print(f'[vision] {name} has no {args.vision_file} -> zeros', flush=True)
            vis_parts.append(vf)
        if args.hold_feats or args.hold_scalar:
            hp = Path(d) / 'hold_size_feats.npy'
            if hp.exists():
                raw = np.load(hp).astype(np.float32)
                assert len(raw) == npids, f'{name}: hold feats rows {len(raw)} != placements {npids}'
                if args.hold_scalar:
                    area, diam, border = raw[:, 0], raw[:, 1], raw[:, 4]
                    empty = (area <= 0).astype(np.float32)
                    ld = np.where(empty > 0, 0.0, (np.log(np.maximum(diam, 0.2)) - 1.5) / 0.5)
                    hf = np.stack([ld.astype(np.float32), border, empty], 1).astype(np.float32)
                else:
                    hf = raw * np.array([1 / 25.0, 1 / 5.0, 1 / 5.0, 1 / 5.0, 1.0, 1.0], dtype=np.float32)
            else:
                hf = np.zeros((npids, 3 if args.hold_scalar else 6), dtype=np.float32)
            hold_parts.append(hf)
        boards.append(dict(name=name, splits=bd, pid_off=po, set_off=so, n_places=npids, unseen=unseen))
        po += npids
        if not args.vision_only:
            so += 2
    NP, NS = po, (2 if args.vision_only else so)
    if args.ood_holdout > 0:
        print('ood holdout boards:', [(b['name'], len(b['unseen']), len(b['splits']['train']), len(b['splits']['test_seen']), len(b['splits']['test_ood'])) for b in boards], flush=True)
    vision_table = torch.from_numpy(np.concatenate(vis_parts, 0)) if args.vision else None
    hold_table = torch.from_numpy(np.concatenate(hold_parts, 0)) if (args.hold_feats or args.hold_scalar) else None
    if args.vision:
        print('vision_table', tuple(vision_table.shape), 'boards', [(b['name'], b['n_places']) for b in boards], flush=True)
    coll = KilterDataset.collate
    tr = ConcatDataset([b['splits']['train'] for b in boards])
    if args.balanced_boards:
        sizes = [len(b['splits']['train']) for b in boards]
        sw = torch.cat([torch.full((n,), 1.0 / n) for n in sizes])
        sampler = WeightedRandomSampler(sw, num_samples=int(sum(sizes)), replacement=True)
        dl_tr = DataLoader(tr, batch_size=args.batch, sampler=sampler, collate_fn=coll)
    else:
        dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, collate_fn=coll)
    dl_val = {b['name']: DataLoader(b['splits']['val'], batch_size=512, shuffle=False, collate_fn=coll) for b in boards}
    dl_test = {b['name']: DataLoader(b['splits']['test_seen'], batch_size=512, shuffle=False, collate_fn=coll) for b in boards}
    if args.ood_holdout > 0:
        for b in boards:
            dl_test[b['name'] + '_ood'] = DataLoader(b['splits']['test_ood'], batch_size=512, shuffle=False, collate_fn=coll)
    n_val = {b['name']: len(b['splits']['val']) for b in boards}

    model = SetEncoder(dim=args.dim, layers=args.layers, heads=args.heads, dropout=0.1, ff_mult=4,
                       use_ids=not args.vision_only, pool='cls_mean', swiglu=True, emb_norm=True, attnres=True,
                       use_mask_flag=bool(args.pretrained),                       n_placements=NP, n_sets=NS,
                       vision_table=vision_table, vis_proj_dim=args.vis_proj_dim,
                       hold_table=hold_table, hold_film=args.hold_film, vis_mlp=args.vis_mlp,
                       vis_feat_dropout=args.vis_dropout,
                       sample_pid_dropout=args.sample_pid_dropout).to(device)
    if args.pretrained:
        ck = torch.load(args.pretrained, map_location='cpu')
        sd = ck['enc'] if isinstance(ck, dict) and 'enc' in ck else ck
        cur = model.state_dict(); loaded = {}
        for k, v in sd.items():
            if k not in cur or (k.startswith('head.') or k.startswith('reg.') or k.startswith('cls_head.')):
                continue
            if cur[k].shape == v.shape:
                loaded[k] = v
            elif k == 'pid_emb.weight':
                w = cur[k].clone(); w[:v.shape[0]] = v; loaded[k] = w
            elif k == 'set_emb.weight':
                w = cur[k].clone(); w[:v.shape[0]] = v; loaded[k] = w
        model.load_state_dict(loaded, strict=False)
        print('pretrained matched', len(loaded), 'of', len(cur), flush=True)
    if args.ood_holdout > 0:
        with torch.no_grad():
            for b in boards:
                rows = torch.from_numpy(b['unseen'] + b['pid_off']).to(device)
                model.pid_emb.weight[rows] = 0.0

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = args.epochs * len(dl_tr); warm = int(0.05 * total_steps)
    def lr_at(step):
        if step < warm: return step / max(1, warm)
        t = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + np.cos(np.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    best = 1e9; best_state = None; best_info = None; t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        for b in dl_tr:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            pred, logb, logits = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
            loss = (F.smooth_l1_loss(pred, b['y'], reduction='none', beta=1.0) * b['w']).mean()
            loss = loss + args.ce_weight * grade_ce(logits, b['y'], b['grade'], 0.0)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        vm = {b['name']: evaluate(model, dl_val[b['name']], device, args.ce_weight)['mae'] for b in boards}
        comb = sum(vm[n] * n_val[n] for n in vm) / sum(n_val.values())
        if comb < best:
            best = comb; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_info = (ep, vm, comb)
        print(f"[{args.tag} s{args.seed}] ep{ep:02d} " + ' '.join(f"{k} {v:.3f}" for k, v in vm.items())
              + f" comb {comb:.3f} lr {sched.get_last_lr()[0]:.2e} ({time.time()-t0:.0f}s)", flush=True)
    model.load_state_dict(best_state)
    tm = {b['name']: evaluate(model, dl_test[b['name']], device, args.ce_weight) for b in boards}
    if args.ood_holdout > 0:
        for b in boards:
            tm[b['name'] + '_ood'] = evaluate(model, dl_test[b['name'] + '_ood'], device, args.ce_weight)
    sec = time.time() - t0
    line = ' | '.join(f"{k.upper()} TEST mae {v['mae']:.4f} exactV {v['exact_v']:.4f} ±1V {v['within1_v']:.4f}"
                      for k, v in tm.items())
    print(f"[{args.tag} s{args.seed}] BEST ep{best_info[0]} | {line} | params {n_params/1e6:.2f}M {sec:.0f}s", flush=True)
    if args.save_model:
        torch.save(best_state, args.save_model); print('saved', args.save_model, flush=True)
    board_mae = {k: round(v['mae'], 4) for k, v in tm.items()}
    row = dict(tag=args.tag, seed=args.seed, dim=args.dim, layers=args.layers, heads=args.heads, ff_mult=4,
               vision=int(args.vision), pid_dropout=args.sample_pid_dropout, board_test_mae=json.dumps(board_mae),
               dropout=0.1, use_ids=1, pool='cls_mean', batch=args.batch, lr=args.lr,
               wd=args.wd, epochs=args.epochs, ce_weight=args.ce_weight, min_asc=5, weighting='sqrtlog',
               qk_norm=0, swiglu=1, emb_norm=1, layerscale=0, attnres=1, shortconv=0, angle_film=0,
               pretrained=int(bool(args.pretrained)), freeze_encoder=0, coord_mode='abs', train_angle=-1,
               nll=0, test_scale_mean=None, exclude_ood=0, test_ood=0, params=n_params,
               val_mae=best_info[2], val_within1_v=0.0,
               test_mae=tm.get('kilter', {}).get('mae', 0.0), test_within1_id=tm.get('kilter', {}).get('within1_id', 0.0),
               test_exact_v=tm.get('kilter', {}).get('exact_v', 0.0), test_within1_v=tm.get('kilter', {}).get('within1_v', 0.0),
               sec=round(sec, 1), mix=str(args.tag), mirror_aug=args.mirror_aug,
               tension_test_mae=tm['tension']['mae'] if 'tension' in tm else None,
               tension_test_exact_v=tm['tension']['exact_v'] if 'tension' in tm else None,
               tension_test_within1_v=tm['tension']['within1_v'] if 'tension' in tm else None,
               moon_test_mae=tm['moon']['mae'] if 'moon' in tm else None,
               moon_test_exact_v=tm['moon']['exact_v'] if 'moon' in tm else None,
               moon_test_within1_v=tm['moon']['within1_v'] if 'moon' in tm else None,
               val_kilter=best_info[1].get('kilter'), val_tension=best_info[1].get('tension'),
               val_moon=best_info[1].get('moon'), ood_holdout=args.ood_holdout, role_dropout=args.role_dropout)
    jdir = ROOT / 'results/json'; jdir.mkdir(exist_ok=True)
    (jdir / f"{args.tag}_s{args.seed}_{int(time.time())}.json").write_text(json.dumps(row, indent=1))
    df = pd.DataFrame([row]); df.to_csv(ROOT / 'results/runs.csv', mode='a', header=False, index=False)
    print('saved results', flush=True)


if __name__ == '__main__':
    main()
