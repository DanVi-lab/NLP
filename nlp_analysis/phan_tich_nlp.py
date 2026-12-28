"""Phân tích NLP cho báo cáo IEEE: tính lại mọi số liệu trên tập validation và corpus, vẽ Hình 2 và 3.

Cách chạy:  python nlp_analysis/phan_tich_nlp.py [thư mục gốc của repo] [thư mục ra]
Mặc định đọc repo chứa file này và ghi vào nlp_analysis/ket_qua_moi/.
Cần data/train.jsonl, validation.jsonl, test.jsonl (README, mục "Tạo dữ liệu"). CSV gốc được tải từ commit đã ghim của tác giả.
Không huấn luyện lại mô hình, chỉ đọc dự đoán và checkpoint đã lưu. Thiếu checkpoint E2 hoặc E3 thì bỏ qua hai mục dau_E2 và dau_E3.
"""
import collections, csv, io, json, re, sys
from pathlib import Path
from urllib.request import urlopen
import emoji
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, f1_score

REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / 'nlp_analysis/ket_qua_moi'
OUT.mkdir(parents=True, exist_ok=True)
BASE = 'https://raw.githubusercontent.com/ricardo-tran/ViGoEmotions/09b082d829920d08ab3c24535fbc730a5f377a14/'
get = lambda p: urlopen(BASE + p, timeout=60).read().decode('utf-8-sig').replace('\r\n', '\n')
jsonl = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
names = list(json.load(open(REPO / 'data/label_mapping.json', encoding='utf-8')))
data = {s: jsonl(REPO / f'data/{s}.jsonl') for s in ('train', 'validation', 'test')}
raw = {s: {r['id']: r['text'] for r in csv.DictReader(io.StringIO(get(f'corpus/{f}.csv'), newline=None))}
       for s, f in (('train', 'train'), ('validation', 'val'), ('test', 'test'))}
patterns = [(re.compile(a), b) for a, b in json.loads(get('model/docs/patterns.json')).items()]
teen = {}
for line in get('model/docs/teencode4.txt').split('\n'):
    p = line.split('\t')
    if len(p) > 1: teen[p[0]] = p[1]
teen_re = [(w, re.compile(r'\b%s\b' % re.escape(w)), n) for w, n in teen.items()]
is_emoji = lambda c: c in emoji.EMOJI_DATA


def normalize(text):
    """Chuẩn hóa Scenario 1 (giống repo), trả thêm các luật đã khớp."""
    t = text.lower()
    for a, b in patterns: t = a.sub(b, t)
    before, out, prev = t, [], None
    for c in t:
        if c.isalpha() and prev == c: continue
        prev = c; out.append(c)
    t = ''.join(out); collapsed = t != before
    out, prev = [], None
    for c in t:
        if is_emoji(c):
            if c == prev: continue
            prev = c
        else: prev = None
        out.append(c)
    t, hits = ''.join(out), []
    for w, a, b in teen_re:
        t, k = a.subn(b, t)
        if k: hits.append(w)
    t = re.sub(r'(?<![.,!?;:])\n', '. ', t); t = re.sub(r'\n([.,!?;:])?', r' \1', t)
    t = re.sub(r'([.,!?;:])', r' \1 ', t)
    return re.sub(r'\s+', ' ', t).strip(), hits, collapsed


R, feats = {}, {}
for s, rows in data.items():
    f, match = [], 0
    for r in rows:
        x = raw[s][r['id']]; n, hits, col = normalize(x); match += n == r['text']
        f.append(dict(emoji=any(map(is_emoji, x)), teen=hits, dup=col, q='?' in x,
                      neg=bool(re.search(r'\b(không|chẳng|chả|đừng|chưa|chớ|đéo|đâu)\b', r['text'])),
                      emoticon=bool(re.search(r'[:=;]\s?[\)\(D]+|\)\)+|\(\(+', x)),
                      comp='_' in r['model_text'], nw=len(r['text'].split()),
                      tao=bool(re.search(r'\b(tao|mày)\b', r['text'])), tao_raw=bool(re.search(r'\b(tao|mày)\b', x.lower()))))
    feats[s] = f
    R[f'tai_lap_chuan_hoa_{s}'] = [match, len(rows)]
tr = feats['train']
R['corpus_train_%'] = {k: round(100 * np.mean([bool(f[k]) for f in tr]), 2) for k in ('emoji', 'emoticon', 'teen', 'dup', 'q', 'neg', 'comp')}
R['luat_teencode_pho_bien'] = collections.Counter(h for f in tr for h in f['teen']).most_common(8)
vocab = lambda ts: {w for t in ts for w in t.lower().split()}
R['tu_vung_goc_va_sau_chuan_hoa'] = [len(vocab(raw['train'].values())), len(vocab(r['text'] for r in data['train']))]
norm_tr = {r['id']: r['text'] for r in data['train']}
v = [i for i, t in raw['train'].items() if re.search(r':v\b', t.lower())]
R['bieu_tuong_:v'] = [len(v), sum(': vậy' in norm_tr[i] for i in v)]
chs = [i for i, t in raw['train'].items() if re.search(r'\bchs\b', t.lower())]
R['chs_thanh_chang_hieu_sao'] = [len(chs), sum('chẳng hiểu sao' in norm_tr[i] for i in chs)]
YT = np.array([r['labels'] for r in data['train']])
R['emoji_nhan'] = {}
for e in '😂🤣❤😢😭😡🙏😅':
    m = np.array([e in r['text'] for r in data['train']]); p = YT[m].mean(0); o = np.argsort(-p)[:2]
    R['emoji_nhan'][e] = [int(m.sum())] + [[names[j], round(100 * p[j], 1), round(p[j] / YT[:, j].mean(), 1)] for j in o]

# Tách từ và subword: token thật lưu trong kết quả SHAP (24 câu test)
shap = json.load(open(next((REPO / 'artifacts/kaggle_outputs/shap_results').glob('*/shap_values.json')), encoding='utf-8'))['explanations']
inner, first, n_tok, n_us = [0, 0], [0, 0], 0, 0
for e in {x['sample_id']: x for x in shap}.values():
    syl = []
    toks = [t['segment'].strip() for t in e['tokens']][1:-1]; n_tok += len(toks); n_us += toks.count('_')
    for t in toks:
        if t.startswith('▁'): syl.append([first, [t]])
        elif t == '_': syl.append([inner, []])
        elif syl: syl[-1][1].append(t)
    for box, parts in syl:
        if ''.join(parts).strip('▁').isalpha(): box[0] += len(parts) > 1; box[1] += 1
R['subword'] = dict(token=n_tok, gach_duoi=n_us, am_tiet_sau_gach_bi_cat=inner, am_tiet_dau_tu_bi_cat=first)

# Dự đoán validation
exp = REPO / 'artifacts/experiments'
runs = {'E1': next((exp / 'E1_paper_s1').glob('seed_42_*')), 'E2': next((exp / 'E2_paper_s1').glob('seed_42_*')),
        'E3': next((exp / 'E3_v2_paper_s1').glob('head_*/runs/gated_seed_42')),
        'E3x': next((exp / 'E3_v2_paper_s1').glob('head_*/runs/gated_shuffled_seed_42'))}
V = data['validation']; Y = np.array([r['labels'] for r in V]); prob, pred = {}, {}
for k, d in runs.items():
    x = jsonl(d / 'validation_predictions.jsonl'); assert [r['id'] for r in x] == [r['id'] for r in V]
    prob[k] = np.array([r['probabilities'] for r in x]); pred[k] = (prob[k] >= .5).astype(int)
micro = lambda y, p: 200 * (y & p).sum() / (y.sum() + p.sum())
perlabel = {k: 100 * f1_score(Y, pred[k], average=None) for k in pred}
R['validation'] = {k: dict(macro=perlabel[k].mean(), micro=micro(Y, pred[k]), FP=int(((pred[k] == 1) & (Y == 0)).sum()),
    FN=int(((pred[k] == 0) & (Y == 1)).sum()), AP=100 * average_precision_score(Y, prob[k], average='macro'),
    FN_khi_FP_1724=int((prob[k][Y == 1] < np.sort(prob[k][Y == 0])[::-1][1723]).sum()),
    khac_E2=int((pred[k] != pred['E2']).sum())) for k in pred}
R['F1_nhan'] = {n: [int(Y[:, j].sum())] + [round(perlabel[k][j], 1) for k in ('E1', 'E2', 'E3')] for j, n in enumerate(names)}
fv = feats['validation']; g = lambda k: np.array([bool(f[k]) for f in fv]); nw = np.array([f['nw'] for f in fv]); nl = Y.sum(1)
slices = [('Toàn bộ', nw > 0), ('≤ 5 từ', nw <= 5), ('6–15 từ', (nw > 5) & (nw <= 15)), ('16–30 từ', (nw > 15) & (nw <= 30)), ('> 30 từ', nw > 30),
          ('Có emoji', g('emoji')), ('Không emoji', ~g('emoji')), ('Có teencode', g('teen')), ('Không teencode', ~g('teen')),
          ('Có từ phủ định', g('neg')), ('Không phủ định', ~g('neg')), ('Có từ ghép (_)', g('comp')), ('Không từ ghép', ~g('comp')),
          ('1 nhãn', nl == 1), ('2 nhãn', nl == 2), ('≥ 3 nhãn', nl >= 3), ('Có tao/mày', g('tao')), ('Không tao/mày', ~g('tao'))]
rng = np.random.default_rng(0); R['lat_cat'] = {}
for s, m in slices:
    i = np.where(m)[0]; W = rng.multinomial(len(i), np.ones(len(i)) / len(i), 2000)
    f = {k: 200 * (W @ (Y[i] & pred[k][i]).sum(1)) / (W @ (Y[i].sum(1) + pred[k][i].sum(1))) for k in ('E1', 'E2')}
    d = f['E2'] - f['E1']
    R['lat_cat'][s] = dict(n=len(i), **{k: micro(Y[i], pred[k][i]) for k in ('E1', 'E2', 'E3')}, ci_E1=list(np.percentile(f['E1'], [2.5, 97.5])),
                           diff=micro(Y[i], pred['E2'][i]) - micro(Y[i], pred['E1'][i]), ci_diff=list(np.percentile(d, [2.5, 97.5])))
R['tao_may_truoc_sau'] = [int(g('tao_raw').sum()), int(g('tao').sum())]
neg4 = [names.index(x) for x in ('disgust', 'anger', 'annoyance', 'disapproval')]
R['bon_nhan_tieu_cuc'] = {k: [100 * f1_score(Y[:, neg4], pred[k][:, neg4], average='macro'),
                              100 * f1_score(Y[:, neg4].any(1), pred[k][:, neg4].any(1))] for k in ('E1', 'E2', 'E3')}
R['bo_sot_doan_thua'] = {k: {f'{names[a]}→{names[b]}': int((((Y == 1) & (pred[k] == 0))[:, a] & ((Y == 0) & (pred[k] == 1))[:, b]).sum())
    for a, b in ((23, 25), (24, 25), (24, 26), (25, 23), (21, 25), (26, 25))} for k in ('E1', 'E2', 'E3')}
R['so_nhan_du_doan'] = {k: [round(pred[k][m].sum(1).mean(), 2) for m in (nl == 1, nl == 2, nl >= 3)] for k in ('E1', 'E2')}
idx = rng.integers(0, len(Y), (1000, len(Y)))
def fast(p, i): tp = (Y[i] & p[i]).sum(0); return 100 * np.mean(2 * tp / np.maximum(Y[i].sum(0) + p[i].sum(0), 1))
R['CI_macro_E2-E1'] = list(np.percentile([fast(pred['E2'], i) - fast(pred['E1'], i) for i in idx], [2.5, 97.5]))
seen = {r['model_text'] for r in data['train']}
R['trung_train'] = {s: sum(r['model_text'] in seen for r in data[s]) for s in ('validation', 'test')}

# Kappa từng nhãn: Bảng 8, phụ lục A.2 của bài báo ViGoEmotions
kappa = dict(fear=.7148, gratitude=.6911, pride=.6849, embarrassment=.6402, amusement=.6105, optimism=.6045, desire=.6028, curiosity=.6005,
    love=.5979, anger=.5959, sadness=.5786, surprise=.5720, realization=.5672, confusion=.5591, approval=.5454, joy=.5444, relief=.5441,
    caring=.5421, admiration=.5399, grief=.5379, remorse=.5375, excitement=.5320, annoyance=.5139, nervousness=.4920, disgust=.4908,
    neutral=.4583, disappointment=.4250, disapproval=.3400)
kp = np.array([kappa[n] for n in names]); freq = YT.sum(0)
R['spearman_F1_voi'] = {k: dict(kappa=list(map(float, spearmanr(kp, perlabel[k]))), tan_suat=list(map(float, spearmanr(freq, perlabel[k])))) for k in ('E1', 'E2', 'E3')}
R['F1_E1_kappa_thap_cao'] = [perlabel['E1'][kp < .5].mean(), int((kp < .5).sum()), perlabel['E1'][kp >= .6].mean(), int((kp >= .6).sum())]

# Đầu phân loại
iu = np.triu_indices(28, 1)
if all((runs[k] / 'best_model.pt').is_file() for k in ('E2', 'E3')):
    import torch
    st = {k: torch.load(runs[k] / 'best_model.pt', map_location='cpu', weights_only=False, mmap=True) for k in ('E2', 'E3')}
    st = {k: s.get('model_state_dict', s.get('state_dict', s)) for k, s in st.items()}
    unit = lambda x: torch.nn.functional.normalize(x.float(), dim=1)
    E = st['E2']['head.label_embeddings']; a, b = names.index('approval'), names.index('disapproval')
    c0 = (unit(E) @ unit(E).T).numpy(); z = unit(E.float() @ st['E2']['head.label_projection.weight'].float().T); c1 = (z @ z.T).numpy()
    eff = (st['E3']['head.correlation_graph'].float() * torch.tanh(st['E3']['head.edge_weights'].float())).abs()
    R['dau_E2'] = dict(cos_goc_tb=float(c0[iu].mean()), cos_goc_max=float(c0[iu].max()), cos_sau_chieu_tb=float(c1[iu].mean()),
        approval_disapproval=[float(c0[a, b]), float(c1[a, b])], scale=float(st['E2']['head.log_scale'].exp()))
    R['dau_E3'] = dict(canh_max=float(st['E3']['head.edge_weights'].abs().max()), chan_tren_hieu_chinh_logit=float(eff.sum(1).max()))
else:
    print('Chưa có best_model.pt của E2 và E3, bỏ qua dau_E2 và dau_E3.', file=sys.stderr)
r = np.corrcoef(YT.T); x = r[iu]
R['pearson'] = dict(duong=int((x > 0).sum()), am=int((x < 0).sum()), trung_vi_duong=float(np.median(x[x > 0])), tren_0_1=int((x > .1).sum()), fear_nervousness=float(r[16, 17]))
json.dump(R, open(OUT / 'so_lieu_nlp.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)

# Hình
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.ticker
plt.rcParams.update({'font.family': ['Liberation Serif', 'DejaVu Serif'], 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#999999', 'axes.linewidth': .6, 'xtick.color': '#444444', 'ytick.color': '#444444'})
BLUE, ORANGE, INK = '#257de0', '#f47230', '#191919'
fig, ax = plt.subplots(figsize=(3.5, 2.75)); y = perlabel['E1']
ax.scatter(kp, y, s=20, color=BLUE, edgecolor='white', linewidth=.6, zorder=3)
off = {'disapproval': (5, -3), 'neutral': (5, -3), 'disappointment': (-14, -10), 'nervousness': (-37, 1), 'disgust': (5, -6), 'gratitude': (-31, -3), 'fear': (-4, 5),
       'pride': (-3, -10), 'excitement': (5, -5), 'remorse': (-27, 1), 'realization': (5, -4), 'embarrassment': (-14, 5), 'annoyance': (-34, -2), 'desire': (5, -4)}
for n, (dx, dy) in off.items():
    j = names.index(n); ax.annotate(n, (kp[j], y[j]), xytext=(dx, dy), textcoords='offset points', fontsize=6.8, color=INK)
ax.set_xlabel("Cohen's kappa giữa người gán nhãn [1]"); ax.set_ylabel('F1 của E1 trên validation (%)'); ax.grid(color='#e6e6e6', lw=.5); ax.set_axisbelow(True)
ax.set_xlim(.31, .76); comma = matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.2f}'.replace('.', ',')); ax.xaxis.set_major_formatter(comma); fig.tight_layout(pad=.4); fig.savefig(OUT / 'hinh2_kappa_f1.png', dpi=400); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.5, 3.0)); keep = [s for s, _ in slices if 'tao' not in s]; ypos, yy, groups = [], 0, {'≤ 5 từ', 'Có emoji', 'Có teencode', 'Có từ phủ định', 'Có từ ghép (_)', '1 nhãn'}
for s in keep:
    yy -= 1.5 if s in groups else 1; ypos.append(yy); d = R['lat_cat'][s]; sig = d['ci_diff'][0] > 0 or d['ci_diff'][1] < 0
    ax.plot(d['ci_diff'], [yy, yy], color=ORANGE if sig else BLUE, lw=1.5, solid_capstyle='round'); ax.plot(d['diff'], yy, 'o', ms=4.2, color=ORANGE if sig else BLUE, mec='white', mew=.6)
ax.axvline(0, color='#777777', lw=.7); ax.set_yticks(ypos, [f"{s} (n={R['lat_cat'][s]['n']})" for s in keep], fontsize=7); ax.tick_params(axis='y', length=0)
ax.set_xlabel('Chênh lệch Micro-F1, E2 − E1 (điểm phần trăm)'); ax.grid(axis='x', color='#e6e6e6', lw=.5); ax.set_axisbelow(True); ax.spines['left'].set_visible(False)
fig.tight_layout(pad=.4); fig.savefig(OUT / 'hinh3_lat_cat.png', dpi=400)
print(json.dumps(R, ensure_ascii=False, default=float))
