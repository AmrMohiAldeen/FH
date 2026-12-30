"""Build a source-backed, self-contained HTML/PDF companion without inference."""
from __future__ import annotations
import base64, csv, hashlib, html, json, re, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
FIG = OUT/'figures'
TABLES = OUT/'tables'
QA = OUT/'qa'
OLD = ROOT/'professor_report'
VAL = ROOT/'Results3/validated_20261014'
WIDTH = ROOT/'Results3/weight_widths_all_models_20261019'
ACC = ROOT/'Results3/full_accuracy_20261019'
AUDIT = ROOT/'Results3/convnext_checkpoint_audit_20261020'
NAMES = dict(cct='CCT', convnextv2_nano='ConvNeXtV2 Nano', densenet121='DenseNet121',
             googlenet='GoogLeNet', inception_v3='Inception v3', mobilenet_v2='MobileNetV2',
             mobilenet_v4='MobileNetV4', resnet18='ResNet18', vgg16_bn='VGG16-BN')
KEYS = list(NAMES)
BLUE, GOLD, INK, GRAY = '#345f88', '#b1844d', '#172c3d', '#8a929a'
SOURCES = {}
PAGES = []
FIGURES = []

def track(path):
    path = Path(path)
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path

def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))

def df(path):
    path = track(path)
    dest = TABLES/path.parent.parent.name/path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)
    return pd.read_csv(path)

def esc(x): return html.escape(str(x))
def p(x): return '<p>'+x+'</p>'
def table(headers, rows, note=''):
    row = lambda vals,tag:'<tr>'+''.join(f'<{tag}>{esc(x)}</{tag}>' for x in vals)+'</tr>'
    return '<table><thead>'+row(headers,'th')+'</thead><tbody>'+''.join(row(r,'td') for r in rows)+'</tbody></table>'+('<p class="note">'+note+'</p>' if note else '')

def page(section, title, body, cls=''):
    idx = len(PAGES)+1
    PAGES.append(f'<section class="page {cls}" id="page-{idx}"><div class="running">EXPERIMENTS REPORT V2 <span>20 OCTOBER 2026</span></div><div class="eyebrow">{esc(section)}</div><h1>{esc(title)}</h1>{body}<div class="folio">{idx:02d}</div></section>')
    return idx

def saved(fig, stem):
    fig.savefig(FIG/(stem+'.svg'), bbox_inches='tight', facecolor='white')
    fig.savefig(FIG/(stem+'.png'), dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return FIG/(stem+'.svg')

def graph(section, title, path, method, analysis, source, tall=False):
    path = Path(path)
    if path.parent != FIG:
        track(path)
        dest = FIG/path.name
        shutil.copy2(path, dest)
        path = dest
    svg = base64.b64encode(path.read_bytes()).decode()
    num = len(FIGURES)+1
    content = f'<div class="figlabel">FIGURE {num:02d}</div><figure><img class="chart" src="data:image/svg+xml;base64,{svg}" alt="{esc(title)}"><figcaption>{esc(method)}</figcaption></figure><div class="analysis"><b>Analysis.</b> {esc(analysis)}</div><div class="source">Source: {esc(source)}. <a href="figures/{esc(path.name)}">Open SVG</a></div>'
    page(section, title, content, 'graph tall' if tall else 'graph')
    FIGURES.append(dict(number=num, title=title, page=len(PAGES), file='figures/'+path.name, source=source))

def select(data, **kw):
    for k,v in kw.items(): data=data[data[k]==v]
    return data

def verify_predictions(acc):
    """Check every final population and recompute paired counts independently."""
    records=[]
    labels = None
    for key in KEYS:
        with np.load(track(ACC/f'{key}_fp32_predictions.npz'), allow_pickle=False) as data:
            ids, truth, base = [data[k].copy() for k in ('ids','labels','predictions')]
        if not np.array_equal(ids, np.arange(10000)): raise ValueError('FP32 population')
        if labels is not None and not np.array_equal(labels, truth): raise ValueError('Labels differ')
        labels = truth
        for row in acc[acc.model==key].itertuples():
            with np.load(track(ACC/f'{key}_{row.policy}_predictions.npz'), allow_pickle=False) as data:
                if not np.array_equal(data['ids'],ids) or not np.array_equal(data['labels'],truth): raise ValueError('Policy population')
                pred = data['predictions'].copy()
            if pred.shape!=(10000,) or not np.issubdtype(pred.dtype,np.integer) or np.any((pred<0)|(pred>9)): raise ValueError('Classes')
            correct=int((pred==truth).sum())
            loss=int(((base==truth)&(pred!=truth)).sum())
            gain=int(((base!=truth)&(pred==truth)).sum())
            if correct!=row.correct or loss!=row.paired_losses or gain!=row.paired_gains: raise ValueError('Accuracy/paired counts')
            if abs(100*correct/10000-row.accuracy_percent)>1e-9: raise ValueError('Accuracy percentage')
            records.append(dict(model=key,policy=row.policy,n=10000,correct=correct,paired_losses=loss,paired_gains=gain))
    (QA/'prediction_validation.json').write_text(json.dumps(dict(status='passed',evaluations=len(records),predictions=len(records)*10000,
        scope='Final NPZ identities, common IDs/labels/classes, correctness and paired losses/gains; not a complete replay of all batch partitions',rows=records),indent=2))

def methods(acc, phys, inventory):
    page('01 / STUDY OVERVIEW', 'DNN compression experiments',
         '<div class="edition">EXPERIMENTS_REPORT_V2</div>'+p('A consolidated record of completed experiments, reproducible methods and graph-by-graph interpretation.')+
         '<div class="hero"><div><strong>216</strong><span>weight configurations</span></div><div><strong>99</strong><span>full-test forward evaluations</span></div><div><strong>9</strong><span>saved checkpoints</span></div></div>'+
         p('This edition integrates the original capped-estimator study, executable codec smoke studies, the validated physical/activation analyses, both weight-width sweeps, all full-test quantization policies and the ConvNeXt checkpoint investigation.')+
         '<div class="analysis"><b>Reading the results.</b> Physical compression is strongly checkpoint- and quantizer-dependent. Five supplied FP32 checkpoints score 8.03-10.46%; their compression measurements describe those files and do not establish useful trained-model tradeoffs. The ConvNeXt audit reproduces 8.03% and finds all 99 checked affine/GRN tensors at constructor defaults.</div>'+
         p('Prepared from local experiment artifacts as of 20 October 2026 (Asia/Dubai). This report generates figures and recomputes summaries; it does not rerun model inference or codec experiments.')+
         '<p class="note">Report structure: methods and coverage; latest weight and accuracy results; checkpoint audit; validated physical and activation findings; worst-case and tail analysis; historical estimator results; layer atlases; remaining work and evidence index.</p>', 'cover')
    rows=[['E1','Legacy estimator study','9 models; weights and 100 input captures; 3 representations; 32/64/128 B','Completed; capped estimates'],
          ['E2','Physical codec smoke v1/v2','ResNet18; bounded tensors/bytes; 4 representations; 2-512 B','Completed; software validation'],
          ['E3','Validated follow-up','58 shards; 2,082,232 block observations; scoped weights/activations','Verification passed'],
          ['E4','Two-model width sweep','GoogLeNet/Inception; 48 configs: 43 new + 5 reused','Completed; verification passed'],
          ['E5','All-model width extension','216 configs: 130 new + 86 referenced; 83,729,539 observations','Completed; verification passed'],
          ['E6','Full-test accuracy + ablation','9 models x 11 policies x 10,000 test images','99/99 complete'],
          ['E7','ConvNeXt checkpoint audit','Fresh 10,000-image FP32 run; 4 train-input diagnostics','Complete; quality unresolved'],
          ['S','Pipeline/format checks','Compatibility, layer, invocation and all-model smoke runs','Recorded in appendix'],
          ['P','Synthetic report preview','Synthetic tensors; not a checkpoint measurement','Excluded from scientific findings']]
    page('02 / EXPERIMENT REGISTER','What has actually run?',table(['ID','Experiment','Population','State'],rows)+
         p('The all-model sweep includes the two-model sweep and earlier compatible shards by reference. These overlapping runs must not be added as independent observations. Likewise, historical FP32/subset predictions are reused inside the complete accuracy matrix.')+
         p('The older report and findings files are snapshots. Their statements that full-test quantized accuracy and all-model weight widths were still pending are superseded here. Physical activation coverage and native integer deployment remain incomplete.'))
    page('03 / INPUTS AND SELECTION','Checkpoints, tensors and CIFAR-10',
         p('The registry contains CCT, ConvNeXtV2 Nano, DenseNet121, GoogLeNet, Inception v3, MobileNetV2, MobileNetV4, ResNet18 and VGG16-BN. Models are instantiated locally, loaded with strict state-dictionary checks and evaluated on CPU in evaluation mode. Checkpoint SHA-256 identities are pinned in experiment plans.')+
         p('Weight selection includes every learned parameter whose final name component is exactly <code>weight</code>. Biases, buffers and differently named learned parameters, including ConvNeXt GRN gamma/beta, are outside the compression population. Complete weight coverage means every tensor satisfying that predicate; it does not mean the whole checkpoint or deployment container.')+
         p('CIFAR-10 Python batches are read as RGB, reshaped to NCHW 32 x 32, converted from uint8 to float32 and divided by 255. The recorded mean is (0.4914, 0.4822, 0.4465), with standard deviation (0.2023, 0.1994, 0.2010). No test augmentation is applied.')+
         table(['Experiment','Evaluation images','Calibration / split'],[['Legacy / validated activations','100 fixed test IDs, seed 0','FP32 captures; validated scales from training'],['Historical accuracy','1,000 fixed test IDs, seed 0','128 training-batch-1 images, seed 37'],['Full-test accuracy','All test IDs 0-9,999','Same 128 fixed training IDs, shared across policies'],['Checkpoint diagnostics','256 training-batch-1 images, seed 37','Diagnostic transforms; no test selection']])+
         p('CCT (9.47%), ConvNeXt (8.03%), DenseNet121 (10.00%), MobileNetV2 (10.46%) and MobileNetV4 (10.00%) have near-chance baselines. Only ConvNeXt received the detailed initialization audit. Low accuracy alone does not prove that the other files are untrained.'))
    page('04 / REPRESENTATIONS','Quantization and scale accounting',
         p('FP32 tensors use contiguous little-endian IEEE-754 binary32 bytes. Integer representations apply symmetric dynamic fixed-point quantization with zero point 0. For b bits and maximum absolute value m:')+
         '<div class="formula">delta = 2^(ceil(log2(m + 10^-12)) - (b - 1))<br>q = clamp(round(x / delta), -2^(b-1), 2^(b-1)-1)<br>x_dequantized = q * delta</div>'+
         p('Rounding uses ties to even. Integer conversion arithmetic uses float64 where required; signed endpoint clamping is explicit. INT8 and INT16 are measured in the physical sweeps; INT32 appears in bounded Phase 1 smoke validation. Integer compression saving is relative to its represented raw bytes, not directly relative to FP32.')+
         p('Per-tensor policies use one delta for each selected tensor. Per-channel policies use axis 0 of multidimensional weights and one delta for each output channel. The original channel policy preserves every 1D weight in FP32, including normalization and other 1D parameters. This is a composite policy; the later factorial study separately controls the 1D-preservation decision.')+
         p('Physical footprint tables add 8 bytes per saved float64 delta. Tails are unpadded and counted at their actual source length. External shape/offset JSON directories, nonselected parameters, buffers, operator state and runtime metadata remain outside these scoped weight totals.')+
         p('The validated activation study represents FP32-forward captures after collection using fixed training-derived scales. Those represented tensors are distinct from activations produced during quantized forward simulations.'))
    page('05 / CODEC CONTRACT','Three generations of size evidence',
         table(['Evidence','Meaning of the number','Interpretation'],[['Legacy C estimators','Capped return values, at or below source width','Estimated size; expansion cannot be inferred'],['Phase 1 normalized v2 smoke','Canonical bits and local F1/B1 streams','Small bounded populations; separate codec version'],['Validated physical codecs','Actually emitted and decoded packed/framed/fallback bytes','Primary physical-size evidence']])+
         p('Validated BDI chooses the smallest legal format among RAW, all-zero, repeated 8-byte values and six base/delta organizations. It records the mode, base/delta payload and one immediate/explicit-base selector per base-width value, with byte alignment. Its explicit base is the first non-immediate value. A repeated 4-byte mode is excluded.')+
         p('Validated FPC uses 32-bit words, the recorded eight prefix patterns, zero runs of up to eight words, payload bits, a raw/compressed mode and byte alignment. BDI and FPC encode the same represented source blocks independently. No per-block best-codec oracle is reported as an achieved format.')+
         table(['Format','Stored bytes / metadata','64 B RAW example'],[['Packed canonical','Mode/prefix/selectors/payload/alignment; external length directory','65 B'],['F1/B1 framed','2 magic + 1 mode + 4 source-length bytes + aligned body','71 B'],['Optional fallback','1 flag + min(source bytes, packed bytes), RAW on ties','65 B when RAW selected']])+
         p('The canonical mode is repacked into the frame field rather than counted twice. Codec-version differences, especially FPC zero runs and BDI base selection, mean physical results cannot be recreated by adding metadata to the old capped estimates.'))
    page('06 / BLOCKS AND STATISTICS','Denominators, tails and distributions',
         p('Each tensor is flattened in C order and partitioned from offset zero independently at every logical width. Blocks never cross tensor boundaries. The primary fixed-block population excludes partial tails; a separate combined footprint includes complete blocks plus all unpadded tails. Changing width can move small tensors out of the complete-block population.')+
         '<div class="formula">Saving (%) = 100 * (1 - sum(encoded bytes) / sum(valid source bytes))<br>Half-fit (%) = 100 * count(encoded bytes &lt;= B/2) / complete-block count<br>Expansion (%) = 100 * count(encoded bytes &gt; valid source bytes) / block count</div>'+
         p('CDFs use exact frequency counts. P50/P90/P95/P99/P99.9/MAX use nearest-rank integer order statistics. Maximum ties are counted exactly; the tail section exports deterministic worst-block examples and complete source-size frequencies. Source identity includes model, representation, policy, layer/tensor, input ID, invocation, width, byte offset and tail status. Reported pooled summaries are block-weighted unless explicitly labeled otherwise.')+
         p('Adjacent groups of 2/4/8 blocks sum already compressed 64 B streams, retaining every stream header. This is a separate measurement from recompressing a larger source block. Groups reset at tensor/input boundaries and exclude incomplete final groups.')+
         p('The six-width sweeps use 16/32/64/128/256/512 B. The all-model matrix has 9 models x 4 representation/policy populations x 6 widths = 216 configurations. Both codecs and formats are measurements within those configurations, not extra source populations. The 83.73 million observations count the same represented tensor bytes under distinct partitions; they are not independent checkpoint samples.'))
    policies=[['FP32','Original checkpoint','None'],['W16 / W8','Tensor scaling, all selected weights quantized','None'],['C-W8','Axis-0 scaling, all 1D weights preserved','None'],['WA16 / WA8','Same dynamic weight policies','Hooked module outputs quantized'],['C-WA8','Same channel/1D-preserving policy','Hooked module outputs quantized'],['T-keep1D-W8 / WA8','Tensor scaling, 1D weights preserved','Off / on'],['C-all-W8 / WA8','Channel scaling, 1D weights also quantized','Off / on']]
    page('07 / ACCURACY METHODOLOGY','Eleven executable forward policies',
         table(['Policy shorthand','Weight operation','Activation operation'],policies)+
         p('All policies use floating-point operators with rounded, clamped and dequantized weights. WA policies additionally quantize/dequantize supported module outputs using maxima calibrated once from the original FP32 network on 128 training images. Calibration is shared across policies and is not retuned using test images. Functional operators and residual sums between hooks remain floating point.')+
         p('The controlled INT8 grid crosses tensor versus axis-0 channel scaling with quantizing versus preserving all 1D weights, separately for weight-only and weight-plus-activation policies. Only final-name weight parameters change. Biases, buffers and differently named learned parameters retain checkpoint values.')+
         p('Nine models x eleven policies x 10,000 images gives 990,000 prediction observations. The run reused 30,000 full-test FP32 predictions plus 18,000 compatible subset quantized predictions, and computed 942,000 new predictions. Batch size is 16; deterministic CPU algorithms and four threads are recorded. Historical and new batches can have different grouping, so borderline rounding differences remain a disclosed limitation.')+
         p('Accuracy is exact correct/n on the recorded test split. Paired losses count baseline-correct images made wrong; paired gains count baseline-wrong images made correct. A fixed test split is not evidence of generalization across seeds. The original subset plots show Wilson intervals; their coverage does not establish noninferiority.'))
    page('08 / LOCATION AND REDUNDANCY','How structure and stability were measured',
         p('Validated activations: batch size one over the same 100 test IDs. Complete hooked floating outputs with at most 4,096 values are captured for MobileNetV4, GoogLeNet, Inception and ConvNeXt; no tensor prefix is substituted. Inception also has a separate named late-BN configuration (Mixed_7c.branch3x3_2b.bn). The overlapping standard/extra configurations are not pooled.')+
         p('Spatial maps select the tensor with greatest p(1-p) for BDI half-fit among tensors with at least 256 complete blocks, then show its first 1,024 blocks. Run lengths and transition counts cover full tensors and reset at boundaries. Tensor registration and C-order offsets describe logical location, not a physical memory trace.')+
         p('Weight predictors hold out indices congruent to 4 modulo 5. Global, layer and 1,024-block-region fit probabilities are estimated from remaining indices. This tests within-tensor interpolation. Activation predictors train on 60 sorted input IDs and test on 40 disjoint IDs at matched positions. Brier score averages squared probability error; lower is better. Constant-class populations cannot establish extra predictive value.')+
         p('Exact redundancy compares full source bytes within model/role/representation/width. Duplicate occurrences equal n minus the number of unique byte strings; within-layer duplicates and extra cross-layer signatures are retained separately. Approximate similarity uses at most 1,024 deterministically strided adjacent pairs per tensor/input with normalized XOR-popcount distance. It is not a nearest-neighbor search.')+
         p('Redundancy, spatial association and prediction quality do not directly save storage. An actual reference/deduplication format or allocation policy needs its own accounting, access/lifetime traces and overflow evaluation.'))
    page('09 / CHECKPOINT AUDIT','Reproducing the ConvNeXt failure',
         p('The supplied ConvNeXt state dictionary is loaded strictly, then every loaded tensor is checked for exact equality to the file. All 140 tensors (3,389,770 values) are finite. The file contains weights but no supplied optimizer, epoch, training metric or training normalization record.')+
         p('The audit checks constructor-default markers: biases and GRN gamma/beta equal zero, and normalization weights equal one. All 99 checked tensors retain those defaults. This strongly suggests an initialization-like checkpoint but does not prove a complete history or original random seed. The architecture has depths [2,2,6,2], widths [40,80,160,320], a 3x3 stride-1 stem and 10 outputs.')+
         p('A separately written functional forward checks convolution, LayerNorm, GELU, GRN, residual blocks, pooling and classifier against the module forward on 16 fixed training images. Maximum absolute logit difference is zero for this checkpoint. The vectorized preprocessing is also checked against the dataset accessor.')+
         p('Four input conventions are evaluated on 256 fixed training images only: the original CIFAR transform, an alternative CIFAR standard deviation, ImageNet normalization and [0,1] inputs. None establishes trained-model quality. No transform is chosen using test results.')+
         p('A fresh unquantized run evaluates all 10,000 test images. It obtains 803 correct (8.03%) with 10,000/10,000 predictions matching the historical run. Source, checkpoint and dataset hashes pin the audit. Atomically committed batch logits permit restart. A valid trained baseline remains dependent on a trained checkpoint and its documented recipe.'))
    page('10 / REPRODUCIBILITY','Completion and verification evidence',
         table(['Run','Recorded evidence','Scope'],[['Validated follow-up','passed; 11,863 checks','2,082,232 source-block observations'],['Two-model widths','passed','48 configs; 223,446 independent stream decodes'],['All-model widths','passed','56,398,725 new rows; 488,484 independent decodes'],['All-model source checks','1,966 represented source reconstructions','Previously completed references hash-checked'],['Real width restart audit','passed; zero encoder/source/task calls','Reuse without recompression'],['Full accuracy status','complete; 99/99','Saved original verifier is partial: 1/99'],['This report: final predictions','passed; 99 NPZ populations, 990,000 predictions','IDs, labels, classes, correctness and paired counts'],['ConvNeXt audit','complete; exact baseline reproduction','Detailed training provenance remains unavailable']])+
         p('All distinct blocks in the producing physical sweep are decoded in packed, framed and fallback formats; repeated byte strings reuse verified results through a byte-checked inverse map. Independent verification additionally samples up to seven uniformly spaced rows per partition/codec/format and checks accounting over every new row. Independent sampling must not be described as decoding every saved observation again.')+
         p('This report checks final prediction files directly and hashes them. It does not turn the saved partial full-accuracy verifier into a complete partition-reconstruction audit. The input CSVs and figure assets used here are copied or fingerprinted in source_inventory.json; figure_index.json maps every figure to its source and report page.')+
         p('Completed compatible outputs are referenced, not rerun. Configuration plans and checkpoint/data/code/runtime hashes define experiment identities. Partial shards are excluded from completed summaries. Synthetic report previews and reporting-validation copies remain software artifacts, rather than additional scientific runs.'))
    page('10B / HISTORICAL METHODS','Legacy layouts and bounded smoke studies',
         p('The original run measured all nine saved checkpoints in FP32, INT16 and INT8 at 32/64/128 B. It recorded both layer-aligned weights (each tensor starts a fresh block stream) and model-packed weights (selected tensors concatenated before partitioning). The designated original primary weight layout is model-packed at 64 B; graph captions identify the particular exported population.')+
         p('Legacy partial blocks are zero-padded for estimator evaluation, and valid versus padded bytes are retained separately. The validated physical experiments instead preserve unpadded tails. Legacy BDI/FPC return values are capped and an analytical best=min(BDI,FPC) column exists in original data without charging a hybrid selector. No best-codec oracle is used as achieved physical saving in this edition.')+
         p('The legacy forward captures module inputs and outputs over 100 CIFAR-10 images. Hooks observe nn.Module operations, not every functional operation. Integer activation representations are derived from FP32 captures. Repeated invocations and nested tensors contribute observed volume; input-plus-output volumes can count related data more than once. They are neither peak live memory nor an address-based traffic trace.')+
         p('Physical smoke v1 uses ResNet18, one input, at most two selected weight tensors and two activation tensors, capped at 128 source bytes per tensor. Normalized-v2 smoke extends to two inputs, four selected weight tensors and four activation tensors per input, capped at 512 source bytes per tensor. Both exercise FP32/INT32/INT16/INT8 and 2/4/8/16/32/64/128/256/512 B; these tensor prefixes are explicitly bounded software checks.')+
         p('The v2 smoke records 48 source tensors, 21,854 source blocks and 43,708 codec-result rows. Its two-pass activation scales use the selected smoke population, unlike the independent training calibration of the later validated activation study. The reporting-validation folder is a reporting copy of the same smoke data. The synthetic preview is labeled synthetic and excluded from measured checkpoint findings.'))

def latest_graphs(acc, physical):
    baseline=acc[acc.policy=='fp32'].set_index('model').loc[KEYS]
    fig,ax=plt.subplots(figsize=(8.4,4.4),layout='constrained')
    vals=baseline.accuracy_percent.values
    bars=ax.barh(range(9),vals,color=[GOLD if v<20 else BLUE for v in vals])
    ax.set_yticks(range(9),[NAMES[k] for k in KEYS]);ax.invert_yaxis();ax.set(xlim=(0,104),xlabel='Full-test top-1 accuracy (%)')
    ax.axvline(10,color=GRAY,ls='--',lw=1);ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=9);ax.grid(axis='x',alpha=.18)
    graph('11 / FULL-TEST ACCURACY','Five supplied baselines are near chance',saved(fig,'N01_fp32_baselines'),
          'FP32 checkpoint forward on all 10,000 CIFAR-10 test images per model. Dashed guide: 10% chance reference for ten balanced classes.',
          'GoogLeNet, Inception, ResNet18 and VGG16-BN reach 92.20-93.45%. The other five reach 8.03-10.46%; their small quantization changes cannot establish preservation of a useful classifier. ConvNeXt has direct initialization-default evidence; the other four require separate provenance investigations.',
          'Results3/full_accuracy_20261019/accuracy.csv; final predictions independently checked')
    policies=['fp32','dynamic_w16','dynamic_w8','channel_w8','dynamic_wa16','dynamic_wa8','channel_wa8','tensor_keep1d_w8','channel_all_w8','tensor_keep1d_wa8','channel_all_wa8']
    labels=['FP32','W16','W8','C-W8','WA16','WA8','C-WA8','T-keep1D\nW8','C-all\nW8','T-keep1D\nWA8','C-all\nWA8']
    grid=acc.pivot(index='model',columns='policy',values='accuracy_percent').loc[KEYS,policies]
    fig,ax=plt.subplots(figsize=(8.5,5.5),layout='constrained');im=ax.imshow(grid,vmin=0,vmax=100,cmap='Blues',aspect='auto')
    ax.set_yticks(range(9),[NAMES[k] for k in KEYS]);ax.set_xticks(range(11),labels,rotation=45,ha='right')
    for i in range(9):
        for j in range(11): ax.text(j,i,f'{grid.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8.5,color='white' if grid.iloc[i,j]>60 else INK)
    fig.colorbar(im,ax=ax,label='Top-1 accuracy (%)',shrink=.8)
    graph('12 / ALL 99 EVALUATIONS','The complete accuracy matrix',saved(fig,'N02_accuracy_matrix'),
          'All nine checkpoints and eleven policies on the same 10,000 test IDs. T-keep1D is tensor scaling with 1D weights preserved; C-all is channel scaling with 1D weights quantized.',
          'For the four stronger baselines, policy changes are generally measured in fractions of a percentage point. Near-chance checkpoints remain weak across the matrix. These deterministic floating-point quantization simulations cover the test split; native integer execution, training-seed uncertainty and deployment performance remain separate questions.',
          'Results3/full_accuracy_20261019/accuracy.csv')
    strong=['googlenet','inception_v3','resnet18','vgg16_bn']
    fig,axes=plt.subplots(2,2,figsize=(8.5,5.4),layout='constrained')
    for ax,key in zip(axes.flat,strong):
        q=acc[(acc.model==key)&acc.policy.isin(policies[1:7])].set_index('policy').loc[policies[1:7]]
        xx=np.arange(6);ax.bar(xx-.18,q.paired_losses,width=.36,color=GOLD,label='Baseline correct -> wrong');ax.bar(xx+.18,q.paired_gains,width=.36,color=BLUE,label='Baseline wrong -> correct')
        ax.set_xticks(xx,labels[1:7],rotation=45);ax.set(title=NAMES[key],ylabel='Images (of 10,000)');ax.grid(axis='y',alpha=.18)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=2)
    graph('13 / PAIRED ACCURACY','A small net change can hide prediction turnover',saved(fig,'N03_paired_changes'),
          'Loss and gain counts compare each policy to its own FP32 predictions on identical image IDs. Original six quantized policies; four stronger FP32 checkpoints.',
          'Losses and gains can offset, so a similar top-1 accuracy does not mean the same decisions. Compare both bars when judging a policy: the net accuracy change is (gains minus losses)/100 percentage points. These paired counts support a sharper comparison than unpaired accuracy bars alone.',
          'Results3/full_accuracy_20261019/accuracy.csv; recomputed from final NPZ files')
    for mode in ['w8','wa8']:
        choices=['dynamic_'+mode,'tensor_keep1d_'+mode,'channel_all_'+mode,'channel_'+mode]
        fig,axes=plt.subplots(2,2,figsize=(8.5,5.3),layout='constrained')
        for ax,key in zip(axes.flat,strong):
            q=acc[acc.model==key].set_index('policy')
            for prefix,color,lab in [('dynamic_',BLUE,'All 1D quantized'),('tensor_keep1d_',GOLD,'All 1D preserved')]:
                pp=[prefix+mode,('channel_all_' if prefix=='dynamic_' else 'channel_')+mode]
                ys=[q.loc[k,'accuracy_percent'] for k in pp];ax.plot([0,1],ys,marker='o',color=color,label=lab)
                for x,y in enumerate(ys):ax.annotate(f'{y:.2f}',(x,y),xytext=(4,4),textcoords='offset points',fontsize=8)
            ax.set_xticks([0,1],['Tensor scale','Axis-0 channel scale']);ax.set(title=NAMES[key],ylabel='Top-1 accuracy (%)');ax.grid(alpha=.18);ax.margins(x=.25,y=.3)
        fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=2)
        graph('14 / CONTROLLED INT8 COMPARISON', 'Weight-only 2 x 2 comparison' if mode=='w8' else 'Weight and activation 2 x 2 comparison',saved(fig,'N04_factorial_'+mode),
              'Same full-test population. Each line holds 1D preservation fixed while comparing tensor and axis-0 channel scaling. Panel y-axes zoom to each model.',
              'The four policies isolate scaling from preserving 1D weights. Inspect the two line slopes for the channel effect and the vertical gap for the preservation effect. Their directions depend on the checkpoint and on activation quantization; the original C-W8 policy cannot be treated as a pure scaling-axis ablation.',
              'Results3/full_accuracy_20261019/accuracy.csv; controlled policies described in plan.json')
    storage=df(ACC/'accuracy_storage.csv')
    fig,axes=plt.subplots(1,2,figsize=(8.5,4.5),layout='constrained')
    markers={'dynamic_w8':'o','channel_w8':'s','dynamic_w16':'^'}
    model_colors=dict(zip(strong,[BLUE,GOLD,'#4e8178','#845b87']))
    for ax,codec in zip(axes,['bdi','fpc']):
        for key in strong:
            q=storage[(storage.model==key)&(storage.codec==codec)&storage.forward_policy.isin(markers)]
            for r in q.itertuples():ax.scatter(r.accuracy_drop_pp,r.weight_saving_vs_represented_bytes_percent,marker=markers[r.forward_policy],s=52,color=model_colors[key],edgecolors='white',linewidths=.4)
        ax.axhline(0,color=GRAY,lw=.7);ax.axvline(0,color=GRAY,lw=.7);ax.set(title=codec.upper(),xlabel='FP32 accuracy drop (percentage points)',ylabel='Additional weight saving (%)');ax.grid(alpha=.15)
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],marker='o',linestyle='',color=model_colors[k],label=NAMES[k]) for k in strong]
    handles += [Line2D([],[],marker=marker,linestyle='',color=GRAY,label=label) for marker,label in [('o','Tensor W8'),('s','Channel W8'),('^','Tensor W16')]]
    fig.legend(handles=handles,loc='outside upper center',ncol=4)
    graph('15 / ACCURACY AND STORAGE','Compression benefit depends on the represented policy',saved(fig,'N05_accuracy_storage'),
          'Four stronger baselines. Circles: tensor W8; squares: channel W8 with 1D preserved; triangles: tensor W16. Saving includes saved deltas at each policy/codec best measured width, relative to that representation.',
          'GoogLeNet and Inception combine substantial extra compression with small measured accuracy changes. Channel policies reduce that compression advantage, while ResNet18 and VGG16-BN show different codec behavior. Because precision and preserved populations differ, vertical distances are not reductions in complete deployed-model size. New ablation policies have no matched physical populations and are excluded.',
          'Results3/full_accuracy_20261019/accuracy_storage.csv')
    for kind in ['footprint','half_fit']:
        for key in KEYS:
            fig,axes=plt.subplots(2,2,figsize=(8.4,5.3),layout='constrained')
            configs=[('fp32','dynamic','FP32'),('int16','dynamic','INT16 / tensor'),('int8','dynamic','INT8 / tensor'),('int8','channel','INT8 / channel + FP32 1D')]
            population='all_including_unpadded_tails' if kind=='footprint' else 'complete_blocks'
            for ax,(rep,policy,title) in zip(axes.flat,configs):
                for codec,color,ls in [('bdi',BLUE,'-'),('fpc',GOLD,'--')]:
                    q=select(physical,model=key,representation=rep,policy=policy,accounting='packed',population=population,codec=codec).sort_values('logical_bytes')
                    values=q.encoded_plus_scale_directory_bytes/q.source_bytes if kind=='footprint' else q.fit_half
                    ax.plot(q.logical_bytes,values,marker='o',ms=4,color=color,ls=ls,label=codec.upper())
                ax.set_xscale('log',base=2);ax.set_xticks([16,32,64,128,256,512],['16','32','64','128','256','512'])
                ax.set(title=title,xlabel='Logical block width B (bytes)',ylabel='Packed + scales / source bytes' if kind=='footprint' else 'Complete blocks fitting B/2 (%)');ax.grid(alpha=.18)
                if kind=='footprint':ax.axhline(1,color=GRAY,ls=':',lw=.8)
                else:ax.set_ylim(-2,102)
            fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=2)
            if kind=='footprint':
                summary=[]
                for codec in ['bdi','fpc']:
                    q=select(physical,model=key,representation='int8',policy='dynamic',codec=codec,accounting='packed',population=population)
                    r=q.loc[q.saved_with_scales_percent.idxmax()]
                    summary.append(f"{codec.upper()} {r.saved_with_scales_percent:.2f}% at {int(r.logical_bytes)} B")
                analysis='Best measured dynamic INT8 saving including scales: '+ '; '.join(summary)+'. Larger blocks amortize overhead, while channel scale directories and retained 1D weights change the source population. These are scoped weight-data footprints, not complete deployment sizes.'
            else:
                q=select(physical,model=key,representation='int8',policy='dynamic',accounting='packed',population=population,logical_bytes=64).set_index('codec')
                analysis=f"At 64 B, dynamic INT8 half-fit is {q.loc['bdi','fit_half']:.2f}% under BDI and {q.loc['fpc','fit_half']:.2f}% under FPC. Larger widths can change complete-block coverage as small tensors become tails. Read these distributions alongside combined footprints, which retain all unpadded source bytes."
            if key not in strong:analysis+=' The weak FP32 baseline limits trained-model comparisons.'
            graph('16 / ALL-MODEL PHYSICAL WIDTHS',NAMES[key]+(' / weight footprint' if kind=='footprint' else ' / half-capacity coverage'),saved(fig,'N_width_'+kind+'_'+key),
                  'Six widths, 16-512 B, with separately measured BDI/FPC packed streams. The four panels preserve the labeled representation/policy. Footprints include unpadded tails and saved deltas; half-fit excludes tails. Footprint panel axes autoscale; half-fit panels share 0-100%.',
                  analysis,'Results3/weight_widths_all_models_20261019/tables/physical_sizes.csv')
    best=df(WIDTH/'tables/best_measured_widths.csv')
    fig,axes=plt.subplots(1,2,figsize=(8.5,4.7),layout='constrained')
    for ax,codec in zip(axes,['bdi','fpc']):
        q=best[(best.representation=='int8')&(best.policy=='dynamic')&(best.codec==codec)].set_index('model').loc[KEYS]
        bars=ax.barh(range(9),q.saved_with_scales_percent,color=[BLUE if v>=0 else GOLD for v in q.saved_with_scales_percent]);ax.set_yticks(range(9),[NAMES[k] for k in KEYS]);ax.invert_yaxis();ax.set(title=codec.upper(),xlabel='Saving including scales (%)',xlim=(-4,80));ax.axvline(0,color=GRAY,lw=.8)
        for j,r in enumerate(q.itertuples()):ax.text(max(0,r.saved_with_scales_percent)+1,j,f'{r.saved_with_scales_percent:.2f}% / {int(r.best_measured_width)} B',va='center',fontsize=7)
        ax.grid(axis='x',alpha=.15)
    graph('17 / BEST MEASURED WIDTHS','Two checkpoints dominate additional INT8 savings',saved(fig,'N06_best_int8'),
          'Per-tensor INT8, best measured packed weight footprint per codec over six widths. Labels give saving including delta bytes and selected width. Every tensor has the same represented bytes across widths.',
          'GoogLeNet and Inception produce 50.28%/62.73% BDI savings and 59.36%/71.34% FPC savings. The other checkpoints are much closer to raw size; ResNet18 reaches 7.32% with FPC. BDI prefers 16 B for the two highly compressible models, whereas FPC prefers 512 B. Baseline quality still limits five models.',
          'Results3/weight_widths_all_models_20261019/tables/best_measured_widths.csv')

def additional_graphs():
    audit=js(AUDIT/'audit.json');sig=js(AUDIT/'parameter_audit.json');diag=df(AUDIT/'training_diagnostics.csv')
    counts={}
    for r in sig['rows']:
        if r['default'] is None:continue
        category='GRN gamma / beta' if '.grn.' in r['tensor'] else ('Biases' if r['tensor'].endswith('.bias') else 'Normalization weights')
        counts[category]=counts.get(category,0)+int(r['exactly_default'])
    fig,axes=plt.subplots(1,2,figsize=(8.5,4),layout='constrained');ax=axes[0]
    bars=ax.barh(list(counts),list(counts.values()),color=GOLD);ax.bar_label(bars,padding=4);ax.set(xlim=(0,70),xlabel='Tensors exactly at constructor default')
    ax=axes[1];bars=ax.bar(range(4),diag.accuracy_percent,color=BLUE);ax.set_xticks(range(4),['Original\nCIFAR','Alt. CIFAR\nstd','ImageNet','[0,1]']);ax.bar_label(bars,fmt='%.2f',padding=3);ax.axhline(10,color=GRAY,ls='--');ax.set(ylim=(0,15),ylabel='Training diagnostic accuracy (%)')
    graph('18 / CONVNEXT CHECKPOINT','Initialization defaults and input checks',saved(fig,'N07_checkpoint_markers'),
          'Left: exact default-value checks, 99 tensors in total. Right: four input conventions on the same 256 fixed training images; the alternatives are hypotheses, not recovered training provenance.',
          'Every checked affine/GRN tensor retains its constructor default. Changing input normalization leaves accuracy at 7.81-10.55%, so these tests do not identify a useful trained baseline. Together with exact loading and forward checks, the evidence points to checkpoint quality or missing training provenance as the next dependency.',
          'Results3/convnext_checkpoint_audit_20261020/parameter_audit.json and training_diagnostics.csv')
    cm=np.asarray(audit['fp32_test']['confusion_matrix']);fig,ax=plt.subplots(figsize=(7.5,5.2),layout='constrained')
    classes=['Plane','Car','Bird','Cat','Deer','Dog','Frog','Horse','Ship','Truck'];im=ax.imshow(cm/10,cmap='Blues',vmin=0,vmax=60)
    for i in range(10):
        for j in range(10):ax.text(j,i,f'{cm[i,j]/10:.1f}',ha='center',va='center',fontsize=7,color='white' if cm[i,j]>350 else INK)
    ax.set_xticks(range(10),classes,rotation=45,ha='right');ax.set_yticks(range(10),classes);ax.set(xlabel='Predicted class',ylabel='True class');fig.colorbar(im,ax=ax,label='Images within true class (%)')
    graph('19 / CONVNEXT FRESH BASELINE','The 8.03% failure is reproduced image by image',saved(fig,'N08_convnext_confusion'),
          'Fresh FP32 inference on all 10,000 CIFAR-10 test images; each true class contains 1,000 examples. Cells are row percentages. All predictions match the historical baseline.',
          'The classifier frequently predicts frog, cat and horse rather than tracking the diagonal. Only 803 predictions are correct. This is a reproducible weak-checkpoint result before quantization; a small quantization drop from it is not evidence of useful accuracy preservation. A trained checkpoint and recipe are still required.',
          'Results3/convnext_checkpoint_audit_20261020/audit.json')
    replay=df(VAL/'tables/legacy_same_source.csv')
    fig,axes=plt.subplots(1,2,figsize=(8.5,4.4),layout='constrained')
    for ax,metric,lab in [(axes[0],'bytes','Returned / emitted bytes (MiB)'),(axes[1],'half_fit_percent','Complete blocks fitting 32 B (%)')]:
        q=select(replay,policy='dynamic',codec='fpc').set_index('model').loc[['googlenet','inception_v3']]
        a=q['legacy_'+metric]/(2**20 if metric=='bytes' else 1);b=q['packed_'+metric]/(2**20 if metric=='bytes' else 1)
        ax.bar(np.arange(2)-.18,a,.36,label='Legacy estimate',color=GOLD);ax.bar(np.arange(2)+.18,b,.36,label='Physical packed',color=BLUE);ax.set_xticks(range(2),['GoogLeNet','Inception v3']);ax.set(ylabel=lab);ax.legend(fontsize=8);ax.grid(axis='y',alpha=.15)
    graph('20 / EXACT-SOURCE REPLAY','Codec versions change more than metadata',saved(fig,'N09_same_source_replay'),
          'Unchanged legacy FPC estimator and the validated physical implementation receive identical dynamic INT8 complete 64 B source blocks. Source populations are matched before comparison.',
          'For Inception, the legacy return sums to 10,870,263 B versus 6,355,660 actually emitted packed bytes, while half-fit rises from 71.01% to 73.69%. Format and algorithm differences, including zero runs, are material. These columns cannot be reconciled by adding a constant metadata allowance.',
          'Results3/validated_20261014/tables/legacy_same_source.csv')
    pred=df(VAL/'tables/prediction.csv')
    fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
    for j,method in enumerate(['global','layer','region_1024']):
        vals=[]
        for key in ['googlenet','inception_v3']:
            q=select(pred,model=key,role='weights',representation='int8',policy='dynamic',codec='bdi',method=method)
            vals.append(float(q.brier.iloc[0]))
        ax.bar(np.arange(2)+(j-1)*.23,vals,.23,label=method,color=[GRAY,GOLD,BLUE][j])
    ax.set_xticks(range(2),['GoogLeNet','Inception v3']);ax.set(ylabel='Held-out Brier score (lower is better)');ax.legend();ax.grid(axis='y',alpha=.15)
    graph('21 / WEIGHT LOCATION PREDICTION','Layer identity explains most of the predictive gain',saved(fig,'N10_weight_prediction'),
          'Dynamic INT8/64 B weights under BDI. Held-out indices are 4 modulo 5; global/layer/1,024-block-region probabilities use the remaining indices in the same tensors.',
          'Brier falls from 0.2489 to 0.1303 using layer identity in GoogLeNet, and from 0.2347 to 0.0926 in Inception. Regions add a smaller improvement. This is within-checkpoint interpolation; it has not established transfer to unseen trained seeds or real memory placement.',
          'Results3/validated_20261014/tables/prediction.csv')
    near=df(VAL/'tables/near_duplicates.csv');q=select(near,role='weights',representation='int8',policy='dynamic').set_index('model')
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.8),layout='constrained');keys=[k for k in KEYS if k in q.index]
    for ax,col,label in [(axes[0],'mean_normalized_hamming','Mean differing bits / all compared bits'),(axes[1],'at_most_5pct_bit_difference_percent','Adjacent pairs within 5% bit difference (%)')]:
        ax.barh([NAMES[k] for k in keys],q.loc[keys,col],color=BLUE);ax.invert_yaxis();ax.set(xlabel=label);ax.grid(axis='x',alpha=.15)
    graph('22 / APPROXIMATE REDUNDANCY','Adjacent similarity is a diagnostic, not a storage format',saved(fig,'N11_adjacent_similarity'),
          'Dynamic INT8/64 B complete weight blocks. Deterministically strided adjacent candidates, bounded at 1,024 pairs per tensor/input. Exact candidate counts are retained in the source CSV.',
          'The differences reflect local similarity in represented source bytes under a bounded candidate rule. High similarity can motivate reference or delta coding, but these measurements neither search all pairs nor include a reference directory, lookup cost or encoded delta format. No deduplication saving is claimed.',
          'Results3/validated_20261014/tables/near_duplicates.csv')

def capacity_cdf_graphs():
    from capacity_cdf import generate,output_paths
    track(OUT/'capacity_cdf.py')
    # Retain the previously published 256/512 figure numbers; append 64/128.
    for pair in [(256,512),(64,128)]:
        data,validation=generate(pair)
        suffix,hist_file,validation_file=output_paths(pair)
        track(hist_file);track(validation_file)
        for path,digest in validation['source_files'].items():SOURCES[path]=digest
        summary=pd.DataFrame(validation['rows'])
        for width in pair:
            for start in range(0,9,3):
                group=KEYS[start:start+3]
                statements=[]
                for key in group:
                    q=summary[(summary.model==key)&(summary.logical_bytes==width)&(summary.accounting=='packed')].set_index('codec')
                    statements.append(f"{NAMES[key]}: {q.loc['bdi','fit_half_percent']:.2f}% BDI / {q.loc['fpc','fit_half_percent']:.2f}% FPC")
                analysis='Packed-stream coverage at half capacity ('+str(width//2)+' B): '+ '; '.join(statements)+f'. The final jumps include RAW streams at {width+1} B packed and {width+7} B framed, making format overhead visible. Curves describe these saved checkpoints; weak baselines retain their quality limitations.'
                graph(f'23B / PHYSICAL CAPACITY AT {pair[0]} AND {pair[1]} B',f'Physical capacity CDFs / B = {width} B / group {start//3+1}',
                      FIG/f'physical_capacity_cdf_B{width}_group{start//3+1}.svg',
                      f'Exact empirical CDFs of all complete INT8 per-tensor dynamic weight blocks at B={width} B. Solid: packed; dashed: framed; dotted: explicit one-byte fallback. Blue: BDI; gold: FPC. Gray guides: B/2 and B. Tails, scales and external directories are excluded.',
                      analysis,f'Verified saved stream lengths; tables/physical_capacity_histograms_{suffix}.csv; qa/{validation_file.name}')

CUSTOM = {
 'V01_physical_distributions':'Physical format overhead changes the entire capacity curve. Inception reaches 62.22% BDI half-fit while ConvNeXt reaches only 0.06% in this INT8/64 B population. RAW blocks can occupy 65 B packed or 71 B framed, so capped legacy curves understate capacity at the raw boundary.',
 'V02_extended_widths':'For CCT and MobileNetV4, larger blocks bring total packed bytes closer to raw bytes by amortizing format costs. Complete-block half-fit does not improve in parallel. Small tensors moving into tails change coverage denominators, and the later all-model sweep extends this finding without changing these historical measurements.',
 'V03_accuracy':'These historical 1,000-image evaluations suggested small quantization differences for GoogLeNet and Inception, while ConvNeXt was already weak at FP32. The full-test matrix earlier in this report supersedes the coverage limitation; these subset results remain useful for calibration and policy provenance.',
 'V04_spatial_maps':'Block sizes vary in contiguous tensor order. The selected maps deliberately highlight high fit-class variation rather than a random tensor. Layer structure and runs can inform a candidate policy, but this logical ordering alone provides no address placement, lifetime or traffic evidence.',
 'V05_activation_stability':'GoogLeNet has many stable half-fit positions, while the selected Inception late-BN positions change class across inputs. Position-based prediction improves held-out Brier in those scoped populations. ConvNeXt positions never half-fit here, so the zero error is a constant-class result rather than evidence of predictive benefit.',
 'V06_redundancy_and_structure':'Dynamic INT8 GoogLeNet and Inception contain many repeated blocks, and higher zero fractions are associated with half-fit. These are associations in represented source bytes. No reference format is implemented, so exact duplicates remain charged their ordinary BDI/FPC stream costs.',
 '01_size_histograms':'The large spike at the raw-size boundary and the smaller compressed body describe different behaviors. Capped estimators cannot reveal physical expansion above that boundary. Model mixtures and raw spikes should be retained when interpreting a single pooled percentile.',
 '02_empirical_cdfs_weights':'Weight coverage changes with representation and width, and the final jump includes capped raw returns. These are historical size estimates rather than emitted streams. The later physical sweep provides the appropriate evidence for capacity and overhead claims.',
 '02_empirical_cdfs_outputs':'FP32-forward output captures have different compression distributions from weights. These activation observations are scoped to the recorded inputs and hooks, with capped size semantics. They do not measure quantized-network activation traffic or native integer deployment.',
 '03_capacity_coverage_int8':'A pooled average hides wide differences among the nine saved checkpoints and the three original widths. Relative-capacity coverage is a more informative description of the distribution. The final cells at raw capacity still inherit the cap applied by the legacy estimator.',
 '03b_quantization_vs_compression':'Reducing an element from 32 bits to 8 or 16 bits changes the represented raw size before a codec is applied. Additional codec saving should therefore use that representation as its denominator. A joint accuracy and whole-model deployment comparison needs further accounting.',
 '04_model_size_categories':'The model distributions are visibly distinct, so a nine-model block-weighted mixture is not a universal architecture property. Counts are for these saved checkpoints; five now have near-chance FP32 baselines, which further limits trained-model interpretations.',
 '05_layer_percentiles':'Difficult and highly compressible layers can coexist within a model. The selected layers highlight that variation rather than forming an unbiased average. Percentiles are capped estimates; the appendix physical atlas uses actual packed bytes for its separately measured layers.',
 '06_paired_codec_wins':'Win frequency and byte advantage answer different questions: many small wins need not outweigh fewer large wins. Each codec receives the same represented block. These historical comparisons should not be pooled with validated physical comparisons from a different implementation.',
 '07_capacity_and_tail_sizes':'Conditioning on successful compression removes the raw-size spike and exposes the compressed body. This helps describe successful blocks but overstates coverage if read as a whole-population statistic. Preserve the compressing fraction alongside conditional percentiles.',
 '08_sparsity_and_role_comparison':'Greater represented sparsity is associated with stronger compression in parts of the dataset, especially dynamic INT8 weights. It does not determine the result by itself: patterns, scale policy and tensor role matter. Accuracy must be measured independently of sparsity.',
 '09_raw_block_concentration':'A layer can have a high raw-block rate but contribute few raw blocks if it is small. Count-weighted contribution identifies where the observed difficult-block volume originates. Neither rate nor volume alone establishes peak live memory or bandwidth demand.',
 'S01_aggregation_sensitivity':'Block-weighted and model-balanced summaries answer different questions because checkpoints and tensors have different sizes. Divergent curves show how a large population can dominate the mixture. Comparisons should state the weighting instead of presenting one pooled average as universal.',
 'S05_activation_input_variability':'Aggregate saving varies across the observed input images. These totals do not preserve exact block-position stability. The validated matched-position study adds that information on a smaller explicitly selected activation population.',
 'S06_smoke_encoded_accounting':'The smoke pipeline visibly accounts for canonical versus serialized overhead and permits expansion. This validates software contracts in a bounded ResNet18 sample. It does not extend physical coverage to the complete nine-model activation population.',
 'S09_model_findings_summary':'Compressing fraction, half-fit, byte saving and raw fraction are distinct summaries and can rank models differently. Retaining all four avoids reducing a distribution to one favorable statistic. Interpret these as historical capped estimates for the saved checkpoints.',
}

def legacy_graphs():
    collected=[];seen=set()
    for name in ['report_professor','report_professor_supplement']:
        soup=BeautifulSoup(track(OLD/(name+'.html')).read_text(encoding='utf-8'),'html.parser')
        for section in soup.select('.report-page'):
            for f in section.select('figure'):
                links=[a['href'] for a in f.select('a[href]') if a['href'].endswith('.svg')]
                if not links:continue
                stem=Path(links[0]).stem
                if stem in seen:continue
                seen.add(stem)
                title=f.find('h3').get_text(' ',strip=True)
                title=re.sub(r'^Figure\s+[^.]+\.\s*','',title)
                cap=f.find('figcaption')
                cap=BeautifulSoup(str(cap),'html.parser')
                for x in cap.select('.source'):x.decompose()
                method=re.sub(r'^Figure\s+[^.]+\.\s*','',cap.get_text(' ',strip=True))
                collected.append((stem,title,method))
    # Physical main findings first, historical estimator figures next, full atlases last.
    order=lambda item: (2 if item[0].startswith(('VS_layers','S10_layers')) else 0 if item[0].startswith('V0') else 1)
    tail_added=False
    for stem,title,method in sorted(collected,key=order):
        if order((stem,title,method))>0 and not tail_added:
            tail_compression_section();tail_added=True
        smoke=stem=='S06_smoke_encoded_accounting'
        physical=stem.startswith(('V0','VS_layers')) or smoke
        atlas=stem.startswith(('VS_layers','S10_layers'))
        section='23 / VALIDATED PHYSICAL FINDINGS' if physical else '24 / HISTORICAL CAPPED ESTIMATES'
        if smoke:section='24B / PHYSICAL CODEC SMOKE'
        if atlas:section='25 / COMPLETE RECORDED LAYER ATLASES'
        analysis=CUSTOM.get(stem)
        if analysis is None:
            if stem.startswith('VS_layers'):
                analysis='Layer-level physical half-fit varies across the recorded selected weight tensors. Values are actual packed sizes for the labeled representation/codec populations; a tail cell has no complete block and must not be read as zero coverage. These complete layer chunks describe the validated scope, not every representation at every model.'
            elif stem.startswith('S10_layers'):
                analysis='This atlas retains every recorded layer in its labeled chunk, showing where the legacy distribution changes within a model. Registration order is not a physical address or execution trace. The estimated/capped values remain separate from the validated physical layer atlas.'
            elif 'codec_categories' in stem:
                analysis='Category frequencies depend on the codec-specific pattern denominator. A BDI mode count and an FPC word-pattern count do not describe the same statistical unit. Use them to diagnose the corresponding implementation, rather than compare raw category percentages across codecs.'
            elif 'histograms' in stem:
                analysis='The raw-size spike dominates parts of the distribution, while the conditional compressed body exposes smaller streams. This is a historical capped-estimator population. The current physical experiments are needed to quantify expansion and actual metadata at the raw boundary.'
            elif 'coverage' in stem or 'cdfs' in stem:
                analysis='Coverage differs by model, representation and logical width. A larger capped raw fraction produces a steep final jump. These historical curves retain broad model coverage, while the later physical-size study provides emitted-byte accounting for its separately defined source populations.'
            else:
                analysis='The figure describes the labeled historical population and accounting basis. Its distributions should be read with the corresponding block counts and representation, and should not be merged with the later physical codec versions.'
        # Keep graph methods concise; full source methodology is supplied earlier.
        if len(method)>720:
            sentences=re.split(r'(?<=[.!?])\s+',method);method=' '.join(sentences[:4])
        if not physical:method='Historical capped-estimator evidence. '+method
        if stem=='V03_accuracy':method='Historical 1,000-image subset; full-test results appear earlier. '+method
        source='Results2/phase1_smoke_v2; professor_report/tables/phase1_smoke_block_evidence.csv' if smoke else ('Results3/validated_20261014/tables; prior professor report' if physical else 'Results/bdi_fpc; professor_report/tables; preserved historical figures')
        graph(section,title,OLD/'figures'/(stem+'.svg'),method,analysis,source,tall=atlas)
        if stem=='V01_physical_distributions':capacity_cdf_graphs()

def appendix(inventory,acc):
    for start in range(0,len(inventory),10):
        rows=[]
        for r in inventory[start:start+10]:
            rows.append([r['folder'],r['state'],r['scope'],r['kind']])
        page('26 / COMPLETE RUN DIRECTORY REGISTER','Recorded runs and software checks',table(['Directory','Recorded state','Scope','Role'],rows)+
             p('A completed manifest records a completed software run within its configuration. Smoke runs and reporting copies are not independent scientific replications. This register includes discovered run folders in Results, Results2 and Results3; raw data are preserved in their original locations.'))
    page('27 / COMPLETED VS REMAINING','What the evidence supports next',
         table(['Question','Current evidence','Remaining experiment'],[['All-model weight widths','216 complete configs; physical size and scales','Native deployment-container overhead if required'],['Full-test quantization accuracy','99 complete forward policies; final predictions checked','Native integer graph/kernels and actual activation traces'],['Checkpoint quality','Five near-chance FP32 baselines; ConvNeXt audit','Trained files, recipes and provenance; evaluate new identities'],['Activation physical sizes','Scoped 100-input captures at selected locations','Remaining models, broader locations and six widths'],['Location predictors','Within-tensor and held-out-input results','New trained seeds and disjoint workloads'],['Storage from duplicates','Exact/adjacent redundancy measured','Implemented reference/delta format and full accounting'],['Hardware benefit','No measured lifetime/traffic/energy trace','Allocation/overflow replay, access traces and hardware evaluation']])+
         p('The all-model weight extension and full-test forward matrix close important coverage gaps in the old report. They do not validate checkpoint training history or establish integer inference performance. The ConvNeXt investigation is complete as an audit; a useful trained baseline remains unresolved.'))
    page('28 / REPRODUCTION','Commands and source map',
         p('Run from the workspace with the existing Python dependencies. Set <code>PYTHONPATH</code> to the absolute <code>.analysis_deps</code> directory. These commands are documented experiment entry points; building this report does not execute them.')+
         '<pre>python -m compression_analysis.validated_experiments\npython -m compression_analysis.validated_analysis\npython -m compression_analysis.verify_validated_results\npython -m compression_analysis.weight_width_sweep --models all\n  --output Results3/weight_widths_all_models_20261019\npython -m compression_analysis.verify_weight_width_sweep\n  --output Results3/weight_widths_all_models_20261019\npython -m compression_analysis.full_accuracy\npython -m compression_analysis.checkpoint_audit</pre>'+
         p('The validated README specifies the separate activation, channel, accuracy and exact-source replay invocations. Do not treat the first default validated command as the entire experiment matrix. All immutable plans are the authoritative source for exact checkpoint and dataset populations.')+
         table(['Report artifact','Purpose'],[['experiments_report_v2.html','Self-contained readable report; vector graphs embedded'],['experiments_report_v2.pdf','Paginated edition with identical figure analyses'],['figure_index.json','Figure number, page and source mapping'],['source_inventory.json','SHA-256 of source files and reused assets'],['tables/','CSV evidence copied without changing original data'],['qa/','Prediction checks, PDF layout and rendered-page review'],['build_report.py / export_pdf.cjs','Rebuild report, figures, PDF and page previews']]))
    # Figure index with page numbers is also printed for offline navigation.
    for start in range(0,len(FIGURES),22):
        page('29 / FIGURE INDEX','Graphs and page references',table(['Figure','Graph','Page'],[[f['number'],f['title'],f['page']] for f in FIGURES[start:start+22]]))

def tail_compression_section():
    """Integrate exact physical tail analysis and its provenance into the report."""
    import tail_analysis as tail
    validation=OUT/'qa/tail_analysis_validation.json'
    if not validation.exists() or js(validation)['source_files'].get('experiments_report_v2/tail_analysis.py')!=tail.sha(Path(tail.__file__)):
        tail.main()
    evidence=js(validation)
    for path,digest in evidence['source_files'].items():
        source_key=str(Path(path))
        if source_key in SOURCES and SOURCES[source_key]!=digest:raise ValueError('Conflicting tail source identity '+path)
        SOURCES[source_key]=digest
    for path,digest in evidence['outputs'].items():
        if tail.sha(ROOT/path)!=digest:raise ValueError('Tail output changed '+path)
        SOURCES[str(Path(path))]=digest
    d=pd.read_csv(tail.DEST/'percentiles.csv');loc=pd.read_csv(tail.DEST/'layer_tail_locations.csv')
    causes=pd.read_csv(tail.DEST/'tail_causes.csv');worst=pd.read_csv(tail.DEST/'worst_blocks.csv')
    full=d[d.population=='complete_blocks'];rare=full[full.p999_to_max_bytes>0].sort_values('p999_to_max_bytes',ascending=False)
    resolved=full[full.p999_resolves_below_max]
    section='23C / WORST CASE AND TAIL COMPRESSION'
    page(section,'Is the worst size actually rare?',
         p(f'This analysis reuses {evidence["configurations"]} completed scientific configurations and {evidence["source_blocks"]:,} saved block observations. Both codecs and all three physical formats yield {len(d):,} nonempty populations. Referenced weight runs appear once; scoped activation captures supplement the complete all-model weight matrix.')+
         p(f'P99.9 equals MAX in {int((full.p999_to_max_bytes==0).sum()):,} of {len(full):,} complete-block populations. A positive last gap occurs in {len(rare):,}. The maximum can be a common RAW-size state; its observed frequency ranges from {full.max_frequency_percent.min():.6g}% to {full.max_frequency_percent.max():.6g}%. A maximum tied by many blocks should not be described as a rare outlier.')+
         p(f'{len(resolved):,} populations have enough observations for the P99.9 rank to lie below the final observation. Among those, {int((resolved.p999_to_max_bytes==0).sum()):,} still have P99.9 = MAX. This separates genuine tied-tail behavior from equality forced by fewer than 1,000 observations.')+
         p('The question has three parts: how far typical size lies below the maximum, how frequently the maximum occurs, and which tensors contribute those blocks. Exact histograms, maximum tie counts, mode/structure cohorts and source-location tables preserve all three.')+
         table(['Statistic','Definition / denominator'],[['P50 / P90 / P95 / P99 / P99.9 / MAX','Nearest-rank integer physical bytes: sorted observation ceil(n*p). P99.9 uses exact 999/1000.'],['Complete blocks','Valid source bytes equal logical width; each model/role/policy/width/codec/format separate.'],['Partial tails','Separate unpadded population; ratios use actual valid bytes. Percentiles can mix different valid lengths.'],['Strict exceptional tail','Size > P99.9; inclusive P99 cohorts can include a large tied RAW spike.'],['Resolution limit','With fewer than 1,000 observations nearest-rank P99.9 must equal MAX. Exported explicitly.']])+ 
         p('These are empirical populations from saved checkpoints and inputs. Percentiles do not guarantee unseen workload coverage. population_coverage lists every configuration, including n=0 and undefined percentiles for empty populations. Historical capped estimators, different-version smoke studies, synthetic data and incomplete shards are excluded.'))
    rows=[]
    examples=rare if len(rare) else full.sort_values('p50_to_max_bytes',ascending=False)
    for r in examples.head(8).itertuples():rows.append([NAMES.get(r.model,r.model),f'{r.representation}/{r.policy}',r.logical_bytes,f'{r.codec}/{r.accounting}',f'{r.p50}/{r.p999}/{r.max}',f'{r.max_frequency_percent:.5g}%'])
    page(section,'The final gap versus the typical block',
         table(['Model','Representation / policy','B','Codec / format','P50 / P99.9 / MAX (B)','MAX frequency'],rows or [['All populations','','','','P99.9 = MAX','']])+
         p(('Rows show the eight largest positive complete-block P99.9-to-MAX gaps. ' if len(rare) else 'No complete-block population has a positive P99.9-to-MAX gap. Rows instead show the largest P50-to-MAX differences. ')+ 'Distinct physical formats of the same sources are separate rows, not independent model replications. The exported percentile table contains every population, counts and all requested percentile levels.')+
         p('A zero final gap can coexist with a large P50-to-MAX difference. It means the 99.9% capacity threshold already reaches the worst observed size. When MAX is frequent, shrinking a slot requires accepting a larger overflow fraction than 0.1%. When a nonzero last gap occurs, compare its byte saving to the entire overflow storage cost.')+
         p('RAW is a legal candidate in both encoders, which bounds packed streams by valid length plus one byte. Frames can reach valid length plus seven bytes. Expansion can therefore come from ordinary headers on incompressible blocks. The format contract prevents unbounded emitted-size outliers even when source entropy or codec pattern matches differ strongly.'))
    # Readable cross-model percentile tables retain the separate codec and format.
    for codec in ('bdi','fpc'):
        selected=full[(full.role=='weights')&(full.representation=='int8')&(full.policy=='dynamic')&(full.logical_bytes==64)&(full.codec==codec)&(full.accounting=='packed')]
        page(section,f'All nine models / {codec.upper()} packed / INT8 / 64 B',
             table(['Model','n','P50','P90','P95','P99','P99.9','MAX','MAX %'],[[NAMES[r.model],f'{r.n:,}',r.p50,r.p90,r.p95,r.p99,r.p999,r.max,f'{r.max_frequency_percent:.2f}'] for r in selected.itertuples()])+
             p('Physical emitted bytes; per-tensor dynamic weights and complete blocks only. This comparison fixes representation, policy, width, codec and format. Other widths, FP32, INT16, channel policy, activations and all partial-tail populations have their own CSV and Parquet rows.')+
             p('Five supplied checkpoints have near-chance FP32 classifier baselines. These size distributions describe those files; claims about useful trained-model compression must retain checkpoint identity and quality. The channel policy separately preserves 1D weights in FP32, so experiment representation alone does not identify every tensor dtype.'))
    page(section,'What is payload, and what is overhead?',
         table(['Format','Payload','Metadata','Alignment'],[['Packed','Recorded payload; BDI base and deltas included','Mode/prefix + BDI selectors','Recorded final byte-alignment bits'],['Framed','Same recorded payload','Existing 56-bit header plus in-body prefixes/selectors; canonical mode replaced','Body alignment derived from saved counts'],['Fallback RAW','Actual valid source bytes','One flag byte','None'],['Fallback compressed','Canonical payload','Canonical metadata + one flag byte','Canonical alignment']])+ 
         p('Every saved row is checked for payload + metadata + alignment = emitted physical bits. Frame wrapper bits are also reconciled to the recorded canonical/frame difference. No zero padding is charged to unpadded tails. External length/shape directories, quantization scales, allocator alignment, pointers and ECC remain outside these per-block streams.')+
         p('The tail-causes export compares blocks at or below P50, at or above P99, strictly above P99.9, and every MAX tie. Each mode records its population and conditional zero fraction, byte entropy, unique values, repeated words and small-delta fraction. These describe associations; recorded RAW selection directly establishes the chosen encoding, while entropy by itself does not prove why every candidate failed.')+
         p('A short tail can have a high encoded/source ratio and a small absolute cost. The worst-block export therefore includes two rankings: absolute physical size and expansion factor. The compression ratio column is source/encoded; the expansion factor is its reciprocal.'))
    page(section,'Tail length can prevent a compressed mode',
         p('The recorded FPC implementation attempts its compressed 32-bit-word patterns only when valid source length is divisible by four. An unpadded tail of another length takes RAW regardless of its byte entropy. BDI base/delta modes likewise require divisibility by their base width; all-zero mode has a separate rule.')+
         p('tail_length_effects.csv/parquet groups every partial-tail population by its exact valid length, preserving expansion count, physical byte total, mean extra bytes and maximum expansion factor. Divisibility columns identify these mode constraints without padding the source or rerunning a codec.')+
         p('This makes two different causes visible: values that do not fit a legal pattern, and source lengths for which that pattern is unavailable. Coalescing short tails could make more patterns legal and amortize headers, but it would change the format and access granularity. That opportunity needs an implemented format with directory and decode costs.')+
         table(['Accounting question','Correct interpretation'],[['Large tail expansion factor','Use actual valid bytes as denominator, then inspect absolute extra bytes.'],['FPC non-word-aligned tail','RAW is structurally required by the recorded implementation.'],['Tail percentile across one configuration','May mix several valid lengths; inspect tail_length_effects for a fixed-length comparison.'],['Whole tensor/model capacity','Add complete and tail byte totals, saved scales and required external metadata separately.']]))
    expanded_modes=causes[(causes.role=='weights')&(causes.population=='complete_blocks')&(causes.logical_bytes==64)&
                          (causes.representation=='int8')&(causes.policy=='dynamic')&(causes.codec=='fpc')&
                          causes.model.isin(['googlenet','inception_v3'])&(causes.cohort=='expanded_complete')]
    rows=[]
    for (key,model,fmt),s in expanded_modes.groupby(['key','model','accounting'],sort=False):
        nn=full[(full.key==key)&(full.codec=='fpc')&(full.accounting==fmt)].n.iloc[0]
        raw=s.codec_mode.isin(['raw','fallback_raw'])
        rows.append([NAMES[model],fmt,f'{100*s.loc[raw,"count"].sum()/nn:.4f}',
                     f'{100*s.loc[~raw,"count"].sum()/nn:.4f}',f'{100*s["count"].sum()/nn:.4f}'])
    framed_google=expanded_modes[(expanded_modes.model=='googlenet')&(expanded_modes.accounting=='framed')&(expanded_modes.codec_mode=='fpc')]
    framed_google_count=int(framed_google['count'].sum())
    page(section,'A compressed mode can still expand after framing',
         table(['Model','FPC format','RAW expansion / all blocks %','Compressed-mode expansion / all blocks %','Total expansion %'],rows)+
         p('Complete 64 B INT8 tensor-policy weight blocks. A compressed canonical stream can save fewer bytes than the frame header costs. These are real physical expansion cases even though the internal codec mode is compressed. The expansion cohort separates those cases from RAW storage.')+
         p(f'For example, {framed_google_count:,} GoogLeNet blocks select FPC compressed mode and nevertheless exceed 64 B when framed. Their payload and pattern savings do not offset physical frame cost. Packed, framed and fallback have different expansion populations, so a mode count alone is insufficient for storage planning.')+
         p('The expanded_complete cohort in tail_causes provides mode counts, exact bit components and structural associations for every complete-block population. Tail expansion uses actual valid lengths and remains exact in source_histograms and tail_length_effects; mixed tail lengths are not assigned a feature cohort using logical width.'))
    examples=causes[(causes.role=='weights')&(causes.population=='complete_blocks')&(causes.logical_bytes==64)&
                    (causes.representation=='int8')&(causes.policy=='dynamic')&(causes.accounting=='packed')&
                    causes.model.isin(['googlenet','inception_v3','convnextv2_nano','vgg16_bn'])&
                    causes.cohort.isin(['typical_le_p50','maximum'])]
    rows=[]
    for (model,codec,cohort),s in examples.groupby(['model','codec','cohort'],sort=False):
        nn=s['count'].sum()
        rows.append([NAMES[model],codec.upper(),'MAX' if cohort=='maximum' else '<= P50',
                     f'{100*s.loc[s.codec_mode=="raw","count"].sum()/nn:.2f}',
                     f'{(s.exact_zero_percentage_mean*s["count"]).sum()/nn:.2f}',
                     f'{(s.byte_entropy_mean*s["count"]).sum()/nn:.2f}'])
    # Eight rows per page keep the conditional comparison legible in the PDF.
    for start in range(0,len(rows),8):
        page(section,'Typical patterns versus maximum-size patterns',
             table(['Model','Codec','Cohort','RAW %','Mean zeros %','Byte entropy (bits)'],rows[start:start+8])+
             p('Complete 64 B INT8 per-tensor dynamic weight blocks, packed format. Each cohort is conditional within its own model and codec. <= P50 includes every tie at the median; MAX includes all maximum ties. Means weight blocks within the cohort, and are descriptive associations.')+
             p('The RAW percentage gives direct evidence of the selected codec state. Zero fraction and byte entropy describe represented source bytes. A large difference from the typical cohort suggests which source patterns accompany the worst state, but does not isolate a causal effect of quantization, training, or a codec candidate.')+
             p('When the median itself lies on the RAW spike, <= P50 can contain most or all blocks. Such a comparison describes broad incompressibility rather than a rare tail. Every cohort denominator and mode is exported in tail_causes.csv/parquet.'))
    concentration=pd.read_csv(tail.DEST/'location_concentration.csv')
    cc=concentration[(concentration.role=='weights')&(concentration.population=='complete_blocks')&
                     (concentration.logical_bytes==64)&(concentration.representation=='int8')&
                     (concentration.policy=='dynamic')&(concentration.accounting=='packed')&(concentration.codec=='bdi')]
    page(section,'Do maxima concentrate beyond tensor volume?',
         table(['Model','Largest contributor tensor (shortened)','MAX share %','Block share %','Relative concentration'],
               [[NAMES[r.model],r.top_max_tensor[:32],f'{r.top_tensor_max_share_percent:.2f}',f'{r.top_tensor_population_share_percent:.2f}',f'{r.top_tensor_max_lift:.2f}x'] for r in cc.itertuples()])+
         p('BDI packed, complete 64 B INT8 tensor-policy weights. The largest contributor is the tensor supplying the most maximum-size blocks. Relative concentration divides its share of all maxima by its share of all blocks. Near 1x is consistent with volume-driven concentration; larger values identify a disproportionate contribution.')+
         p('The complete layer export also includes every other tensor, its maximum rate, strict above-P99.9 count and expansion count. Source histograms retain sample IDs for the scoped activation populations. The default and late-BN activation selection scopes overlap; they remain separate configurations and are never summed as independent evidence.'))
    # Include concrete source identities without overflowing the page with full tensor strings.
    chosen=worst[(worst.ranking=='compressed_bytes')&(worst['rank']==1)&(worst.population=='complete_blocks')&(worst.accounting=='packed')].sort_values(['logical_bytes','compressed_bytes'],ascending=False).drop_duplicates('model').head(6)
    rows=[[NAMES[r.model],r.tensor[:35],r.block_index,f'{r.original_bytes}/{r.compressed_bytes}',f'{r.compression_ratio:.4f}',r.codec.upper()+' / '+r.codec_mode] for r in chosen.itertuples()]
    page(section,'Trace the worst blocks to their tensors',
         table(['Model','Tensor (shortened)','Block index','Source / encoded B','Ratio','Codec / mode'],rows)+
         p('Examples are deterministically ranked by physical size, then source ID and block index. Full identities, layer type, experiment and tensor representation, policy, logical width, input ID, source hash, byte offset, mode and bit components are retained in worst_blocks.csv/parquet. Ten absolute-size examples and ten expansion examples are exported per nonempty population; rankings may overlap.')+
         p('All MAX ties are counted exactly. Exported source histograms preserve the full frequency by tensor/input and size; the example table deliberately does not duplicate millions of equal-size maxima. A block index is local to its tensor/input and width, and must be used with the other identity fields.')+
         p('Layer tables compare maximum rate with maximum share and layer population share. A large tensor can contribute many difficult blocks simply because it is large. Scoped activation tables additionally report observed input counts and how many inputs contain MAX blocks. These recorded input locations support further validation; they do not establish performance on disjoint inputs.'))
    expanded=worst[(worst.ranking=='expansion_factor')&(worst['rank']==1)&
                   (worst.population=='unpadded_tails')&(worst.accounting=='framed')].sort_values('expansion_factor',ascending=False).drop_duplicates('model').head(6)
    page(section,'Short tails can dominate the expansion ratio',
         table(['Model','Representation / B','Tensor (shortened)','Block','Valid / encoded B','Encoded / valid','Codec / mode'],
               [[NAMES[r.model],f'{r.representation}/{r.logical_bytes}',r.tensor[:25],r.block_index,
                 f'{r.original_bytes}/{r.compressed_bytes}',f'{r.expansion_factor:.2f}x',r.codec.upper()+' / '+r.codec_mode] for r in expanded.itertuples()])+
         p('Largest relative-expansion examples from separate unpadded-tail configurations, framed format. One representative per model is shown; the full export preserves policy, input, source hash and both ranking criteria. A high ratio on a few valid bytes can cost less absolute storage than a modest ratio on a complete block.')+
         p('The framed RAW header is seven bytes. Dividing that fixed cost by a short valid length amplifies relative expansion. Packed and explicit fallback have their own separate costs; the largest ratio must not be transferred between formats. Exact tail lengths and expansion frequency are available in tail_length_effects.')+
         p('A shared tail area or coalesced frame may be worth evaluating when short tails are numerous. These measurements provide frequency and byte cost; they do not include an implementation of that alternative.'))
    footprints=pd.read_csv(tail.DEST/'population_footprints.csv')
    ff=footprints[(footprints.role=='weights')&(footprints.representation=='int8')&(footprints.policy=='dynamic')&
                  (footprints.logical_bytes==64)&(footprints.codec=='bdi')&(footprints.accounting=='packed')]
    page(section,'A large tail ratio needs a volume denominator',
         table(['Model','Complete blocks','Partial tails','Tail valid B','Tail stream B','Tail share of stream %'],
               [[NAMES[r.model],f'{r.complete_n:,}',r.tail_n,f'{r.tail_source_bytes:,}',f'{r.tail_encoded_bytes:,}',f'{r.tail_encoded_share_percent:.4f}'] for r in ff.itertuples()])+
         p('INT8 per-tensor dynamic weights, 64 B BDI packed. Complete and partial populations retain separate size distributions; this table only adds their byte footprints. It shows how much storage a proposed tail optimization could affect before adding format or directory costs.')+
         p('population_footprints.csv/parquet exports this comparison for every configuration, codec and format, including tail block count share, source byte share and encoded byte share. Quantization scales and external metadata remain separate. A high expansion factor on a very small tail population may offer little whole-stream capacity saving.'))
    cap=pd.read_csv(tail.DEST/'capacity_targets.csv')
    candidates=full[(full.accounting=='packed')&(full.n>=1000)].copy()
    candidates['_p95_slot_saving_percent']=100*(candidates['max']-candidates.p95)/candidates['max']
    candidate=candidates.sort_values(['_p95_slot_saving_percent','p50_to_max_bytes'],ascending=False).iloc[0]
    cc=cap[(cap.key==candidate.key)&(cap.codec==candidate.codec)&(cap.accounting=='packed')&(cap.population=='complete_blocks')]
    page(section,'Capacity targets need an overflow budget',
         p(f'Example: {NAMES[candidate.model]}, {candidate.role}, {candidate.representation}/{candidate.policy}, {candidate.codec.upper()}, packed {candidate.logical_bytes} B complete blocks. Selected for the largest P95 slot reduction among packed populations with at least 1,000 observations. Each row gives the minimum integer capacity achieving at least the requested fraction; ties can raise actual coverage.')+
         table(['Target %','Slot B','Actual coverage %','Overflow blocks','Slot array B','Excess overflow B'],[[r.target_percent,r.capacity_bytes_per_slot,f'{r.actual_coverage_percent:.4f}',f'{r.overflow_blocks:,}',f'{r.uniform_slot_array_bytes:,}',f'{r.overflow_excess_bytes:,}'] for r in cc.itertuples()])+
         p('A slot array costs n times capacity, including slots assigned to exceptions. It cannot accommodate every block until overflow storage is added. The export provides both full-stream overflow bytes and excess-only overflow bytes, plus corresponding slot-array totals and the exact observed variable-stream total.')+
         p('Full-stream overflow stores the entire exception elsewhere. Split overflow stores only bytes beyond the slot and requires a format/access path capable of splitting a stream. Both are hypothetical accounting models and exclude directories, pointers, allocation granularity and traffic. Scales and other tensor metadata require separate budgeting.')+
         p('When P99.9 = MAX, provisioning for 99.9% saves zero slot bytes versus 100%. A useful exception design must instead find a lower percentile with sufficiently small measured overflow cost.'))
    page(section,'Architectural opportunities from the evidence',
         table(['Observed behavior','Candidate opportunity','Evidence still needed'],[['Frequent MAX / RAW spike','RAW bypass or capacity class for difficult tensors','Actual directory, placement, traffic and lifetime costs'],['No positive P99.9-to-MAX gap in complete blocks' if rare.empty else 'Some positive final gaps','Inspect lower coverage targets and their overflow count/volume','Held-out workloads and bounded overflow handling'],['MAX concentrated beyond tensor volume share','Tensor-specific placement or static weight directory','Different checkpoints/seeds; full directory accounting'],['High relative expansion of short tails','Shared tail area or coalesced frame headers','A new format, decode behavior and real alignment'],['Stable activation positions across inputs','Location-conditioned capacity prediction','Disjoint-input validation and safe exceptions']])+ 
         p(f'Across the {len(full):,} complete-block populations, P90 is below MAX in {int((full.p90<full["max"]).sum()):,}, P95 in {int((full.p95<full["max"]).sum()):,}, and P99 in {int((full.p99<full["max"]).sum()):,}. These counts identify where the requested lower-coverage capacities actually buy slot bytes; they do not prove a net saving after overflow and directory costs.')+
         p(f'Among complete weight populations, {int(((full.role=="weights")&(full.p90<full["max"])).sum()):,} have P90 below MAX. The lower P95 cases span {len(full[full.p95<full["max"]][["key","codec"]].drop_duplicates()):,} configuration/codec pair(s); three formats of the same source are not independent architectural observations.')+
         p('P99.9-to-MAX gaps, tie frequencies and bit accounting determine whether the risk is rare exceptional payload or recurring format overhead. The location exports make these hypotheses reviewable without rerunning compression. No physical addresses, concurrency, tensor lifetimes or traffic trace were recorded; logical tensor order alone cannot establish a deployed-memory advantage.')+
         p('Reproduce with python experiments_report_v2/tail_analysis.py --rehash using the existing .analysis_deps environment. The validation JSON records source partition hashes and reconciliation with published counts, totals and percentiles. CSV and Parquet tables are in tables/tail_compression; standalone SVG/PNG figures and tail_compression_figures.pdf accompany the report. No codec or forward calls are made.'))
    selected_stems=['T_max_frequency_int8_dynamic_packed','T_tail_cdf_int8_dynamic_packed','T_tail_cdf_int8_dynamic_framed',
                    'T_histogram_int8_dynamic_packed','T_typical_vs_max','T_tail_expansion',
                    'T_activation_tail_cdf_int8_packed','T_location_concentration']
    for f in js(OUT/'qa/tail_figure_index.json'):
        if f['stem'] in selected_stems:
            graph(section,f['title'],FIG/(f['stem']+'.svg'),
                  'Exact saved physical stream lengths; complete blocks unless the panel explicitly labels unpadded tails. Separate format populations; nearest-rank percentiles and exact size frequencies.',
                  f['analysis'],'tables/tail_compression; qa/tail_analysis_validation.json')
    track(OUT/'tail_compression_findings.md')
    track(ROOT/'compression_analysis/codecs.py');track(ROOT/'compression_analysis/validated_codecs.py')
    if (QA/'tail_export_verification.json').exists():track(QA/'tail_export_verification.json')

def inventory():
    rows=[]
    for base in ['Results','Results2','Results3']:
        for folder in sorted((ROOT/base).iterdir()):
            if not folder.is_dir():continue
            manifest=next((folder/n for n in ['experiment_manifest.json','manifest.json','status.json','analysis_manifest.json'] if (folder/n).is_file()),None)
            if manifest is None:continue
            d=js(manifest);args=d.get('arguments',d.get('config',{}))
            synthetic=d.get('synthetic',False) or d.get('data_origin')=='synthetic'
            state=d.get('status') or ('completed timestamp' if d.get('completed_utc') else 'manifest present')
            scope=', '.join(map(str,args.get('models',[])))
            if d.get('completed_shards'):scope=f"{d['completed_shards']} completed shards; {d['source_blocks']:,} source-block observations"
            if folder.name.startswith('convnext_checkpoint_audit'):scope='10,000 fresh FP32 predictions; 4 training-input diagnostics'
            if not scope:scope=f"{d.get('completed',d.get('configurations','recorded'))} configurations/evaluations" if ('completed' in d or 'configurations' in d) else 'See pinned manifest'
            kind='Synthetic preview' if synthetic else 'Reporting copy' if 'reporting_validation' in folder.name else 'Smoke/software check' if 'smoke' in folder.name else 'Scientific run / audit'
            rows.append(dict(folder=base+'/'+folder.name,state=state,scope=scope,kind=kind))
    (OUT/'run_register.json').write_text(json.dumps(rows,indent=2))
    return rows

CSS='''*{box-sizing:border-box}body{margin:0;background:#e9edf0;color:#182833;font:15px/1.47 Georgia,serif}main{max-width:1000px;margin:auto;padding:26px}.page{position:relative;background:white;margin:0 auto 24px;padding:38px 48px 44px;min-height:1100px;box-shadow:0 2px 16px #15243312}.running{font:9px Arial,sans-serif;letter-spacing:1.5px;color:#78838d;border-bottom:1px solid #c9d2da;padding-bottom:11px;margin-bottom:25px}.running span{float:right}.eyebrow{font:10px Arial,sans-serif;color:#966f39;letter-spacing:1.4px;margin-bottom:8px}h1{font-weight:normal;font-size:29px;line-height:1.17;color:#172c3d;margin:0 0 20px}p{margin:0 0 15px}table{width:100%;border-collapse:collapse;font:12px/1.4 Arial,sans-serif;margin:15px 0}th{background:#eaf0f4;color:#243d52;text-align:left;border-top:2px solid #345f88}td,th{padding:9px 8px;vertical-align:top;border-bottom:1px solid #dce2e7}tbody tr:nth-child(even){background:#f7f9fa}.note{font:11px/1.4 Arial,sans-serif;color:#667580}.analysis{border-left:3px solid #b1844d;background:#f7f5f0;padding:13px 16px;font-size:14px;line-height:1.5;margin-top:14px}.source{font:10px/1.4 Arial,sans-serif;color:#6a7781;margin-top:12px;overflow-wrap:anywhere}figure{margin:0}.chart{width:100%;height:auto;max-height:650px;object-fit:contain;display:block}figcaption{font:12px/1.45 Arial,sans-serif;color:#52616c;margin-top:10px}.figlabel{font:10px Arial,sans-serif;letter-spacing:1.3px;color:#6c7b85;margin-bottom:10px}.folio{position:absolute;bottom:20px;right:48px;font:10px Arial,sans-serif;color:#7d8993}.edition{font:12px Arial,sans-serif;letter-spacing:2px;color:#8e6f42;margin:30px 0}.hero{display:flex;gap:35px;margin:40px 0;padding:25px 0;border-top:1px solid #c8d4df;border-bottom:1px solid #c8d4df}.hero strong{display:block;font:42px Georgia,serif;color:#345f88}.hero span{font:11px Arial,sans-serif;color:#697886}.formula,pre{background:#edf2f6;padding:16px;font:12px/1.65 Consolas,monospace;margin:17px 0;white-space:pre-wrap}code{font:12px Consolas,monospace}a{color:#345f88}.cover h1{font-size:47px;margin-top:40px}.cover .analysis{margin-top:30px}.tall .chart{max-height:720px}@media print{@page{size:A4;margin:0}body{background:white;font-size:10.5pt;line-height:1.43}main{padding:0;max-width:none}.page{width:210mm;height:297mm;min-height:0;overflow:visible;margin:0;padding:14mm 16mm 16mm;box-shadow:none;break-after:page;position:relative}.page:last-child{break-after:auto}.running{font-size:6.6pt;margin-bottom:7mm;padding-bottom:3mm}.eyebrow{font-size:7pt;margin-bottom:2mm}h1{font-size:21pt;margin-bottom:5mm}p{margin-bottom:4mm}table{font-size:8.1pt;line-height:1.36;margin:4mm 0}td,th{padding:2.4mm 2mm}.note{font-size:8pt}.analysis{font-size:9.5pt;line-height:1.42;padding:3.2mm 4mm;margin-top:4mm}.source{font-size:7pt;margin-top:3mm}figcaption{font-size:8.5pt;line-height:1.4;margin-top:3mm}.chart{height:148mm;max-height:148mm;object-fit:contain}.tall .chart{height:172mm;max-height:172mm}.figlabel{font-size:7pt;margin-bottom:2mm}.folio{bottom:8mm;right:16mm;font-size:7pt}.cover h1{font-size:35pt;margin-top:14mm}.edition{font-size:9pt}.hero{gap:10mm;margin:13mm 0;padding:8mm 0}.hero strong{font-size:32pt}.hero span{font-size:8pt}.formula,pre{font-size:8pt;line-height:1.7;padding:4mm}code{font-size:8pt}a{color:inherit;text-decoration:none}}'''

def main():
    for folder in [FIG,TABLES,QA]:folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    for path in [VAL/'verification.json',WIDTH/'verification.json',WIDTH/'status.json',ACC/'status.json',AUDIT/'status.json']:
        data=js(path)
        if data.get('status') not in {'complete','passed'}:raise ValueError(str(path))
    acc=df(ACC/'accuracy.csv');physical=df(WIDTH/'tables/physical_sizes.csv')
    for path in (VAL/'tables').glob('*.csv'):df(path)
    for path in (OLD/'tables').glob('*.csv'):df(path)
    for path in [ROOT/'professor_report/methodology.md',ROOT/'professor_report/findings.md',ROOT/'compression_analysis/checkpoint_audit.py',ROOT/'compression_analysis/full_accuracy.py',WIDTH/'README.md',ACC/'README.md',AUDIT/'findings.md']:track(path)
    verify_predictions(acc)
    runs=inventory();methods(acc,physical,runs);latest_graphs(acc,physical);additional_graphs();legacy_graphs();appendix(runs,acc)
    document='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>experiments_report_v2</title><style>'+CSS+'</style></head><body><main>'+''.join(PAGES)+'</main></body></html>'
    (OUT/'experiments_report_v2.html').write_text(document,encoding='utf-8')
    (OUT/'figure_index.json').write_text(json.dumps(FIGURES,indent=2),encoding='utf-8')
    (OUT/'source_inventory.json').write_text(json.dumps(dict(files=SOURCES,total=len(SOURCES)),indent=2),encoding='utf-8')
    tail_evidence=json.loads((QA/'tail_analysis_validation.json').read_text(encoding='utf-8'))
    (OUT/'report_manifest.json').write_text(json.dumps(dict(title='experiments_report_v2',date='2026-10-20',pages=len(PAGES),figures=len(FIGURES),runs=len(runs),new_inference=False,new_compression=False,source_files=len(SOURCES),tail_configurations=tail_evidence['configurations'],tail_source_blocks=tail_evidence['source_blocks']),indent=2))
    print('Report:',len(PAGES),'pages;',len(FIGURES),'figures;',len(runs),'recorded runs')

if __name__=='__main__':main()
