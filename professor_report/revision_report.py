"""Revision of the existing report: compact narrative plus a separate supplement."""
import base64,html,json
import numpy as np
import pandas as pd
import revision_figures as f
from generate_report import OUT,ROOT,NAMES,RNAME,REPS,CODECS,ROLES,sub,row,table

TARGETS=[10,25,50,75,90,95,99,100]

def image(stem,title):
    data=base64.b64encode((f.FIG/f'{stem}.svg').read_bytes()).decode()
    return f'<img class="plot" src="data:image/svg+xml;base64,{data}" alt="{html.escape(title)}">'

def figure(label,stem,title,caption,source):
    caption=caption.replace('s<B','s&lt;B').replace('c<B','c&lt;B').replace('s < B','s &lt; B')
    return f'<figure id="fig-{label}"><h3>Figure {label}. {title}</h3>{image(stem,title)}<figcaption><b>Figure {label}.</b> {caption}<span class="source">Evidence: {source}. <span class="exports"><a href="figures/{stem}.svg">SVG</a> / <a href="figures/{stem}.pdf">PDF</a> / <a href="figures/{stem}.png">PNG</a></span></span></figcaption></figure>'

def smalltable(headers,rows,caption=''):
    cells=lambda xs,tag:'<tr>'+''.join(f'<{tag}>{html.escape(str(x))}</{tag}>' for x in xs)+'</tr>'
    return '<div class="table-wrap"><table><thead>'+cells(headers,'th')+'</thead><tbody>'+''.join(cells(x,'td') for x in rows)+'</tbody></table></div>'+f'<p class="table-note">{caption}</p>'

def page(title,body,section='',kind='main'):
    return f'<section class="report-page {kind}"><p class="kicker">{section}</p><h2>{title}</h2>{body}</section>'

CSS='''*{box-sizing:border-box}body{margin:0;color:#222;background:white;font-family:Georgia,"Times New Roman",serif;font-size:16px;line-height:1.5}main{max-width:1080px;margin:auto;padding:28px 36px}.report-page{margin:0 0 34px;padding:22px 0;border-bottom:1px solid #bbb}h1{font-size:36px;line-height:1.15;font-weight:500;margin:8px 0 14px}h2{font-size:25px;line-height:1.22;font-weight:500;margin:0 0 14px}h3{font:600 16px/1.35 Arial,sans-serif;margin:10px 0 8px}.kicker{font:11px Arial,sans-serif;letter-spacing:1.2px;color:#666;margin:0 0 8px}.subtitle{font:15px/1.4 Arial,sans-serif}.accounting{background:#f4f4f4;border-left:3px solid #555;padding:10px 14px;font-size:14px;line-height:1.45;margin:16px 0}.lede{font-size:17px}p{margin:10px 0}figure{margin:12px 0 10px}.plot{width:100%;height:auto;display:block}figcaption{font-size:14px;line-height:1.42;margin:9px 0 0}.source{display:block;font:11px/1.35 Arial,sans-serif;color:#666;margin-top:6px}a{color:#345f8a;text-decoration:none}a:hover{text-decoration:underline}.table-wrap{overflow-x:auto;margin:12px 0 0}table{width:100%;border-collapse:collapse;font:12px/1.35 Arial,sans-serif;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:6px 6px}th:first-child,td:first-child{text-align:left}thead{border-top:1px solid #444;border-bottom:1px solid #777;background:#f4f4f4}tbody tr:nth-child(even){background:#f8f8f8}tbody tr:last-child{border-bottom:1px solid #777}.table-note{font:12px/1.4 Arial,sans-serif;color:#555;margin:6px 0 12px}ul{padding-left:20px;margin:10px 0;font-size:14px}li{margin:5px 0}nav{display:flex;flex-wrap:wrap;gap:8px 18px;font:13px Arial,sans-serif;margin:18px 0}.no-print{font:13px Arial,sans-serif}code{font:12px Consolas,monospace;overflow-wrap:anywhere}.audit-table{font-size:11px}details{margin:14px 0}summary{font:14px Arial,sans-serif;cursor:pointer}@media(max-width:700px){main{padding:20px 16px}h1{font-size:29px}h2{font-size:22px}.report-page{padding:16px 0}.table-wrap{overflow-x:auto}}@media print{@page{size:A4;margin:12mm 12mm 18mm}body{font-size:10pt;line-height:1.36}main{padding:0;max-width:none}.report-page{margin:0;padding:0;border:0;break-after:page;page-break-after:always}.report-page:last-child{break-after:auto;page-break-after:auto}.kicker{font-size:8pt;margin:0 0 4pt}h1{font-size:24pt;margin:6pt 0 10pt}h2{font-size:17pt;margin:0 0 8pt}h3{font-size:10.5pt;margin:5pt 0 6pt}figure{margin:5pt 0 6pt;break-inside:avoid;page-break-inside:avoid}.plot{max-width:100%;height:auto;break-inside:avoid}.accounting{font-size:9pt;line-height:1.35;padding:7pt 9pt;margin:8pt 0}.lede{font-size:11pt}.subtitle{font-size:10pt}figcaption{font-size:9pt;line-height:1.32;margin:5pt 0 0}.source{font-size:7pt;margin-top:4pt}.source a{display:none}p{margin:7pt 0;orphans:3;widows:3}.table-wrap{overflow:visible;margin:8pt 0 0}table{font-size:8.5pt}th,td{padding:4pt 3pt}.table-note{font-size:8pt;margin:4pt 0 7pt}thead{display:table-header-group}tr{break-inside:avoid}nav,.no-print{display:none}a{color:inherit}ul{font-size:9pt}.audit-table{font-size:8pt}details{display:none}h2,h3{break-after:avoid}}'''

def document(title,pages):
    return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+CSS+'@media print{.exports{display:none}}</style></head><body><main>'+''.join(pages)+'</main></body></html>'

def capacity_rows(dist,role=None,block=64):
    d=sub(dist,level='overall',block_size=block)
    if role:d=sub(d,role=role)
    else:d=d[d.role.isin(ROLES)]
    rows=[]
    for ro in ROLES if not role else [role]:
        for r in REPS:
            for c in CODECS:
                q=row(d,role=ro,representation=r,codec=c)
                rows.append([('W' if ro=='weights' else 'A out'),r.upper(),c.upper()]+[int(q[f'p{p}']) for p in TARGETS])
    return rows

def build_report(reuse_figures=False):
    f.style()
    if reuse_figures:
        def cached(stem):
            assert (f.FIG/(stem+'.svg')).exists(), f'Missing exported figure: {stem}'
            return stem
        f.histogram=lambda hist,dist,rep='int8',stem='01_size_histograms':cached(stem)
        f.cdf_page=lambda cdf,role:cached('02_empirical_cdfs_'+('weights' if role=='weights' else 'outputs'))
        f.coverage=lambda models,rep='int8':cached('03_capacity_coverage_'+rep)
        f.quantization=lambda per:cached('03b_quantization_vs_compression')
        f.model_bars=lambda models:cached('04_model_size_categories')
        f.selected_layers=lambda selected:cached('05_layer_percentiles')
        f.codec_comparison=lambda margins:cached('06_paired_codec_wins')
        f.conditional=lambda dist:cached('07_capacity_and_tail_sizes')
        f.sparsity=lambda layers:cached('08_sparsity_and_role_comparison')
        f.difficult=lambda layers:cached('09_raw_block_concentration')
        f.sensitivity=lambda cdf:cached('S01_aggregation_sensitivity')
        f.supplementary_cdfs=lambda h,role:cached('S02_weight_model_cdfs' if role=='weights' else 'S03_output_model_cdfs')
        f.categories=lambda modes,role:cached('S04_codec_categories_'+role)
        f.sample_variation=lambda samples:cached('S05_activation_input_variability')
        f.smoke=lambda smoke:cached('S06_smoke_encoded_accounting')
        f.model_summary=lambda models:cached('S09_model_findings_summary')
        def layer_pages(layer):
            index=table('revision_full_layer_plot_index');pages=[]
            for m in ['resnet18','inception_v3']:
                for ro in ROLES:
                    d=sub(index,model=m,role=ro)
                    for k,g in d.groupby('page'):
                        stem=cached(f'S10_layers_{m}_{ro}_{k:02}');pages.append({'stem':stem,'model':m,'role':ro,'part':k,'parts':d.page.nunique(),'rows':len(g)})
            return pages
        f.full_layers=layer_pages
    dist=table('revision_distribution_statistics');layer=table('revision_layer_counts');margin=table('revision_codec_margins');hist=table('exact_model_histograms');models=table('model_distributions');cdf=table('empirical_cdf');per=table('quantization_vs_codec');audit=table('revision_quantization_checkpoint_audit')
    for col in [x for x in dist.columns if x.startswith('compressed_p') or x=='compressed_mean']:
        dist[col]=pd.to_numeric(dist[col],errors='coerce')
    f.ORDER[:]=sub(models,role='weights',representation='int8',block_size=64,codec='bdi').sort_values(['fit_50','model'],ascending=[False,True]).model.tolist()
    stems={}
    stems['1']=f.histogram(hist,dist)
    stems['2a']=f.cdf_page(cdf,'weights');stems['2b']=f.cdf_page(cdf,'activation_output')
    stems['3']=f.coverage(models);stems['3b']=f.quantization(per);stems['4']=f.model_bars(models)
    selected=f.select_layers(layer);stems['5']=f.selected_layers(selected)
    stems['6']=f.codec_comparison(margin);stems['7']=f.conditional(dist);stems['8']=f.sparsity(layer);stems['9']=f.difficult(layer)
    def overall(ro,r,c,b=64):return row(dist,level='overall',role=ro,representation=r,block_size=b,codec=c)
    def model(ro,m,r,c,b=64):return row(models,role=ro,model=m,representation=r,block_size=b,codec=c)
    w=overall('weights','int8','bdi');wf=overall('weights','int8','fpc');a=overall('activation_output','int8','bdi');af=overall('activation_output','int8','fpc')
    mp=[]
    setup=table('experimental_population')
    setup_rows=[[NAMES[q.model],int(q.weight_tensors),int(q.output_modules),f'{q.weight_bytes/2**20:.2f}',f'{q.output_bytes/100/2**20:.2f}'] for _,q in setup.iterrows()]
    intro='''<p class="kicker">DNN MEMORY COMPRESSION / REVISED EMPIRICAL RESULTS / 14 OCTOBER 2026</p><h1>How much can DNN memory<br>blocks actually compress?</h1><p class="subtitle">Nine CIFAR-10 models / FP32, INT16, INT8 / 32, 64, 128-byte blocks / independent BDI and FPC</p>'''
    intro+=f'<p class="lede">At 64 bytes, INT8 BDI compresses <b>{w.compressed_percent:.2f}%</b> of weight blocks; FPC compresses <b>{wf.compressed_percent:.2f}%</b>. Yet only {model("weights","inception_v3","int8","bdi").fit_50:.2f}% of Inception v3 weight blocks versus {model("weights","convnextv2_nano","int8","bdi").fit_50:.2f}% of ConvNeXtV2 Nano weight blocks fit half capacity under BDI. Model and layer populations explain more than one average ratio can.</p>'
    intro+='''<div class="accounting"><b>Accounting boundary.</b> The full study measures <em>capped footprint estimates</em>, not emitted or decoder-verified physical streams. FPC includes source-pattern tags; BDI omits a format selector, and scale/container metadata are absent from both. No observed expansion follows from the estimator cap, not an inability of codecs to expand. Separate decoder-verified, fully accounted smoke evidence appears only in the supplement (S6); its implementations and tensor population differ.</div><h3>Experimental population</h3>'''
    intro+=smalltable(['Model','Weight tensors','Output locations','FP32 W MiB','FP32 A out MiB/input'],setup_rows,'Weights: parameters whose final path component is exactly “weight”, including normalization weights; biases and running statistics are excluded. Outputs: module-hook observations averaged over the same 100 deterministic CIFAR-10 test images, seed 0, batch size one; not peak live memory.')
    intro+='''<p><b>Comparable populations.</b> Primary weights are tensor aligned; activation outputs are analyzed separately from input hooks. Every final partial tensor block is included after zero padding to B. Existing histograms cannot separate those padded tails; padding totals remain in the CSVs. Each B-byte block holds B/4 FP32, B/2 INT16 or B INT8 elements.</p><p><b>Aggregation and quantiles.</b> Unless stated otherwise, percentages pool exact block counts across all nine models within a fixed representation, B and codec. Coverage is F(c)=Σn(s≤c)/Σn(s); target capacity is the smallest integer size reaching the requested fraction, without interpolation. Equal-model CDFs appear in S1. Model/sample/codec populations are never combined into an oracle.</p><p><b>Quantization.</b> Symmetric per-tensor fixed point, zero point zero, ties-to-even rounding and signed clamping. Full-study activations are independently quantized per captured tensor; the smoke run uses fixed two-pass calibration. Integer activations are post hoc representations of tensors captured during FP32 inference, not traces from an evaluated INT8/INT16 network. Numerical accuracy, placement, lifetimes, traffic and hardware performance were not evaluated.</p><nav><a href="report_professor.pdf">Main PDF</a><a href="report_professor_supplement.html">Supplement</a><a href="report_professor_supplement.pdf">Supplement PDF</a><a href="README.md">Files and reproduction</a></nav>'''
    mp.append('<section class="report-page setup">'+intro+'</section>')
    body=figure('1',stems['1'],'The raw-size spike and the compressed body tell different stories','INT8, B=64 B, all nine models block weighted. Top: full histogram, including exact raw width and an explicit expansion bin. Bottom: zoom restricted to s<B; the denominator remains <em>all blocks</em>, so this is not a renormalized conditional distribution. Integer byte intervals are inclusive. Annotations give the exact counted below/equal/above partition (displayed to two decimal places). Counts apply independently to each codec. FP32/INT16 versions appear in S7.','revision_distribution_statistics.csv; exact_model_histograms.csv')
    body+=f'<p>For weights, BDI retains a {w.raw_percent:.2f}% raw-size mass versus {wf.raw_percent:.2f}% for FPC. Among successful weight blocks, however, the conditional median is {int(w.compressed_p50)} B for BDI and {int(wf.compressed_p50)} B for FPC. FPC succeeds more often, while BDI’s successful population is typically much smaller; these are different populations, not a matched-block comparison.</p>'
    mp.append(page('1. How much can blocks compress?',body,'DISTRIBUTION / THE BODY AND THE RAW-SIZE MASS'))
    for ro,label in [('weights','2a'),('activation_output','2b')]:
        body=figure(label,stems[label],RNAME[ro]+': coverage before and at the raw-size jump','Exact empirical step CDFs. Each row fixes logical B at 32, 64 or 128 bytes; color identifies representation and line style identifies codec. Left: complete coverage, including the jump at B. Right: c<B only, on a common 0-60% scale. Vertical guides mark B/4, B/2 and 3B/4; markers and left-panel callouts report half-capacity coverage. The horizontal axis is <em>estimated returned bytes</em>, not validated physical allocation. Counts and every byte threshold remain in empirical_cdf.csv.','empirical_cdf.csv; overall_distributions.csv')
        forr=[row(cdf,role=ro,representation='int8',block_size=b,codec='bdi',capacity_bytes=b//2).block_weighted_percent for b in [32,64,128]]
        BDI=overall(ro,'int8','bdi');FPC=overall(ro,'int8','fpc')
        body+=f'<p>INT8 BDI half-capacity coverage falls from {forr[0]:.2f}% at 32 B to {forr[1]:.2f}% at 64 B and {forr[2]:.2f}% at 128 B. At 64 B, FPC half-capacity coverage is {row(cdf,role=ro,representation="int8",block_size=64,codec="fpc",capacity_bytes=32).block_weighted_percent:.2f}%. Both INT8 codecs need the full 64 B estimate to cover 50% of this pooled population.</p>'
        mp.append(page('2. What capacity covers the blocks?',body,RNAME[ro].upper()+' / EMPIRICAL CAPACITY, NOT PHYSICAL VALIDATION'))
    body=figure('3',stems['3'],'Capacity coverage reveals both model and granularity effects','INT8 capacity-coverage matrix, including all models, both codecs and both primary roles. Within each logical-width group (32/64/128 B), columns are capacities B/4, B/2 and 3B/4. Each cell is the within-model block percentage that fits; values are rounded to whole percentages for readability, with exact fractions and counts in the model CSV. All cells share a 0-100% blue scale. Models follow one consistent order: descending INT8 weight BDI half-capacity coverage at 64 B. FP32/INT16 matrices appear in S8.','model_distributions.csv')
    inc=model('weights','inception_v3','int8','bdi');cn=model('weights','convnextv2_nano','int8','bdi');res=model('weights','resnet18','int8','fpc')
    body+=f'<p>Inception v3’s 64 B INT8 weights reach {inc.fit_50:.2f}% half-capacity coverage under BDI, whereas ConvNeXtV2 Nano reaches {cn.fit_50:.2f}%. ResNet18 behaves differently: FPC reaches {res.fit_50:.2f}% versus {model("weights","resnet18","int8","bdi").fit_50:.4f}% under BDI. Across the saved full study, the minimum FPC returns are 11/22/44 B at 32/64/128 B, so its quarter-capacity columns stay zero due to the legacy per-word byte cost and tags.</p>'
    mp.append(page('3. Which representations and widths fit?',body,'MODEL × CAPACITY × BLOCK WIDTH'))
    body=figure('3b',stems['3b'],'Separate element-width reduction from additional codec saving','At B=64 B, every stack totals the original FP32 element-byte baseline. Dark gray is retained estimated storage, pale gray is the reduction in element width (0%, 50%, 75%), and blue gray is additional codec saving relative to FP32. Estimates sum across models first and divide by the same valid element population; terminal padding affects the retained total. BDI and FPC remain independent, and accuracy is not established.','quantization_vs_codec.csv')
    wp=row(per,role='weights',representation='int8',codec='bdi');ap=row(per,role='activation_output',representation='int8',codec='bdi')
    body+=f'<p>INT8 alone removes 75% of FP32 element bytes. BDI then reduces the retained weight estimate to {wp.percent_FP32:.2f}% of FP32 ({wp.lossless_saving_percent:.2f}% additional saving relative to valid INT8 bytes); output estimates reach {ap.percent_FP32:.2f}% of FP32. These byte reductions do not establish acceptable quantized accuracy.</p><h3>Capacity for a target fraction of blocks at B=64 B</h3>'
    body+=smalltable(['Role','Rep.','Codec']+[f'{p}%' for p in TARGETS],capacity_rows(dist),'Table 1. Integer estimated-byte capacities from the original empirical CDF, pooled by block count. W=weights; A out=module outputs. A value of 64 means the target reaches raw width. All roles and widths, including input hooks, are exported in revision_target_capacities.csv and tabulated in the supplement.')
    mp.append(page('3. What part of the saving is quantization?',body,'ELEMENT WIDTH / CODEC SAVING / TARGET COVERAGE'))
    body=figure('4',stems['4'],'The model distributions remain distinct','B=64 B, INT8. Each model has two 100% bars: B=BDI and F=FPC, with the right column giving its raw-size fraction to two decimal places. Disjoint intervals are (0,B/4], (B/4,B/2], (B/2,3B/4], (3B/4,B), {B}, and (B,∞). The last interval remains present although capped returns produce no expansion. Order matches Figure 3. INT16/FP32 distributions and a four-metric model summary (compressing, half-capacity fit, byte saving, raw fraction) appear in the supplement.','model_distributions.csv')
    body+=f'<p>Inception v3’s INT8 BDI weight estimate remains raw for {inc.raw_percent:.2f}% of blocks, versus {cn.raw_percent:.2f}% for ConvNeXtV2 Nano. For ResNet18 weights, FPC changes the raw fraction from {model("weights","resnet18","int8","bdi").raw_percent:.2f}% to {res.raw_percent:.2f}%. Output activations form their own populations; their differences are visible without adding weights once to activations from 100 inputs.</p>'
    mp.append(page('4. Which models explain the mixture?',body,'MODEL DISTRIBUTIONS / CONSISTENT MODEL ORDER'))
    body=figure('5',stems['5'],'Choose informative layers rather than evenly spaced ones','Half-capacity coverage at INT8, 64 B; blue circles are BDI and ochre squares are FPC, with exact displayed values at right. Res/Inc denote ResNet18/Inception v3. Locations are selected by highest BDI/FPC coverage, lowest mean coverage, largest raw-block contribution, largest codec gap and informative operator types. The deterministic selection reasons, full original names and counts are exported. BN=BatchNorm2d, Conv=Conv2d, FC=Linear; M abbreviates Mixed and br abbreviates branch. Numeric IDs preserve recorded parameter or module-registration order, not execution or physical adjacency. Complete coverage of all recorded locations in both models, all three representations and both codecs, is shown in S10.','revision_selected_layers.csv; revision_full_layer_plot_index.csv')
    gaps=selected.pivot(index=['role','model','layer'],columns='codec',values='fit_50');gaps['gap']=(gaps.bdi-gaps.fpc).abs();q=gaps.sort_values('gap',ascending=False).iloc[0];key=gaps.sort_values('gap',ascending=False).index[0]
    qfc=row(layer,role='activation_output',model='resnet18',layer='fc',representation='int8',block_size=64,codec='fpc')
    body+=f'<p>The selected locations include a {q.gap:.2f}-percentage-point BDI-FPC half-capacity gap in {NAMES[key[1]]} ({RNAME[key[0]].lower()}). Across the full 64 B INT8 output population, {len(sub(layer,role="activation_output",model="resnet18",representation="int8",block_size=64,codec="bdi"))} ResNet18 and {len(sub(layer,role="activation_output",model="inception_v3",representation="int8",block_size=64,codec="bdi"))} Inception v3 locations are retained. The ResNet18 FC outputs have {qfc.valid_bytes/qfc.blocks:.0f} valid INT8 bytes per input plus {(qfc.padded_bytes-qfc.valid_bytes)/qfc.blocks:.0f} padding bytes. All {int(qfc.blocks)} FPC blocks fit 32 B, yet they total {int(qfc.estimated_bytes):,} estimated B for {int(qfc.valid_bytes):,} valid B (+{100*(qfc.estimated_bytes/qfc.valid_bytes-1):.1f}%); high half-capacity coverage therefore includes a padding effect.</p>'
    mp.append(page('4. Which layers deserve a closer look?',body,'DATA-DRIVEN SELECTION / FULL COVERAGE IN S10'))
    body=figure('6',stems['6'],'How often a codec wins, and by how many bytes','INT8, B=64 B. Left: exact fractions of matched blocks where BDI is smaller, FPC is smaller, or sizes tie. Right: weighted mean byte advantage <em>only among blocks that codec wins</em>; a zero bar means no recorded wins. Net byte margins and wins by at least 8 B appear in revision_codec_margins.csv, including all roles, widths and representations. Frequency and magnitude have different denominators. Comparisons use the original incomplete accounting; no oracle or additional raw fallback is constructed.','original paired-difference histograms; revision_codec_margins.csv')
    qr=row(margin,level='model',role='weights',model='resnet18',representation='int8',block_size=64);qi=row(margin,level='model',role='weights',model='inception_v3',representation='int8',block_size=64)
    body+=f'<p>FPC wins on {qr.fpc_win_percent:.2f}% of ResNet18 weight blocks, averaging {qr.fpc_mean_advantage_on_win:.2f} B per win; its total estimate is {int(qr.net_bdi_minus_fpc_bytes):,} B below BDI. Inception v3 instead favors BDI on {qi.bdi_win_percent:.2f}% of weight blocks, averaging {qi.bdi_mean_advantage_on_win:.2f} B per win. These are substantial margins under the recorded estimator conventions, not one-byte differences inferred from win counts alone.</p>'
    mp.append(page('5. Does codec preference matter?',body,'MATCHED BLOCKS / WIN FREQUENCY AND MAGNITUDE'))
    body=figure('7',stems['7'],'Successful blocks have a distribution of their own','B=64 B, all nine models. Points mark conditional P50 and line endpoints mark P10/P90, restricted to s<B for each independent codec/population/representation. Right: the successful fraction of all blocks and its count; left: the excluded raw-size fraction. Thus the interval describes the successful subset and cannot size the entire population. Full lower-tail P1/P5/P10/P25 and target capacities remain exported; the original upper-percentile tables are preserved.','revision_distribution_statistics.csv; original frequency histograms')
    body+=f'<p>The BDI conditional weight median changes from {int(overall("weights","int16","bdi").compressed_p50)} B in INT16 to {int(w.compressed_p50)} B in INT8, while the corresponding FPC medians are {int(overall("weights","int16","fpc").compressed_p50)} B and {int(wf.compressed_p50)} B. Raw fractions remain {w.raw_percent:.2f}% (INT8 BDI weights) and {a.raw_percent:.2f}% (outputs). P50, P90, P95, P99 and MAX equal B in all 36 pooled primary configurations; that valid conclusion is retained in the tables instead of repeated as an almost uniform heatmap.</p>'
    mp.append(page('6. What is hidden behind the raw-size tail?',body,'CONDITIONAL COMPRESSION / LOWER TAIL AND RAW POPULATION'))
    body=figure('8',stems['8'],'Sparsity is associated with coverage, but does not determine it','INT8 at 64 B, every weight layer and output location of all nine models. Each 5%×5% bin counts locations by valid-element zero fraction (x) and block half-capacity coverage (y); logarithmic color makes both dense and uncommon regions visible. Empty bins remain white; every location contributes once, so no observations are dropped. The two codecs are separate and each panel reports its count. These are layer-level associations, not a controlled causal result.','revision_layer_counts.csv; original layer/module sparsity summaries')
    rows=[]
    for m in ['googlenet','inception_v3']:
        d=sub(audit,model=m);fraction=100*d.within_zero_interval_count.sum()/d.elements.sum();high=d[d.observed_zero_percent>99]
        rows.append([NAMES[m],f'{fraction:.2f}%',int(d.fp32_zero_count.sum()),len(high),f'{100*high.elements.sum()/d.elements.sum():.2f}%'])
    body+=smalltable(['Checkpoint audit','INT8 zero elements','Exact FP32 zeros','Layers >99% INT8 zeros','Their weight-element share'],rows,'Read-only checkpoint audit: every element inside the saved ±delta/2 rounding interval reproduces the saved INT8 zero count; checkpoint hashes match the original manifest.')
    gg=sub(audit,model='googlenet').sort_values('observed_zero_percent',ascending=False).iloc[0]
    body+=f'<p>GoogLeNet’s most zero-producing weight tensor has median |w|={gg.abs_p50:.2e}, a saved zero-rounding threshold {gg.zero_rounding_abs_threshold:.2e}, and maximum |w|={gg.max_abs:.3f}. Its broad magnitude range makes the tensor-wide step coarse for most elements: {gg.observed_zero_percent:.2f}% land in the zero interval, despite no exact FP32 zeros. The same count-level agreement holds for every audited GoogLeNet/Inception weight tensor; this explains the zeros but still requires quantization-accuracy validation.</p>'
    mp.append(page('6. Why are some INT8 weights unusually sparse?',body,'CHECKPOINT AUDIT / ACCURACY VALIDATION STILL REQUIRED'))
    body=figure('9',stems['9'],'Raw-block rate and raw-block contribution are different','INT8 BDI at B=64 B. Top: within-model concentration curves after locations are ranked by exact raw-block count; the diagonal denotes equal contributions. Bottom: the seven largest raw-block contributors across all models in each role. Blue dots give the raw rate within that location, gray bars give its share of the whole role’s raw-block count, and the right numbers give the absolute count. Numeric IDs and full names are mapped in the layer CSV. A large contribution can reflect tensor size rather than a uniquely poor raw rate. Neither plot claims spatial runs or address placement.','revision_layer_counts.csv; revision_raw_block_concentration.csv')
    big=sub(layer,role='weights',representation='int8',block_size=64,codec='bdi').sort_values('raw_blocks',ascending=False).iloc[0];total=sub(layer,role='weights',representation='int8',block_size=64,codec='bdi').raw_blocks.sum()
    body+=f'<p>The largest weight contributor is {NAMES[big.model]} location #{int(big.order):03d}: {int(big.raw_blocks):,} raw-size blocks, {100*big.raw_blocks/total:.2f}% of all raw-size INT8 BDI weight blocks, and a within-location raw rate of {big.raw_percent:.2f}%. Those denominators answer different questions. Full-study block offsets, repeated-block identities and per-input size histograms are absent, so spatial clustering, redundancy and percentile stability remain unmeasured.</p>'
    body+='''<p class="no-print"><a href="report_professor_supplement.html">Detailed supplement</a> / <a href="required_followup_experiments.md">Exactly what the next experiment must collect</a> / <a href="REVISION_NOTES.md">Figure change log</a> / <a href="qa/revision_validation.json">Source verification</a></p>'''
    mp.append(page('6. Where do the difficult blocks originate?',body,'COUNT CONTRIBUTION / RAW RATE / EVIDENCE LIMITS'))
    (OUT/'report_professor.html').write_text(document('DNN block compression: distributions and capacity coverage',mp),encoding='utf-8')
    print('Revised main report written',flush=True)
    build_supplement(dist,layer,models,cdf,hist,selected,stems)
    index=[{'number':k,'stem':v,'role':'main'} for k,v in stems.items()]
    (OUT/'revision_figure_index.json').write_text(json.dumps(index,indent=2))
    return stems

def build_supplement(dist,layer,models,cdf,hist,selected,main_stems):
    sp=[]
    body='''<p>Secondary figures and complete CSV evidence for the revised report. Main-study results remain capped footprint estimates; the decoder-verified smoke population is isolated in S6. Codec implementations differ, so smoke sizes cannot be used as an overhead adjustment to the original study. All original exports, source hashes and checks remain intact.</p><p>Model order matches Figures 3-4. S10 covers every recorded primary location in ResNet18 and Inception v3, across all representations and codecs at 64 B; recorded order does not establish execution or physical adjacency. Full names and counts remain in the CSV mapping.</p>'''
    body+=smalltable(['Evidence','Population'],[['Model / layer configurations',f'486 / {len(layer):,}, including separate input/output hooks'],['Activation samples','100 fixed CIFAR-10 inputs per model'],['Full layer heatmaps','455 weight/output locations; none omitted']])
    sensitivity_stem=f.sensitivity(cdf)
    body+=figure('S1',sensitivity_stem,'Aggregation sensitivity','INT8, 64 B. Solid lines pool exact block counts; dashed lines average the nine within-model normalized CDFs. Equal model weight changes the mixture without changing the observations. Both codecs are independent.','empirical_cdf.csv')
    sp.append(page('Supplementary evidence and accounting',body,'SUPPLEMENT / REVISED 14 OCTOBER 2026','supp'))
    simple=[('S2',f.supplementary_cdfs(hist,'weights'),'All-model weight CDFs','All weight blocks of each model at 64 B. Six right-continuous empirical curves compare three representations and two codecs; counts and percentile capacities are retained in model_distributions.csv.','exact_model_histograms.csv'),('S3',f.supplementary_cdfs(hist,'activation_output'),'All-model output CDFs','Each model’s module-output observations over the same 100 inputs at 64 B. Input hooks form a separate exported population; sample totals are not pooled as additional independent model observations.','exact_model_histograms.csv')]
    for n,stem,title,cap,src in simple:sp.append(page(title,figure(n,stem,title,cap,src),'SECONDARY DISTRIBUTIONS','supp'))
    for ro in ROLES:
        stem=f.categories(table('codec_modes'),ro)
        cap='INT8, 64 B. BDI cells count selected modes per block; FPC cells count source 32-bit word categories, including words in blocks subsequently capped at raw width. Counter denominators differ and are not a decomposition of byte savings. FPC 001/010 splits the shared ≤0xFF source branch at magnitude 0x0F for instrumentation only. bXdY abbreviates base width X bytes and delta width Y bytes; rep4byte/rep8byte denote repeated-value modes.'
        sp.append(page(RNAME[ro]+': recorded codec categories',figure('S4-'+('W' if ro=='weights' else 'A'),stem,'Different category denominators',cap,'codec_modes.csv'),'CODEC MODES / COUNTERS','supp'))
    stem=f.sample_variation(table('activation_per_input_64B'))
    sp.append(page('Variation across observed activation inputs',figure('S5',stem,'Per-input aggregate byte-saving variation','Output hooks only, INT8 and 64 B, 100 inputs per model. One observation first sums each input’s estimated and padded bytes. Boxes show P25-P75, the middle line is the median, and whiskers cover the entire observed minimum-maximum. This is variation of total byte saving per input, not per-input block percentiles or positional stability.','activation_per_input_64B.csv'),'ACTIVATION SAMPLES','supp'))
    stem=f.smoke(table('phase1_smoke_block_evidence'))
    cap='ResNet18 normalized-v2 smoke only: two inputs, at most four weight tensors and four captured output tensors per input, and a 512-byte cap after representation. Complete 64 B blocks only; tails stay unpadded in the saved evidence and are excluded here. Solid curves use canonical metadata-complete bytes: mode/prefix, BDI selectors and byte alignment. Dashed curves use the actual F1/B1 serialized stream lengths including the seven-byte local frame. RAW remains a codec mode with its metadata and may exceed B; no external raw fallback is applied. The byte cap covers different scalar spans across representations. Different codec implementations and tensor prefixes prevent direct equivalence to the full study.'
    body=figure('S6',stem,'Decoder-verified physical accounting in a separate smoke population',cap,'phase1_smoke_block_evidence.csv; phase1_smoke_summary.csv')
    body+='<p>All saved round-trip flags and metadata accounting identities were rechecked. At 64 B, raw canonical output is 65 B and raw serialized output is 71 B. Original tail strata and deterministic worst-block IDs are preserved in their CSVs; those identities do not identify full-study worst blocks.</p>'
    sp.append(page('Separate smoke evidence: expansion is visible',body,'ENCODED STREAMS / BOUNDED POPULATION','supp'))
    for rep in ['fp32','int16']:
        stem=f.histogram(hist,dist,rep,'S07_histograms_'+rep)
        sp.append(page(rep.upper()+': full histogram and compressed-body zoom',figure('S7-'+rep,stem,'Below/equal/above raw partition','B=64 B, exact frequency counts. The lower panels omit s≥B but keep all blocks in the denominator; they are zooms, not conditional renormalizations. Full partitions and block counts are labeled.','revision_distribution_statistics.csv; exact_model_histograms.csv'),'DISTRIBUTION EXTENSION','supp'))
        stem=f.coverage(models,rep)
        sp.append(page(rep.upper()+': complete capacity-coverage matrix',figure('S8-'+rep,stem,'Model coverage across all widths and relative capacities','All models, both codecs, weights and outputs. Each 32/64/128 B group contains quarter-, half- and three-quarter-capacity columns. Values round to whole percentages; the common color scale is 0-100% and model order matches the main report.','model_distributions.csv'),'CAPACITY EXTENSION','supp'))
    stem=f.model_summary(models)
    sp.append(page('One concise model findings summary',figure('S9',stem,'Compressing fraction, half fit, byte saving and raw fraction','INT8, 64 B. Compress=s<B, fit ½ B=s≤32 B, byte saving=100×(1−sum estimates/sum valid bytes), raw=s=B. Each cell is a percentage within one model/role/codec; row populations and padding are recorded in model_distributions.csv. Compression fraction and raw fraction sum to 100% here only because recorded expansion is zero. Models use the same order throughout. Negative total saving can arise from terminal padding even though every block estimate is capped at B; small negative percentages use scientific notation.','model_distributions.csv; revision_distribution_statistics.csv'),'MODEL FINDINGS / SEPARATE ROLES','supp'))
    for sheet,q in enumerate(f.full_layers(layer),1):
        cap=f'All recorded {RNAME[q["role"]].lower()} locations of {NAMES[q["model"]]} at logical B=64 B, part {q["part"]} of {q["parts"]}. Each cell is the percentage of blocks fitting 32 B for the labeled representation and codec. Common 0-100% scale, values rounded to integer percentages. IDs are parameter-enumeration or module-registration indices; the displayed sequence is not a measured execution schedule or physical adjacency. Abbreviated labels preserve the ID and operator type; full names, exact fractions, counts and selection mappings remain in the CSVs. No recorded layer is skipped.'
        sp.append(page('Complete layer coverage',figure(f'S10-{sheet:02d}',q['stem'],NAMES[q['model']]+' / '+RNAME[q['role']],cap,'revision_layer_counts.csv; revision_full_layer_plot_index.csv'),'ALL RECORDED LOCATIONS','supp'))
    target=dist[dist.level=='overall'][['role','representation','block_size','codec','blocks']+[f'p{p}' for p in TARGETS]].copy();target.to_csv(OUT/'tables/revision_target_capacities.csv',index=False)
    for ro in ['weights','activation_output','activation_input']:
        body=''
        for b in [32,64,128]:
            headers=['Rep.','Codec']+[f'{p}%' for p in TARGETS];rows=[]
            for r in REPS:
                for c in CODECS:
                    q=row(dist,level='overall',role=ro,representation=r,block_size=b,codec=c);rows.append([r.upper(),c.upper()]+[int(q[f'p{p}']) for p in TARGETS])
            body+=f'<h3>Logical block width {b} bytes</h3>'+smalltable(headers,rows)
        body+='<p>Each entry is the smallest integer estimated capacity with empirical coverage at least the target. Percentages pool block counts across all nine models; input/output hooks are separate. P100 is the observed maximum capped return, not an uncapped encoded worst case. Original upper-percentile and padding exports remain unchanged.</p>'
        sp.append(page(RNAME[ro]+': target-coverage capacity',body,'COMPLETE INVERTED CDFS / BYTES','supp'))
    body='''<p>Complete tables remain files so they are searchable and reusable without thousands of tiny PDF rows. Every prior CSV export is retained; revision-derived files add lower tails, conditional distributions, codec margins, meaningful layer selection and checkpoint validation.</p><ul>'''
    for p in sorted((OUT/'tables').glob('*.csv')):body+=f'<li><a href="tables/{p.name}">{p.name}</a></li>'
    body+='''</ul><p class="no-print"><a href="qa/revision_validation.json">Additional source/checkpoint verification</a> / <a href="validation.json">Original source-consistency checks</a> / <a href="qa/numerical_validation.json">Original independent coverage checks</a> / <a href="required_followup_experiments.md">Required follow-up evidence</a>.</p>'''
    # Keep the index compact in print: lists are links, not large experimental tables.
    sp.append(page('Data files and reproducibility',body,'CSV EVIDENCE INDEX','supp'))
    (OUT/'report_professor_supplement.html').write_text(document('DNN compression: supplementary evidence',sp),encoding='utf-8')
    (OUT/'qa/revision_page_manifest.json').write_text(json.dumps({'main_sections':12,'supplement_sections':len(sp),'model_order':f.ORDER,'layer_locations_covered':455,'accounting':'legacy estimates; smoke separate'},indent=2))
    print('Supplement written:',len(sp),'page sections',flush=True)

if __name__=='__main__':build_report()





