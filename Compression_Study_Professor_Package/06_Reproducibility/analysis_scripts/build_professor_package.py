from __future__ import annotations

import csv, json, math, os, shutil, statistics, time, html, hashlib
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve()
if (HERE.parent/'Results'/'bdi_fpc').exists():
    ROOT=HERE.parent
    SRC=ROOT/'Results'/'bdi_fpc'
    PKG=ROOT/'Compression_Study_Professor_Package'
else:
    # Portable package mode: rebuild summaries/reports from 07_Raw_Results.
    PKG=HERE.parents[2]
    ROOT=PKG
    SRC=PKG/'07_Raw_Results'
SAMPLES=100
REPS=('fp32','int16','int8')
CODECS=('bdi','fpc','best')
REAL=('bdi','fpc')
BLOCKS=(32,64,128)

def read_csv(name):
    with (SRC/name).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def num(r,k):return float(r[k])
def isum(rows,k):return sum(int(r[k]) for r in rows)
def fsum(rows,k):return sum(float(r[k]) for r in rows)
def ratio(v,c):return v/c if c else 0
def saving(v,c):return 100*(1-c/v) if v else 0
def write_csv(path,fields,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def esc(x):return html.escape(str(x))
def fmt(x,d=3):return f'{x:,.{d}f}'

manifest=json.loads((SRC/'manifest.json').read_text(encoding='utf-8'))
models=manifest['arguments']['models']
wm=read_csv('model_summary.csv')
am=read_csv('activation_model_summary.csv')
wl=read_csv('layer_summary.csv')
al=read_csv('activation_module_summary.csv')
families=read_csv('layer_family_summary.csv')

PKG.mkdir(exist_ok=True)
for d in ['01_Reports','02_Key_Results','03_Histograms_and_Distributions','04_Figures/overall','04_Figures/per_model','04_Figures/per_layer','04_Figures/weights_vs_activations','04_Figures/sparsity','04_Figures/block_size_and_layout','05_Experiment_Configuration','06_Reproducibility/analysis_scripts','06_Reproducibility/compression_code','07_Raw_Results','08_Notes_and_Limitations']:
    (PKG/d).mkdir(parents=True,exist_ok=True)

# Index aggregate source rows.
W={}
for r in wm:
    W[(r['model'],r['representation'],int(r['block_size']),r['layout'],r['codec'])]=r
A={}
for r in am:
    A[(r['model'],r['representation'],int(r['block_size']),r['tensor_role'],r['codec'])]=r

def agg_w(model,rep,block,layout,codec):
    rows=[W[(m,rep,block,layout,codec)] for m in (models if model=='ALL' else [model])]
    return {'valid':isum(rows,'valid_bytes'),'padded':isum(rows,'padded_bytes'),'comp':isum(rows,'compressed_bytes'),'elements':isum(rows,'element_count')}
def agg_a(model,rep,block,codec):
    rows=[A[(m,rep,block,role,codec)] for m in (models if model=='ALL' else [model]) for role in ('input','output')]
    return {'valid':isum(rows,'valid_bytes')/SAMPLES,'padded':isum(rows,'padded_bytes')/SAMPLES,'comp':isum(rows,'compressed_bytes')/SAMPLES,'elements':isum(rows,'element_count')/SAMPLES}

overall=[]; per_model=[]; combined_all=[]
for rep in REPS:
  for codec in CODECS:
    bases={}
    for scope in ('weights','activations','combined'):
      w=agg_w('ALL',rep,64,'model-packed',codec);a=agg_a('ALL',rep,64,codec)
      cur=w if scope=='weights' else a if scope=='activations' else {k:w[k]+a[k] for k in w}
      wb=agg_w('ALL','fp32',64,'model-packed',codec)['valid'];ab=agg_a('ALL','fp32',64,codec)['valid'];base=wb if scope=='weights' else ab if scope=='activations' else wb+ab
      mr=[]
      for m in models:
        mw=agg_w(m,rep,64,'model-packed',codec);ma=agg_a(m,rep,64,codec);mc=mw if scope=='weights' else ma if scope=='activations' else {k:mw[k]+ma[k] for k in mw};mr.append(ratio(mc['valid'],mc['comp']))
      overall.append({'scope':scope,'representation':rep,'codec':codec,'block_size_bytes':64,'weight_layout':'model-packed' if scope!='activations' else 'not_applicable','valid_bytes':cur['valid'],'padded_bytes':cur['padded'],'compressed_bytes':cur['comp'],'effective_ratio':ratio(cur['valid'],cur['comp']),'codec_only_saving_percent':saving(cur['valid'],cur['comp']),'final_percent_of_fp32':100*cur['comp']/base,'macro_average_ratio':statistics.mean(mr),'aggregation':'exact weights; activations divided by 100 inputs','source_files':'model_summary.csv; activation_model_summary.csv'})
    for m in models:
      w=agg_w(m,rep,64,'model-packed',codec);a=agg_a(m,rep,64,codec);c={k:w[k]+a[k] for k in w}
      for scope,cur in [('weights',w),('activations',a),('combined',c)]:
        wb=agg_w(m,'fp32',64,'model-packed',codec)['valid'];ab=agg_a(m,'fp32',64,codec)['valid'];base=wb if scope=='weights' else ab if scope=='activations' else wb+ab
        per_model.append({'model':m,'scope':scope,'representation':rep,'codec':codec,'block_size_bytes':64,'weight_layout':'model-packed' if scope!='activations' else 'not_applicable','valid_bytes':cur['valid'],'padded_bytes':cur['padded'],'compressed_bytes':cur['comp'],'effective_ratio':ratio(cur['valid'],cur['comp']),'codec_only_saving_percent':saving(cur['valid'],cur['comp']),'final_percent_of_fp32':100*cur['comp']/base,'source_files':'model_summary.csv; activation_model_summary.csv'})

# Codec winner labels in primary per-model table.
pm_index={(r['model'],r['scope'],r['representation'],r['codec']):r for r in per_model}
for r in per_model:
    b=pm_index[(r['model'],r['scope'],r['representation'],'bdi')]['compressed_bytes'];f=pm_index[(r['model'],r['scope'],r['representation'],'fpc')]['compressed_bytes']
    r['real_codec_winner']='BDI' if b<f else 'FPC' if f<b else 'Tie'

# Full result tables with provenance.
weight_results=[]
for r in wm:
    x=dict(r);x['source_file']='model_summary.csv';weight_results.append(x)
activation_results=[]
for r in am:
    x=dict(r);x['mean_valid_bytes_per_input']=int(r['valid_bytes'])/SAMPLES;x['mean_compressed_bytes_per_input']=int(r['compressed_bytes'])/SAMPLES;x['source_file']='activation_model_summary.csv';activation_results.append(x)
for m in models:
  for rep in REPS:
    for block in BLOCKS:
      for layout in ('layer-aligned','model-packed'):
        for codec in CODECS:
          w=agg_w(m,rep,block,layout,codec);a=agg_a(m,rep,block,codec);c={k:w[k]+a[k] for k in w};wb=agg_w(m,'fp32',block,layout,codec)['valid'];ab=agg_a(m,'fp32',block,codec)['valid']
          combined_all.append({'model':m,'representation':rep,'block_size_bytes':block,'weight_layout':layout,'codec':codec,'weight_valid_bytes':w['valid'],'activation_mean_valid_bytes_per_input':a['valid'],'combined_valid_bytes':c['valid'],'combined_padded_bytes':c['padded'],'combined_compressed_bytes':c['comp'],'effective_ratio':ratio(c['valid'],c['comp']),'codec_only_saving_percent':saving(c['valid'],c['comp']),'final_percent_of_combined_fp32':100*c['comp']/(wb+ab),'derived_from':'model_summary.csv; activation_model_summary.csv'})

# Primary per-layer / per-module table.
layer_rows=[]
for r in wl:
    if int(r['block_size'])!=64 or r['codec'] not in CODECS:continue
    x={'scope':'weights','model':r['model'],'tensor_role':'weight','tensor_name':r.get('layer_name',''),'module_type':r.get('module_type',''),'layer_family':r.get('layer_family',''),'representation':r['representation'],'codec':r['codec'],'block_size_bytes':64,'valid_bytes':int(r['valid_bytes']),'compressed_bytes':int(r['compressed_bytes']),'effective_ratio':float(r['effective_ratio']),'codec_only_saving_percent':saving(int(r['valid_bytes']),int(r['compressed_bytes'])),'representation_zero_fraction':float(r.get('representation_zero_fraction') or 0),'source_file':'layer_summary.csv'}
    layer_rows.append(x)
for r in al:
    if int(r['block_size'])!=64 or r['codec'] not in CODECS:continue
    x={'scope':'activations','model':r['model'],'tensor_role':r['tensor_role'],'tensor_name':r['module_name'],'module_type':r['module_type'],'layer_family':r['layer_family'],'representation':r['representation'],'codec':r['codec'],'block_size_bytes':64,'valid_bytes':int(r['valid_bytes']),'compressed_bytes':int(r['compressed_bytes']),'effective_ratio':float(r['effective_ratio']),'codec_only_saving_percent':saving(int(r['valid_bytes']),int(r['compressed_bytes'])),'representation_zero_fraction':float(r.get('representation_zero_fraction') or 0),'source_file':'activation_module_summary.csv'}
    layer_rows.append(x)

# Histograms and per-layer exact distributions.
hist_edges=[0,.75,1,1.05,1.1,1.25,1.5,2,3,4,8,16,32,64,float('inf')]
hist_rows=[]
for scope in ('weights','activations'):
  for rep in REPS:
    for codec in REAL:
      vals=[x['effective_ratio'] for x in layer_rows if x['scope']==scope and x['representation']==rep and x['codec']==codec and (scope=='weights' or x['tensor_role']=='output')]
      for lo,hi in zip(hist_edges[:-1],hist_edges[1:]):hist_rows.append({'scope':scope,'tensor_role':'weight' if scope=='weights' else 'output','representation':rep,'codec':codec,'block_size_bytes':64,'bin_lower_inclusive':lo,'bin_upper_exclusive':'inf' if math.isinf(hi) else hi,'count':sum(lo<=v<hi for v in vals),'source_file':'layer_summary.csv' if scope=='weights' else 'activation_module_summary.csv'})

# Aggregate block/layout comparison.
block_rows=[]
for scope in ('weights_model_packed','weights_layer_aligned','activations','combined_model_packed'):
  for rep in REPS:
    for codec in CODECS:
      for block in BLOCKS:
        layout='model-packed' if 'model_packed' in scope else 'layer-aligned'
        w=agg_w('ALL',rep,block,layout,codec);a=agg_a('ALL',rep,block,codec);cur=w if scope.startswith('weights') else a if scope=='activations' else {k:w[k]+a[k] for k in w}
        block_rows.append({'scope':scope,'representation':rep,'codec':codec,'block_size_bytes':block,'weight_layout':layout if scope!='activations' else 'not_applicable','valid_bytes':cur['valid'],'compressed_bytes':cur['comp'],'effective_ratio':ratio(cur['valid'],cur['comp']),'codec_only_saving_percent':saving(cur['valid'],cur['comp'])})

# Difference and pattern distributions.
diff_counts={};diff_stats={}
for fn,scope in [('bdi_fpc_difference_histograms.csv','weights'),('activation_bdi_fpc_difference_histograms.csv','activations')]:
  g=defaultdict(lambda:defaultdict(int))
  with (SRC/fn).open(newline='',encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
      if r['block_size']!='64':continue
      if scope=='weights' and not (r['scope']=='model' and r['layout']=='model-packed'):continue
      g[r['representation']][int(r['bdi_minus_fpc_bytes'])]+=int(r['block_count'])
  for rep,c in g.items():
    diff_counts[f'{scope}|{rep}']=sorted(c.items())
    total=sum(c.values());neg=sum(v for k,v in c.items() if k<0);pos=sum(v for k,v in c.items() if k>0);tie=c.get(0,0)
    diff_stats[f'{scope}|{rep}']={'total_blocks':total,'bdi_win_percent':100*neg/total,'fpc_win_percent':100*pos/total,'tie_percent':100*tie/total,'net_bdi_minus_fpc_bytes':sum(k*v for k,v in c.items())}
patterns={}
for fn,scope in [('pattern_histograms.csv','weights'),('activation_pattern_histograms.csv','activations')]:
  g=defaultdict(lambda:defaultdict(int))
  with (SRC/fn).open(newline='',encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
      if r['block_size']!='64':continue
      if scope=='weights' and not (r['scope']=='model' and r['layout']=='model-packed'):continue
      if scope=='activations' and r['scope']!='activation_module':continue
      g[(r['representation'],r['codec'])][r['category']]+=int(r['count'])
  for k,c in g.items():
    total=sum(c.values());patterns[f'{scope}|{k[0]}|{k[1]}']=[(n,v,100*v/total if total else 0) for n,v in sorted(c.items(),key=lambda z:z[1],reverse=True)]

# Stream activation records once for sample variability.
sample_agg=defaultdict(lambda:[0,0]); module_sample=defaultdict(lambda:[0,0]);selected=bad=0;t0=time.time()
with (SRC/'activation_summary.csv').open('r',encoding='utf-8-sig',buffering=16*1024*1024) as f:
    head=f.readline().rstrip('\r\n').split(',');ix={n:i for i,n in enumerate(head)};ncol=len(head)
    for line in f:
        a=line.rstrip('\r\n').split(',')
        if len(a)!=ncol:bad+=1;continue
        if a[ix['block_size']]!='64':continue
        model=a[ix['model']];sample=int(a[ix['sample_index']]);rep=a[ix['representation']];codec=a[ix['codec']];role=a[ix['tensor_role']];v=int(a[ix['valid_bytes']]);c=int(a[ix['compressed_bytes']]);g=sample_agg[(model,sample,rep,codec,role)];g[0]+=v;g[1]+=c
        if rep=='int8' and role=='output' and codec in REAL:
            g=module_sample[(model,a[ix['module_name']],sample,codec)];g[0]+=v;g[1]+=c
        selected+=1
sample_values={};sample_stats=[]
for rep in REPS:
  for codec in CODECS:
    vals=[]
    for s in range(SAMPLES):
      v=c=0
      for m in models:
        for role in ('input','output'):
          x=sample_agg.get((m,s,rep,codec,role));
          if x:v+=x[0];c+=x[1]
      vals.append(saving(v,c))
    sample_values[f'{rep}|{codec}']=vals
    sv=sorted(vals);sample_stats.append({'representation':rep,'codec':codec,'n':len(vals),'mean_codec_saving_percent':statistics.mean(vals),'median_codec_saving_percent':statistics.median(vals),'standard_deviation_percentage_points':statistics.pstdev(vals),'min_codec_saving_percent':min(vals),'max_codec_saving_percent':max(vals),'p05_codec_saving_percent':sv[4],'p95_codec_saving_percent':sv[94]})
mv=defaultdict(list)
for (m,n,s,c),(v,z) in module_sample.items():
    if v:mv[(m,n,c)].append(saving(v,z))
variability=[]
for (m,n,c),vals in mv.items():
    if len(vals)>=90:variability.append({'model':m,'module':n,'codec':c,'n':len(vals),'mean':statistics.mean(vals),'median':statistics.median(vals),'stddev':statistics.pstdev(vals),'min':min(vals),'max':max(vals)})
variability.sort(key=lambda x:x['stddev'],reverse=True)

# Pareto and oracle gain at primary setting.
pareto={};oracle_gain=[]
for scope in ('weights','activations'):
  for rep in REPS:
    group=defaultdict(dict)
    for x in layer_rows:
      if x['scope']!=scope or x['representation']!=rep or (scope=='activations' and x['tensor_role']!='output'):continue
      group[(x['model'],x['tensor_name'])][x['codec']]=x
    items=[]
    for k,z in group.items():
      if not all(c in z for c in CODECS):continue
      scale=SAMPLES if scope=='activations' else 1
      v=z['best']['valid_bytes']/scale;sv=max(0,(z['best']['valid_bytes']-z['best']['compressed_bytes'])/scale);gain=max(0,(min(z['bdi']['compressed_bytes'],z['fpc']['compressed_bytes'])-z['best']['compressed_bytes'])/scale)
      items.append({'model':k[0],'tensor':k[1],'valid_bytes':v,'saved_bytes':sv,'oracle_gain_bytes':gain,'ratio':z['best']['effective_ratio']})
    items.sort(key=lambda x:x['saved_bytes'],reverse=True);tot=sum(x['saved_bytes'] for x in items);cum=0
    for x in items:cum+=x['saved_bytes'];x['cumulative_saved_percent']=100*cum/tot if tot else 0
    pareto[f'{scope}|{rep}']=items
    oracle_gain.extend([dict(scope=scope,representation=rep,**x) for x in sorted(items,key=lambda x:x['oracle_gain_bytes'],reverse=True)[:20]])

# Write key CSVs.
keydir=PKG/'02_Key_Results'
write_csv(keydir/'overall_results.csv',list(overall[0].keys()),overall)
write_csv(keydir/'per_model_results.csv',list(per_model[0].keys()),per_model)
write_csv(keydir/'per_layer_results.csv',list(layer_rows[0].keys()),layer_rows)
write_csv(keydir/'weight_results.csv',list(weight_results[0].keys()),weight_results)
write_csv(keydir/'activation_results.csv',list(activation_results[0].keys()),activation_results)
write_csv(keydir/'combined_results.csv',list(combined_all[0].keys()),combined_all)
write_csv(PKG/'03_Histograms_and_Distributions'/'compression_ratio_histograms.csv',list(hist_rows[0].keys()),hist_rows)
write_csv(PKG/'03_Histograms_and_Distributions'/'activation_sample_variability.csv',list(sample_stats[0].keys()),sample_stats)

# SVG primitives.
def svg_start(w=980,h=520,title=''):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}"><style>text{{font-family:Arial,sans-serif;fill:#334155}}.t{{font-size:20px;font-weight:700;fill:#173b64}}.a{{font-size:11px}}.g{{stroke:#dbe3ec;stroke-width:1}}.b{{fill:#2d6fb7}}.c{{fill:#36a6a0}}.o{{fill:#d28b2c}}.v{{fill:#7056a6}}</style><rect width="100%" height="100%" fill="white"/><text x="28" y="34" class="t">{esc(title)}</text>']
def svg_end(parts,path):
    parts.append('</svg>');s=''.join(parts);path.write_text(s,encoding='utf-8');return s
def bar_svg(path,title,labels,series,ymax=None,ylabel='Percent'):
    w,h=980,520;p=svg_start(w,h,title);L,R,T,B=80,24,70,95;pw=w-L-R;ph=h-T-B;ymax=ymax or max(max(v for v in vals) for _,_,vals in series)*1.12 or 1
    for i in range(6):y=T+ph*i/5;val=ymax*(1-i/5);p+= [f'<line x1="{L}" y1="{y:.1f}" x2="{w-R}" y2="{y:.1f}" class="g"/><text x="{L-8}" y="{y+4:.1f}" text-anchor="end" class="a">{val:.1f}</text>']
    g=pw/len(labels);bw=min(26,g/(len(series)+1));colors=['#2d6fb7','#d28b2c','#7056a6','#36a6a0']
    for i,lab in enumerate(labels):
      cx=L+g*(i+.5)
      for j,(name,color,vals) in enumerate(series):
        v=vals[i];x=cx+(j-(len(series)-1)/2)*bw-bw*.38;y=T+ph*(1-v/ymax);p.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw*.76:.1f}" height="{T+ph-y:.1f}" fill="{color}"/>')
      p.append(f'<text x="{cx:.1f}" y="{h-B+18}" text-anchor="middle" class="a">{esc(lab)}</text>')
    for j,(name,color,vals) in enumerate(series):p+= [f'<rect x="{L+j*150}" y="48" width="12" height="12" fill="{color}"/><text x="{L+18+j*150}" y="58" class="a">{esc(name)}</text>']
    p.append(f'<text transform="translate(18 {T+ph/2}) rotate(-90)" text-anchor="middle" class="a">{esc(ylabel)}</text>');return svg_end(p,path)
def scatter_svg(path,title,points,xlabel,ylabel,xmax=100,ymax=None):
    w,h=980,520;p=svg_start(w,h,title);L,R,T,B=75,25,65,65;pw=w-L-R;ph=h-T-B;ymax=ymax or max(y for x,y,s in points)*1.05
    for i in range(6):y=T+ph*i/5;p+= [f'<line x1="{L}" y1="{y:.1f}" x2="{w-R}" y2="{y:.1f}" class="g"/><text x="{L-8}" y="{y+4:.1f}" text-anchor="end" class="a">{ymax*(1-i/5):.1f}</text>']
    for x,y,s in points:
      px=L+pw*min(x,xmax)/xmax;py=T+ph*(1-min(y,ymax)/ymax);r=1.8+min(4,math.log10(max(1,s))/2);p.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r:.1f}" fill="#2d6fb7" fill-opacity=".35"/>')
    p+= [f'<text x="{L+pw/2}" y="{h-14}" text-anchor="middle" class="a">{esc(xlabel)}</text>',f'<text transform="translate(18 {T+ph/2}) rotate(-90)" text-anchor="middle" class="a">{esc(ylabel)}</text>'];return svg_end(p,path)
def line_svg(path,title,series,xlabel,ylabel,ymax=None):
    w,h=980,520;p=svg_start(w,h,title);L,R,T,B=75,25,65,65;pw=w-L-R;ph=h-T-B;ymax=ymax or max(max(v for v in vals) for _,_,vals in series)*1.05;colors=['#2d6fb7','#d28b2c','#7056a6']
    for i in range(6):y=T+ph*i/5;p+= [f'<line x1="{L}" y1="{y:.1f}" x2="{w-R}" y2="{y:.1f}" class="g"/><text x="{L-8}" y="{y+4:.1f}" text-anchor="end" class="a">{ymax*(1-i/5):.1f}</text>']
    for j,(name,color,vals) in enumerate(series):
      pts=' '.join(f'{L+pw*i/max(1,len(vals)-1):.1f},{T+ph*(1-v/ymax):.1f}' for i,v in enumerate(vals));p.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>');p+= [f'<rect x="{L+j*160}" y="48" width="12" height="12" fill="{color}"/><text x="{L+18+j*160}" y="58" class="a">{esc(name)}</text>']
    p+= [f'<text x="{L+pw/2}" y="{h-14}" text-anchor="middle" class="a">{esc(xlabel)}</text>',f'<text transform="translate(18 {T+ph/2}) rotate(-90)" text-anchor="middle" class="a">{esc(ylabel)}</text>'];return svg_end(p,path)

# Create figures and retain inline copies.
fig={};od={x['scope']+'|'+x['representation']+'|'+x['codec']:x for x in overall}
labels=['Weights','Activations','Combined']
fig['overall']=bar_svg(PKG/'04_Figures/overall/overall_final_size_vs_fp32.svg','Final compressed size relative to FP32',labels,[(c.upper() if c!='best' else 'Oracle',{'bdi':'#2d6fb7','fpc':'#d28b2c','best':'#7056a6'}[c],[od[f'{s}|int8|{c}']['final_percent_of_fp32'] for s in ('weights','activations','combined')]) for c in CODECS],30,'Final % of FP32')
fig['wa']=bar_svg(PKG/'04_Figures/weights_vs_activations/weights_vs_activations_int8.svg','INT8 codec-only saving: weights and activations',['BDI','FPC','Oracle'],[('Weights','#2d6fb7',[od[f'weights|int8|{c}']['codec_only_saving_percent'] for c in CODECS]),('Activations','#36a6a0',[od[f'activations|int8|{c}']['codec_only_saving_percent'] for c in CODECS])],40,'Codec-only saving (%)')
fig['model']=bar_svg(PKG/'04_Figures/per_model/bdi_vs_fpc_by_model.svg','INT8 activation compression ratio by model',[m.replace('_',' ') for m in models],[('BDI','#2d6fb7',[pm_index[(m,'activations','int8','bdi')]['effective_ratio'] for m in models]),('FPC','#d28b2c',[pm_index[(m,'activations','int8','fpc')]['effective_ratio'] for m in models])],2.5,'Effective ratio')
counts=[x['count'] for x in hist_rows if x['scope']=='activations' and x['representation']=='int8' and x['codec']=='bdi'];binlabels=['<.75','.75–1','1–1.05','1.05–1.1','1.1–1.25','1.25–1.5','1.5–2','2–3','3–4','4–8','8–16','16–32','32–64','≥64']
fig['hist']=bar_svg(PKG/'04_Figures/per_layer/per_layer_compression_distribution.svg','INT8 output-module BDI ratio distribution',binlabels,[('Module count','#2d6fb7',counts)],max(counts)*1.12,'Output modules')
pts=[]
for x in layer_rows:
  if x['scope']=='activations' and x['tensor_role']=='output' and x['representation']=='int8' and x['codec']=='bdi':pts.append((100*x['representation_zero_fraction'],x['effective_ratio'],x['valid_bytes']/SAMPLES))
pts=sorted(pts,key=lambda z:(z[0],z[2]));step=max(1,len(pts)//900);pts=pts[::step]
fig['scatter']=scatter_svg(PKG/'04_Figures/sparsity/sparsity_vs_compression_ratio.svg','INT8 activation sparsity and BDI ratio',pts,'Representation zero fraction (%)','Effective ratio',100,8)
d=diff_counts['activations|int8'];dx=[x for x,c in d];dc=[math.log10(c+1) for x,c in d];fig['diff']=bar_svg(PKG/'04_Figures/per_layer/bdi_fpc_difference_histogram.svg','INT8 activation BDI − FPC per-block byte difference',[str(x) for x in dx],[("log10 count",'#7056a6',dc)],max(dc)*1.05,'log10(block count + 1)')
br={(x['scope'],x['representation'],x['codec'],x['block_size_bytes']):x for x in block_rows};fig['blocks']=bar_svg(PKG/'04_Figures/block_size_and_layout/block_size_comparison_int8.svg','INT8 codec-only saving by block size',['32 B','64 B','128 B'],[('Weights BDI','#2d6fb7',[br[('weights_model_packed','int8','bdi',b)]['codec_only_saving_percent'] for b in BLOCKS]),('Activations BDI','#36a6a0',[br[('activations','int8','bdi',b)]['codec_only_saving_percent'] for b in BLOCKS]),('Weights FPC','#d28b2c',[br[('weights_model_packed','int8','fpc',b)]['codec_only_saving_percent'] for b in BLOCKS]),('Activations FPC','#7056a6',[br[('activations','int8','fpc',b)]['codec_only_saving_percent'] for b in BLOCKS])],35,'Codec-only saving (%)')
topv=variability[:12];fig['variability']=bar_svg(PKG/'04_Figures/per_layer/activation_variability_by_layer.svg','Most variable INT8 output modules',[x['model']+' '+x['module'].split('.')[-1] for x in topv],[('Standard deviation','#2d6fb7',[x['stddev'] for x in topv])],max(x['stddev'] for x in topv)*1.12,'Percentage points')
par=pareto['activations|int8'];fig['pareto']=line_svg(PKG/'04_Figures/per_layer/bytes_saved_pareto.svg','INT8 activation bytes-saved Pareto curve',[('Cumulative saved bytes','#2d6fb7',[x['cumulative_saved_percent'] for x in par])],'Output modules sorted by saved bytes','Cumulative saved bytes (%)',100)
pat=patterns['activations|int8|bdi'];fig['patterns']=bar_svg(PKG/'04_Figures/per_layer/pattern_distribution_int8.svg','INT8 activation BDI pattern distribution',[x[0].replace('_',' ') for x in pat],[("Share",'#2d6fb7',[x[2] for x in pat])],80,'Pattern share (%)')

# Configuration and documentation.
cfg={'analysis_version':manifest['analysis_version'],'arguments':manifest['arguments'],'interpretation':manifest['interpretation'],'dataset':manifest['dataset'],'source':manifest['source'],'outputs':manifest['outputs']}
(PKG/'05_Experiment_Configuration/configuration.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
ck=[]
for m,x in manifest['checkpoints'].items():ck.append({'model':m,'checkpoint_filename':Path(x['path']).name,'checkpoint_bytes':x['bytes'],'sha256':x['sha256'],'checkpoint_included_in_package':'no'})
write_csv(PKG/'05_Experiment_Configuration/model_checkpoint_hashes.csv',list(ck[0].keys()),ck)
commands='''# Run from the repository root.\n\n# Weights-only run\npython -m compression_analysis.run --models all --representations fp32,int8,int16 --scope weights --primary-block-size 64 --block-sizes 32,64,128 --layouts layer-aligned,model-packed --plots all --output Results/bdi_fpc\n\n# Weights + 100 activation inputs (completed run represented by this package)\npython -m compression_analysis.run --models all --data weights,activations --activation-samples 100 --representations fp32,int8,int16 --primary-block-size 64 --block-sizes 32,64,128 --layouts layer-aligned,model-packed --plots all --output Results/bdi_fpc\n\n# Rebuild package reports and summarized CSVs\npython 06_Reproducibility/analysis_scripts/build_professor_package.py\n'''
(PKG/'05_Experiment_Configuration/commands_used.txt').write_text(commands,encoding='utf-8')
env=manifest['environment'];envtxt='\n'.join([f"Python: {env.get('python')}",f"Platform: {env.get('platform')}",f"Compiler: {env.get('compiler')}",f"CPU: {env.get('cpu')}",f"GPU: {json.dumps(env.get('gpu'))}",'Packages:']+[f"  {k}: {v}" for k,v in env.get('packages',{}).items()])+'\n'
(PKG/'05_Experiment_Configuration/environment.txt').write_text(envtxt,encoding='utf-8')

metrics='''# Metric definitions\n\n- **Compression ratio (effective)**: `valid_bytes / compressed_bytes`. A value of 1.0 means no reduction; values below 1.0 indicate expansion relative to valid bytes.\n- **Codec-only saving**: `100 × (1 − compressed_bytes / valid_bytes)`. This isolates BDI/FPC after a representation is selected.\n- **Final % of FP32**: `100 × compressed_bytes(representation, codec) / valid_bytes(FP32)`. This combines representation width and codec size.\n- **Representation-only saving**: FP32→INT16 is 50%; FP32→INT8 is 75% before BDI/FPC.\n- **Size-weighted aggregate**: sums valid and compressed bytes first, then calculates the ratio or saving. Large tensors/models contribute proportionally.\n- **Macro average**: arithmetic mean of per-model compression ratios. Every model has equal weight.\n- **Oracle**: per-block `min(BDI bytes, FPC bytes)`. It is a lower bound because codec-selection metadata and framing are not included.\n- **Valid bytes**: bytes corresponding to actual tensor values before terminal padding.\n- **Padded bytes**: bytes passed to the codec after zero-filling the last partial block.\n- **Compressed bytes**: byte count returned by the supplied footprint estimator. It is not a serialized output file.\n- **BDI/FPC assumptions**: FPC includes its three-bit source-pattern tags. BDI omits an explicit mode selector. The oracle also omits the BDI/FPC selector.\n- **Activation total**: cumulative captured input and output tensor volume across 100 inputs. Reports divide by 100 for mean per-input comparisons.\n- **Combined index**: weights once plus mean captured activation input+output volume per input. It is not peak live memory.\n'''
(PKG/'08_Notes_and_Limitations/metric_definitions.md').write_text(metrics,encoding='utf-8')
limits='''# Limitations\n\n- Post-quantization accuracy was not evaluated. INT8 and INT16 size results do not establish acceptable model accuracy.\n- The C implementation estimates byte footprint and does not emit a compressed stream. End-to-end decompression and bit-for-bit round-trip correctness were not tested in this run.\n- FPC includes three-bit pattern tags; BDI mode-selector metadata is omitted. Oracle BDI/FPC selector and framing overhead are omitted.\n- Per-tensor quantization scale metadata, tensor shape/index metadata, container headers and alignment beyond measured block padding are not included.\n- Activations were captured from 100 deterministic CIFAR-10 test inputs. Results may differ for other datasets, batch sizes or distribution shifts.\n- Module hooks do not directly capture functional nonlinearities without `nn.Module` objects.\n- Activation totals are observed tensor volume, not peak live memory. Tensor lifetimes and reuse were not modeled.\n- No encode/decode latency, throughput, bandwidth, power or energy measurements were collected.\n- No hardware speed or energy conclusion follows from the footprint measurements alone.\n- The combined weights + activations quantity is a derived comparison index, not a directly measured hardware memory quantity.\n'''
(PKG/'08_Notes_and_Limitations/limitations.md').write_text(limits,encoding='utf-8')

repro=f'''# Reproducing the compression study\n\n## Requirements\n\n- Python 3.10 or newer. The completed run used `{env.get('python')}`.\n- A C compiler on `PATH` (`gcc` or `clang`). The completed run used `{env.get('compiler')}`.\n- Python packages listed in `requirements.txt`.\n- Repository root containing `compression_analysis/`, `BDICompression/compression.c`, CIPHER model sources, checkpoints and CIFAR-10 data.\n\n## Install\n\n```powershell\npython -m pip install -r 06_Reproducibility/requirements.txt\n```\n\n## Commands\n\n```powershell\n{commands.split('# Rebuild')[0].strip()}\n```\n\nExpected raw outputs are written to `Results/bdi_fpc/`. The package copies them unchanged into `07_Raw_Results/`.\n\n## Checkpoints\n\nCheckpoint binaries are not included because they total approximately 324 MiB. Filenames, byte counts and SHA-256 hashes are in `../05_Experiment_Configuration/model_checkpoint_hashes.csv`. Place matching files in the project checkpoint directory used by `compression_analysis/models.py`. Model source hashes are recorded in `experiment_manifest.json`.\n\n## Activation inputs\n\nThe completed run used 100 deterministic CIFAR-10 test inputs with seed 0. Inputs and outputs from registered modules were captured; functional operations without modules are outside hook coverage. Each captured activation tensor was compressed independently and terminal-padded.\n\n## Regenerate reports and summaries\n\nPlace the package builder at the repository root or run it from its package location after adjusting `ROOT` to the repository root:\n\n```powershell\npython 06_Reproducibility/analysis_scripts/build_professor_package.py\n```\n\n## Verification\n\n1. Confirm `manifest.json` reports status `complete`.\n2. Compare checkpoint and C-source SHA-256 values with `05_Experiment_Configuration/`.\n3. Recompute `valid_bytes / compressed_bytes` for representative rows in `02_Key_Results/`.\n4. Confirm aggregate weight rows reconcile to `model_summary.csv` and activation rows reconcile to `activation_model_summary.csv` after dividing cumulative activation bytes by 100.\n5. Use `PACKAGE_MANIFEST.csv` for package file sizes and hashes.\n\n## Platform notes\n\nThe recorded run used Windows 11 and CPU-only PyTorch. Path separators and compiler invocation may need adjustment on Linux/macOS. The supplied C estimator behavior should remain unchanged.\n'''
(PKG/'06_Reproducibility/README_REPRODUCE.md').write_text(repro,encoding='utf-8')
req_source=ROOT/'compression_analysis/requirements.txt'
if req_source.exists():
    (PKG/'06_Reproducibility/requirements.txt').write_text(req_source.read_text(encoding='utf-8'),encoding='utf-8')

# Technical report data and HTML.
report_data={'overall':overall,'per_model':per_model,'block_rows':block_rows,'layer_rows':layer_rows,'sample_stats':sample_stats,'variability':variability[:60],'diff_stats':diff_stats,'patterns':patterns,'pareto_summary':{k:{'layers':len(v),'top10_share':v[9]['cumulative_saved_percent'] if len(v)>9 else 100,'layers_to_80':next((i+1 for i,x in enumerate(v) if x['cumulative_saved_percent']>=80),len(v))} for k,v in pareto.items()},'oracle_gain':oracle_gain,'manifest':{'analysis_version':manifest['analysis_version'],'arguments':manifest['arguments'],'interpretation':manifest['interpretation'],'source':manifest['source'],'completed_utc':manifest['completed_utc'],'elapsed_seconds':manifest['elapsed_seconds']},'checkpoints':ck,'stream_validation':{'selected_rows':selected,'malformed_rows':bad,'seconds':time.time()-t0}}
fig_html=''.join(fig.values())
def static_rows(rows,cols,limit=None):
    use=rows if limit is None else rows[:limit]
    return ''.join('<tr>'+''.join(f'<td class="{("num" if isinstance(r.get(c),(int,float)) else "")}">{fmt(r.get(c),3) if isinstance(r.get(c),float) else esc(r.get(c,""))}</td>' for c in cols)+'</tr>' for r in use)
overall_cols=['scope','representation','codec','valid_bytes','compressed_bytes','effective_ratio','codec_only_saving_percent','final_percent_of_fp32','macro_average_ratio']
pm_cols=['model','scope','representation','codec','compressed_bytes','effective_ratio','codec_only_saving_percent','final_percent_of_fp32','real_codec_winner']
block_cols=['scope','representation','codec','block_size_bytes','weight_layout','compressed_bytes','effective_ratio','codec_only_saving_percent']
style='''<style>:root{--ink:#1f2937;--muted:#64748b;--line:#d7dee8;--navy:#173b64;--blue:#2d6fb7;--wash:#f5f7fa}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#eef2f6;color:var(--ink);font:14px/1.5 Arial,sans-serif}.page{max-width:1280px;margin:auto;background:#fff;min-height:100vh}.hero{padding:46px 60px 34px;border-bottom:4px solid var(--navy)}h1{font-size:38px;margin:0 0 10px;color:var(--navy)}.subtitle{color:#475569;font-size:17px;max-width:930px}.meta{display:flex;gap:8px;flex-wrap:wrap;margin-top:18px}.pill{border:1px solid #b9c6d5;border-radius:999px;padding:4px 9px;font-size:11px;color:#42546a}nav{position:sticky;top:0;z-index:4;background:#fff;padding:11px 60px;border-bottom:1px solid var(--line);display:flex;gap:15px;flex-wrap:wrap}nav a{color:#52667d;text-decoration:none;font-weight:700;font-size:12px}main{padding:20px 60px 70px}section{padding:27px 0;border-bottom:1px solid var(--line);scroll-margin-top:60px}h2{color:var(--navy);font-size:24px;margin:0 0 8px}h3{color:var(--navy);font-size:16px;margin:22px 0 8px}.lead{font-size:16px;color:#475569;max-width:980px}.note{border-left:4px solid #7c8da1;background:#f6f8fb;padding:12px 15px;margin:14px 0}.warning{border-left-color:#c78322;background:#fff8e8}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:16px 0}.figure{border:1px solid var(--line);border-radius:8px;padding:10px;background:white;overflow:hidden}.figure svg{width:100%;height:auto;display:block}.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:7px;margin:12px 0;max-height:650px}table{border-collapse:collapse;width:100%;font-size:12px}th{position:sticky;top:0;background:#edf2f7;color:#405268;text-transform:uppercase;font-size:10px;letter-spacing:.03em}th,td{padding:8px 9px;border-bottom:1px solid #e5eaf0;text-align:left;white-space:nowrap}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}.kpi{border:1px solid var(--line);border-top:3px solid var(--blue);padding:14px}.kpi b{display:block;font-size:25px;color:var(--navy)}.small{font-size:11px;color:var(--muted)}details{margin:12px 0}summary{cursor:pointer;color:var(--navy);font-weight:700}.controls{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}.controls select,.controls input{padding:6px 8px;border:1px solid var(--line);border-radius:5px}footer{padding:24px 60px;background:#f4f7fa;color:#64748b;font-size:11px}@media(max-width:850px){.hero,main,nav,footer{padding-left:24px;padding-right:24px}.grid,.kpis{grid-template-columns:1fr}nav{position:static}}</style>'''
tech=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Compression Results Technical Report</title>{style}</head><body><div class="page"><header class="hero"><h1>Compression Results Technical Report</h1><p class="subtitle">Neutral technical evidence report for BDI and FPC footprint estimates on checkpoint weights and captured runtime activations.</p><div class="meta"><span class="pill">9 models</span><span class="pill">100 activation inputs</span><span class="pill">FP32 / INT16 / INT8</span><span class="pill">32 / 64 / 128-byte blocks</span><span class="pill">Analysis v{manifest['analysis_version']}</span></div></header><nav><a href="#definition">Definition</a><a href="#overall">Overall</a><a href="#models">Models</a><a href="#layers">Layers</a><a href="#structure">Structure</a><a href="#blocks">Blocks</a><a href="#variability">Variability</a><a href="#oracle">Oracle</a><a href="#status">Status</a><a href="#appendix">Appendix</a></nav><main>
<section id="definition"><h2>1. Experiment definition</h2><p class="lead">The report presents measured estimator outputs and explicitly labeled derived metrics. All displayed values were recomputed from the raw result CSVs included in the package.</p><div class="table-wrap"><table><tbody><tr><th>Models</th><td>{', '.join(models)}</td></tr><tr><th>Activation inputs</th><td>100 deterministic CIFAR-10 test inputs, seed 0</td></tr><tr><th>Representations</th><td>FP32, per-tensor dynamic fixed-point INT16 and INT8</td></tr><tr><th>Tensor selection</th><td>Selected checkpoint weight parameters; registered module inputs and outputs</td></tr><tr><th>Blocks</th><td>32, 64 and 128 bytes; 64-byte primary configuration</td></tr><tr><th>Layouts</th><td>Weights: layer-aligned and model-packed. Activations: each tensor independently terminal-padded.</td></tr><tr><th>Estimator</th><td>Unmodified compression.c return values through the analysis bridge</td></tr><tr><th>Metadata</th><td>FPC three-bit tags included; explicit BDI mode selector excluded; oracle selector excluded</td></tr><tr><th>C source SHA-256</th><td><code>{manifest['source']['sha256']}</code></td></tr><tr><th>Completed</th><td>{manifest['completed_utc']} ({manifest['elapsed_seconds']:.1f} s)</td></tr></tbody></table></div><p class="small">Commands, environment, checkpoint hashes and the original manifest are supplied in 05_Experiment_Configuration.</p></section>
<section id="overall"><h2>2. Overall results</h2><div class="kpis"><div class="kpi"><span>Combined FP32 valid bytes</span><b>{od['combined|fp32|bdi']['valid_bytes']/1048576:.2f} MiB</b></div><div class="kpi"><span>Combined INT8 + BDI</span><b>{od['combined|int8|bdi']['final_percent_of_fp32']:.3f}%</b><small>of FP32</small></div><div class="kpi"><span>INT8 activation BDI saving</span><b>{od['activations|int8|bdi']['codec_only_saving_percent']:.3f}%</b></div><div class="kpi"><span>INT8 combined oracle</span><b>{od['combined|int8|best']['final_percent_of_fp32']:.3f}%</b></div></div><div class="grid"><div class="figure">{fig['overall']}</div><div class="figure">{fig['wa']}</div></div><p class="note">Raw INT16 and INT8 valid bytes are 50% and 25% of FP32. Codec-only saving is calculated relative to the selected representation. Final % of FP32 combines both effects.</p></section>
<section id="models"><h2>3. Per-model results</h2><div class="figure">{fig['model']}</div><p class="note">The figure includes all nine models and both real codecs for INT8 activation volume. Exact FP32, INT16 and INT8 results are in Appendix B and per_model_results.csv.</p><div class="table-wrap"><table><thead><tr>{''.join('<th>'+esc(c)+'</th>' for c in pm_cols)}</tr></thead><tbody>{static_rows(per_model,pm_cols,81)}</tbody></table></div><p class="small">First 81 primary rows shown here; Appendix B is generated from the complete embedded 243-row table.</p></section>
<section id="layers"><h2>4. Per-layer and per-tensor results</h2><div class="grid"><div class="figure">{fig['hist']}</div><div class="figure">{fig['pareto']}</div></div><div class="figure">{fig['scatter']}</div><p class="note">The histogram uses the full output-module population at 64 bytes. The scatter displays a stratified sample for legibility; the embedded layer table and per_layer_results.csv retain all primary layer/module rows.</p></section>
<section id="structure"><h2>5. Histograms, patterns and structure</h2><div class="grid"><div class="figure">{fig['diff']}</div><div class="figure">{fig['patterns']}</div></div><div class="table-wrap"><table><thead><tr><th>Scope / representation</th><th class="num">Blocks</th><th class="num">BDI wins %</th><th class="num">FPC wins %</th><th class="num">Ties %</th><th class="num">Net BDI−FPC bytes</th></tr></thead><tbody>{''.join(f'<tr><td>{esc(k)}</td><td class="num">{v["total_blocks"]:,}</td><td class="num">{v["bdi_win_percent"]:.3f}</td><td class="num">{v["fpc_win_percent"]:.3f}</td><td class="num">{v["tie_percent"]:.3f}</td><td class="num">{v["net_bdi_minus_fpc_bytes"]:,}</td></tr>' for k,v in diff_stats.items())}</tbody></table></div><p class="note">Block-win frequency and byte totals are reported separately. Equal win counts do not imply equal compressed bytes because winning margins differ.</p></section>
<section id="blocks"><h2>6. Block size and layout</h2><div class="figure">{fig['blocks']}</div><p class="note">Activation rows do not have model-packed variants; each captured tensor is terminal-padded independently. Weight and combined comparisons identify the weight layout explicitly.</p><div class="table-wrap"><table><thead><tr>{''.join('<th>'+esc(c)+'</th>' for c in block_cols)}</tr></thead><tbody>{static_rows(block_rows,block_cols)}</tbody></table></div></section>
<section id="variability"><h2>7. Activation variability</h2><div class="grid"><div class="figure">{line_svg(PKG/'04_Figures/per_layer/activation_saving_across_inputs.svg','Activation codec saving across 100 inputs',[('INT8 BDI','#2d6fb7',sample_values['int8|bdi']),('INT8 FPC','#d28b2c',sample_values['int8|fpc'])],'Input index','Codec-only saving (%)')}</div><div class="figure">{fig['variability']}</div></div><div class="table-wrap"><table><thead><tr>{''.join('<th>'+esc(c)+'</th>' for c in sample_stats[0])}</tr></thead><tbody>{static_rows(sample_stats,list(sample_stats[0].keys()))}</tbody></table></div><p class="small">The raw activation stream validation selected {selected:,} 64-byte rows and encountered {bad} malformed rows.</p></section>
<section id="oracle"><h2>8. Contribution and oracle analysis</h2><p class="lead">Pareto curves rank tensors by absolute bytes saved. Oracle gain is calculated against the smaller of BDI and FPC for the same tensor, before selector/framing overhead.</p><div class="table-wrap"><table><thead><tr><th>Scope</th><th>Rep.</th><th>Model</th><th>Tensor</th><th class="num">Oracle gain bytes</th><th class="num">Saved bytes</th><th class="num">Ratio</th></tr></thead><tbody>{''.join(f'<tr><td>{x["scope"]}</td><td>{x["representation"]}</td><td>{x["model"]}</td><td><code>{esc(x["tensor"])}</code></td><td class="num">{x["oracle_gain_bytes"]:,.1f}</td><td class="num">{x["saved_bytes"]:,.1f}</td><td class="num">{x["ratio"]:.3f}</td></tr>' for x in sorted(oracle_gain,key=lambda x:x['oracle_gain_bytes'],reverse=True)[:40])}</tbody></table></div></section>
<section id="status"><h2>9. Accuracy, correctness and operational status</h2><div class="table-wrap"><table><thead><tr><th>Item</th><th>Status</th><th>Basis</th></tr></thead><tbody><tr><td>Post-quantization accuracy</td><td>Not evaluated</td><td>No accuracy/evaluation result file was present.</td></tr><tr><td>BDI/FPC decompression round trip</td><td>Not evaluated end-to-end</td><td>The source is a footprint estimator and does not emit a compressed stream.</td></tr><tr><td>Latency / throughput / bandwidth / energy</td><td>Not measured</td><td>No operational benchmark output was present.</td></tr><tr><td>Activation stability</td><td>Measured over 100 inputs</td><td>Per-input summaries are derived from activation_summary.csv.</td></tr></tbody></table></div></section>
<section id="appendix"><h2>Appendices</h2><details open><summary>Appendix A — complete overall primary table (27 rows)</summary><div class="table-wrap"><table><thead><tr>{''.join('<th>'+esc(c)+'</th>' for c in overall_cols)}</tr></thead><tbody>{static_rows(overall,overall_cols)}</tbody></table></div></details><details><summary>Appendix B — complete per-model primary table (243 rows)</summary><div class="table-wrap"><table><thead><tr>{''.join('<th>'+esc(c)+'</th>' for c in pm_cols)}</tr></thead><tbody>{static_rows(per_model,pm_cols)}</tbody></table></div></details><details><summary>Appendix C — complete block/layout aggregate table ({len(block_rows)} rows)</summary><div class="table-wrap"><table><thead><tr>{''.join('<th>'+esc(c)+'</th>' for c in block_cols)}</tr></thead><tbody>{static_rows(block_rows,block_cols)}</tbody></table></div></details><details open><summary>Appendix D — complete primary layer/module data ({len(layer_rows):,} rows, filterable and paged)</summary><div class="controls"><input id="lf" placeholder="Filter model/tensor/family"><select id="ls"><option value="all">All scopes</option><option value="weights">Weights</option><option value="activations">Activations</option></select><span id="lc" class="small"></span></div><div class="table-wrap"><table id="lt"><thead><tr><th>Scope</th><th>Model</th><th>Role</th><th>Tensor</th><th>Family</th><th>Rep.</th><th>Codec</th><th class="num">Valid bytes</th><th class="num">Compressed</th><th class="num">Ratio</th><th class="num">Zero fraction</th></tr></thead><tbody></tbody></table></div><div class="controls"><button id="prev">Previous</button><button id="next">Next</button><span id="page" class="small"></span></div></details><details><summary>Appendix E — checkpoint hashes</summary><div class="table-wrap"><table><thead><tr><th>Model</th><th>Filename</th><th class="num">Bytes</th><th>SHA-256</th></tr></thead><tbody>{''.join(f'<tr><td>{x["model"]}</td><td>{x["checkpoint_filename"]}</td><td class="num">{x["checkpoint_bytes"]:,}</td><td><code>{x["sha256"]}</code></td></tr>' for x in ck)}</tbody></table></div></details></section>
</main><footer>Technical report generated from the original CSV outputs in Results/bdi_fpc. No external assets are required.</footer></div><script id="data" type="application/json">{json.dumps(report_data,separators=(',',':'))}</script><script>(function(){{var d=JSON.parse(document.getElementById('data').textContent),rows=d.layer_rows,page=0,size=250;function draw(){{var q=document.getElementById('lf').value.toLowerCase(),s=document.getElementById('ls').value,f=rows.filter(function(x){{return (s==='all'||x.scope===s)&&(!q||(x.model+' '+x.tensor_name+' '+x.layer_family).toLowerCase().includes(q))}}),pages=Math.max(1,Math.ceil(f.length/size));page=Math.min(page,pages-1);document.querySelector('#lt tbody').innerHTML=f.slice(page*size,(page+1)*size).map(function(x){{return '<tr><td>'+x.scope+'</td><td>'+x.model+'</td><td>'+x.tensor_role+'</td><td><code>'+x.tensor_name.replace(/&/g,'&amp;').replace(/</g,'&lt;')+'</code></td><td>'+x.layer_family+'</td><td>'+x.representation.toUpperCase()+'</td><td>'+x.codec.toUpperCase()+'</td><td class=num>'+x.valid_bytes.toLocaleString()+'</td><td class=num>'+x.compressed_bytes.toLocaleString()+'</td><td class=num>'+x.effective_ratio.toFixed(4)+'</td><td class=num>'+(100*x.representation_zero_fraction).toFixed(2)+'%</td></tr>'}}).join('');document.getElementById('lc').textContent=f.length.toLocaleString()+' matching rows';document.getElementById('page').textContent='Page '+(page+1)+' of '+pages}}document.getElementById('lf').oninput=function(){{page=0;draw()}};document.getElementById('ls').onchange=function(){{page=0;draw()}};document.getElementById('prev').onclick=function(){{page=Math.max(0,page-1);draw()}};document.getElementById('next').onclick=function(){{page++;draw()}};draw()}})();</script></body></html>'''
package_report=PKG/'01_Reports/02_Technical_Results_Report.html'
tech_path=(SRC/'compression_results_technical.html') if SRC.parent.name=='Results' else package_report
tech_path.write_text(tech,encoding='utf-8')
if tech_path.resolve()!=package_report.resolve():shutil.copy2(tech_path,package_report)
explained_source=SRC/'report_analysis_explained_weightsandactivations.html'
if explained_source.exists():shutil.copy2(explained_source,PKG/'01_Reports/01_Explained_Report.html')

# Top-level package README.
readme='''# Compression Study Professor Package\n\nThis package contains reports, summarized results, raw evidence, configuration, figures and reproducibility code for the BDI/FPC weights-and-activations compression study.\n\n## What this package contains\n\n- `01_Reports/01_Explained_Report.html` — best place to start; visual explanation of the experiment, storage sources and limits.\n- `01_Reports/02_Technical_Results_Report.html` — neutral technical evidence report with complete primary tables and methodology.\n- `02_Key_Results/` — clean summarized CSVs for overall, model, layer, weight, activation and combined results.\n- `03_Histograms_and_Distributions/` — raw and derived histogram/distribution CSVs.\n- `04_Figures/` — selected standalone SVG figures grouped by topic.\n- `05_Experiment_Configuration/` — manifest, configuration, checkpoint hashes, commands and environment.\n- `06_Reproducibility/` — instructions, analysis code, C compression source and requirements.\n- `07_Raw_Results/` — original unmodified experimental CSV/JSON outputs used by the reports.\n- `08_Notes_and_Limitations/` — metric definitions, assumptions and factual limitations.\n- `PACKAGE_MANIFEST.csv` — package file list with byte sizes and SHA-256 hashes.\n\n## Recommended reading order\n\n1. Open `01_Reports/01_Explained_Report.html`.\n2. Use `01_Reports/02_Technical_Results_Report.html` for detailed evidence.\n3. Inspect `02_Key_Results/` for summarized numerical data.\n4. Inspect `07_Raw_Results/` for original experimental output.\n5. Use `06_Reproducibility/README_REPRODUCE.md` to reproduce the study.\n\n## Scope and important caveats\n\n- Quantized model accuracy was **not evaluated**.\n- End-to-end encoded-stream decompression correctness was **not verified**; the C implementation estimates footprint and does not emit a stream.\n- FPC includes its three-bit tags. BDI selector metadata and oracle selector/framing overhead are excluded.\n- Latency, throughput, bandwidth, power and energy were **not measured**.\n- Activation results use 100 deterministic CIFAR-10 test inputs and may depend on the workload.\n- Checkpoint binaries are omitted; filenames, sizes and SHA-256 hashes are included.\n\n## Data traceability\n\nEvery summarized CSV contains source-file fields or a `derived_from` field. Metric formulas are defined in `08_Notes_and_Limitations/metric_definitions.md`. Original result files are copied unchanged into `07_Raw_Results/`.\n'''
(PKG/'README.md').write_text(readme,encoding='utf-8')

# Preserve this generator in the package for reproducibility.
builder_dest=PKG/'06_Reproducibility/analysis_scripts/build_professor_package.py'
if HERE.resolve()!=builder_dest.resolve():shutil.copy2(HERE,builder_dest)

# Package-wide file manifest. The manifest excludes itself to avoid a recursive hash.
manifest_rows=[]
for fp in sorted(x for x in PKG.rglob('*') if x.is_file() and x.name!='PACKAGE_MANIFEST.csv'):
    h=hashlib.sha256()
    with fp.open('rb') as f:
        for chunk in iter(lambda:f.read(16*1024*1024),b''):h.update(chunk)
    manifest_rows.append({'relative_path':fp.relative_to(PKG).as_posix(),'bytes':fp.stat().st_size,'sha256':h.hexdigest()})
write_csv(PKG/'PACKAGE_MANIFEST.csv',['relative_path','bytes','sha256'],manifest_rows)
print(json.dumps({'technical_report':str(tech_path),'package':str(PKG),'layer_rows':len(layer_rows),'selected_activation_rows':selected,'bad_activation_rows':bad,'figures':len(fig),'summary_csvs':6},indent=2))
