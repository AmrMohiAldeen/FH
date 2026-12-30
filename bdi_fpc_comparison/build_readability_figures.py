"""Create annotated matrices and coverage charts directly from existing tables."""
from pathlib import Path
import csv,os,json
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
FIG=OUT/'readability_figures';FIG.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(OUT/'layer_figures/mpl_config')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
physical=read(ROOT/'experiments_report_v2/tables/weight_widths_all_models_20261019/physical_sizes.csv')
best=read(ROOT/'experiments_report_v2/tables/weight_widths_all_models_20261019/best_measured_widths.csv')
acc=read(ROOT/'Results3/full_accuracy_20261019/accuracy.csv')
modes=read(ROOT/'professor_report/tables/validated_codec_modes.csv')
names={'cct':'CCT','convnextv2_nano':'ConvNeXtV2 Nano','densenet121':'DenseNet121','googlenet':'GoogLeNet','inception_v3':'Inception v3','mobilenet_v2':'MobileNetV2','mobilenet_v4':'MobileNetV4','resnet18':'ResNet18','vgg16_bn':'VGG16 BN'}
exports={}; count=0
def save(fig,name,records):
    global count
    fig.savefig(FIG/(name+'.png'),dpi=230,bbox_inches='tight');fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    exports[name]=records;count+=1
def matrix(name,values,labels,columns,annotations,scale=(0,100),cmap='Blues',bar_label='Percent',height=3.6,records=None,side=None):
    a=np.array(values,dtype=float)
    fig,ax=plt.subplots(figsize=(10,height),layout='constrained')
    im=ax.imshow(a,aspect='auto',vmin=scale[0],vmax=scale[1],cmap=cmap)
    ax.set_xticks(range(len(columns)),columns);ax.set_yticks(range(len(labels)),labels)
    ax.tick_params(axis='both',length=0,pad=7)
    ax.set_xticks(np.arange(-.5,a.shape[1],1),minor=True);ax.set_yticks(np.arange(-.5,a.shape[0],1),minor=True)
    ax.grid(which='minor',color='white',lw=1.3);ax.tick_params(which='minor',length=0)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            rgba=im.cmap(im.norm(a[i,j]));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
            ax.text(j,i,annotations[i][j],ha='center',va='center',fontsize=12 if len(columns)<5 else 10.5,color='white' if lum<.5 else '#102d42')
    if len(columns)>5:plt.setp(ax.get_xticklabels(),rotation=40,ha='right',fontsize=10)
    if side:
        ax.set_xlim(-.5,a.shape[1]+.62)
        ax.text(a.shape[1]+.05,-.88,'Smaller',ha='center',va='center',weight='bold',fontsize=9)
        for i,v in enumerate(side):ax.text(a.shape[1]+.05,i,v,ha='center',va='center',fontsize=9,color='#102d42')
    fig.colorbar(im,ax=ax,shrink=.85,pad=.025,label=bar_label)
    save(fig,name,records if records is not None else {'rows':labels,'columns':columns,'values':values})
for b in (64,128,256,512):
    vals=[];ann=[];wins=[]
    for m in names:
        r={c:next(x for x in physical if x['model']==m and x['representation']=='int8' and x['policy']=='dynamic' and x['logical_bytes']==str(b) and x['population']=='complete_blocks' and x['accounting']=='packed' and x['codec']==c) for c in ('bdi','fpc')}
        v=[float(r[c]['saved_percent']) for c in ('bdi','fpc')];vals.append(v);ann.append([f'{x:.2f}%' for x in v])
        a,z=[int(r[c]['encoded_bytes']) for c in ('bdi','fpc')];wins.append('Tie' if a==z else 'BDI' if a<z else 'FPC')
    matrix('blocks_'+str(b),vals,list(names.values()),['BDI saving','FPC saving'],ann,scale=(-2,75),cmap='YlGnBu',bar_label='Saving (%)',height=3.55,side=wins)
vals=[];ann=[]
for m in names:
    r={c:next(x for x in best if x['model']==m and x['representation']=='int8' and x['policy']=='dynamic' and x['codec']==c) for c in ('bdi','fpc')}
    v=[float(r[c]['saved_with_scales_percent']) for c in ('bdi','fpc')];vals.append(v)
    ann.append([f"{v[i]:.2f}%  |  B = {r[c]['best_measured_width']}" for i,c in enumerate(('bdi','fpc'))])
matrix('best_width',vals,list(names.values()),['BDI: saving and best width (bytes)','FPC: saving and best width (bytes)'],ann,scale=(-2,75),cmap='YlGnBu',bar_label='Saving (%)',height=3.85)
policies=['fp32','dynamic_w16','dynamic_w8','channel_w8','dynamic_wa16','dynamic_wa8','channel_wa8','tensor_keep1d_w8','channel_all_w8','tensor_keep1d_wa8','channel_all_wa8']
labels=['FP32','W16','W8','C-W8','WA16','WA8','C-WA8','T-keep1D\nW8','C-all\nW8','T-keep1D\nWA8','C-all\nWA8']
vals=[];deltas=[]
for m in names:
    rs={x['policy']:x for x in acc if x['model']==m}
    assert all(int(rs[p]['n'])==10000 for p in policies)
    row=[float(rs[p]['accuracy_percent']) for p in policies];vals.append(row)
    deltas.append([float(rs[p]['accuracy_drop_pp']) for p in policies[1:]])
matrix('accuracy_matrix',vals,list(names.values()),labels,[[f'{v:.2f}' for v in r] for r in vals],height=5.3,bar_label='Top-1 accuracy (%)')
matrix('accuracy_changes',deltas,list(names.values()),labels[1:],[[f'{v:+.2f}' for v in r] for r in deltas],height=4.6,scale=(-.5,.5),cmap='RdBu_r',bar_label='FP32 accuracy minus policy accuracy (pp)')
patterns=['000: zero words in runs','001: signed 4-bit','010: signed 8-bit','011: signed 16-bit','100: zero low halfword','101: two byte-sized halfwords','110: repeated byte','111: literal word']
pv=[]
for i in range(8):
    row=[]
    for m in ('googlenet','inception_v3'):
        rs=[r for r in modes if r['model']==m and r['role']=='weights' and r['representation']=='int8' and r['policy']=='dynamic' and r['logical_bytes']=='64' and r['codec']=='fpc' and r['mode']=='fpc']
        den=sum(sum(int(float(r[f'pattern_{j:03b}_count'])) for j in range(8)) for r in rs)
        row.append(100*sum(int(float(r[f'pattern_{i:03b}_count'])) for r in rs)/den)
    pv.append(row)
matrix('fpc_patterns',pv,patterns,['GoogLeNet','Inception v3'],[[f'{x:.2f}%' for x in r] for r in pv],height=3.65,bar_label='Share of words in FPC compressed blocks (%)')
fv=[];fl=[]
for m in ('googlenet','inception_v3','resnet18','vgg16_bn'):
    for c in ('bdi','fpc'):
        row=[]
        for fmt in ('packed','framed','fallback'):
            r=next(x for x in physical if x['model']==m and x['representation']=='int8' and x['policy']=='dynamic' and x['logical_bytes']=='64' and x['codec']==c and x['population']=='all_including_unpadded_tails' and x['accounting']==fmt)
            row.append(float(r['saved_with_scales_percent']))
        fv.append(row);fl.append(names[m]+' / '+c.upper())
matrix('format_costs',fv,fl,['Packed','Framed','Fallback'],[[f'{x:.2f}%' for x in r] for r in fv],scale=(-12,75),cmap='YlGnBu',height=3.55,bar_label='Saving incl. tails and scales (%)')
fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained');y=np.arange(9);records=[]
for c,color,offset in [('bdi','#2875aa',-.18),('fpc','#d58a22',.18)]:
    v=[]
    for m in names:
        r=next(x for x in physical if x['model']==m and x['representation']=='int8' and x['policy']=='dynamic' and x['logical_bytes']=='64' and x['codec']==c and x['accounting']=='packed' and x['population']=='complete_blocks')
        v.append(float(r['fit_half']));records.append({'model':m,'codec':c,'fit_percent':float(r['fit_half']),'overflow_percent':100-float(r['fit_half'])})
    ax.barh(y+offset,v,height=.32,color=color,label=c.upper())
    for i,val in enumerate(v):ax.text(val+.7,i+offset,f'{val:.2f}%',va='center',fontsize=8,color=color)
ax.set_yticks(y,list(names.values()));ax.invert_yaxis();ax.set_xlim(0,87);ax.set_xlabel('Complete 64-byte blocks fitting in a 32-byte slot (%)');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.legend(frameon=False,loc='lower right')
save(fig,'half_slot',records)
(FIG/'chart_data.json').write_text(json.dumps(exports,indent=2),encoding='utf-8')
print(f'Saved {count} readability figures; accuracy matrix includes 99 measured results.')
