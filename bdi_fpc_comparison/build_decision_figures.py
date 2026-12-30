from pathlib import Path
import os,json
OUT=Path(__file__).resolve().parent
FIG=OUT/'decision_figures';FIG.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(OUT/'layer_figures/mpl_config')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
data=json.loads((OUT/'decision_data.json').read_text())
BLUE='#2875aa';GOLD='#d58a22';GRAY='#dbe2e8'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
def save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=210,bbox_inches='tight');fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,3.25),layout='constrained')
r=data['matched'];labels=[x['label'] for x in r];left=np.zeros(len(r))
for k,color,label in [('bdi_win_percent',BLUE,'BDI wins'),('fpc_win_percent',GOLD,'FPC wins'),('tie_percent',GRAY,'Tie')]:
    vals=[float(x[k]) for x in r];axes[0].barh(labels,vals,left=left,color=color,label=label);left+=vals
axes[0].invert_yaxis();axes[0].set_xlim(0,100);axes[0].set_xlabel('Share of identical source blocks (%)');axes[0].set_title('How often does each codec win?');axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.19),ncol=3,fontsize=8,frameon=False)
y=np.arange(len(r));h=.34
for k,color,offset,label in [('bdi_mean_advantage',BLUE,-h/2,'BDI'),('fpc_mean_advantage',GOLD,h/2,'FPC')]:axes[1].barh(y+offset,[float(x[k]) for x in r],h,color=color,label=label)
axes[1].set_yticks(y,labels);axes[1].invert_yaxis();axes[1].set_xlabel('Mean bytes saved over the other codec\nONLY on blocks where that codec wins');axes[1].set_title('How large is a winning advantage?');axes[1].legend(frameon=False)
save(fig,'matched')
fig,axes=plt.subplots(1,2,figsize=(10,3.35),layout='constrained')
for ax,codec,title in zip(axes,['bdi','fpc'],['BDI selected block modes','FPC selected block modes']):
    left=np.zeros(len(r))
    cats=[('zero',BLUE,'All-zero'),('repeat_8byte','#75aecf','Repeat 8 B'),('base_delta',GOLD,'Base/delta'),('raw',GRAY,'RAW')] if codec=='bdi' else [('fpc',GOLD,'Pattern-compressed'),('raw',GRAY,'RAW')]
    for key,color,label in cats:
        vals=[data['mode_shares'][x['model']][codec].get(key,0) for x in r]
        ax.barh(labels,vals,left=left,color=color,label=label);left+=vals
    ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Share of complete 64-byte blocks (%)');ax.set_title(title);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,fontsize=8,frameon=False)
save(fig,'modes')
fig,axes=plt.subplots(1,2,figsize=(10,5.35),layout='constrained')
for ax,c in zip(axes,['bdi','fpc']):
    r=data['representation'];a=np.array([[x[c][k]['saving'] for k in data['rep_keys']] for x in r])
    im=ax.imshow(a,cmap='YlGnBu',vmin=-5,vmax=75,aspect='auto')
    ax.set_xticks(range(4),['FP32','INT16\ntensor','INT8\ntensor','INT8\nchannel']);ax.set_yticks(range(9),[x['label'] for x in r]);ax.set_title(c.upper()+' best measured width')
    for i,row in enumerate(r):
        for j,k in enumerate(data['rep_keys']):
            v=row[c][k];ax.text(j,i,f"{v['saving']:.2f}%\n{v['width']} B",ha='center',va='center',fontsize=8,color='white' if v['saving']>40 else '#172e40')
fig.colorbar(im,ax=axes,shrink=.7,label='Saving vs represented source bytes (%)')
save(fig,'representations')
fig,ax=plt.subplots(figsize=(10,2.5),layout='constrained')
for x in data['accuracy']:
    ax.scatter(x['accuracy'],x['saving'],c=GOLD if x['codec']=='fpc' else BLUE,s=35)
    if x['accuracy']<20:
        continue
    label=x['label'];offset=(5,5)
    if x['model']=='inception_v3':offset=(-72,5)
    elif x['model']=='resnet18':offset=(-54,6)
    elif x['model']=='vgg16_bn':offset=(8,8)
    elif x['model']=='densenet121':offset=(5,15)
    elif x['model']=='mobilenet_v4':offset=(5,27)
    elif x['model']=='mobilenet_v2':offset=(5,-14)
    elif x['model']=='cct':offset=(-25,5)
    elif x['model']=='convnextv2_nano':offset=(-15,-18)
    ax.annotate(label,(x['accuracy'],x['saving']),xytext=offset,textcoords='offset points',fontsize=7)
ax.annotate('Five near-chance checkpoints:\nCCT, ConvNeXt, DenseNet121,\nMobileNetV2 and MobileNetV4',xy=(10,.2),xytext=(25,30),fontsize=8,ha='left',va='center',bbox=dict(boxstyle='round,pad=.5',fc='white',ec='#b7cad5'),arrowprops=dict(arrowstyle='->',color='#536779',lw=.8))
ax.set_xlim(0,105);ax.set_ylim(-6,80);ax.axhline(0,color='#8795a1',lw=.7);ax.set_xlabel('Full-test INT8 per-tensor weight-only accuracy (%)');ax.set_ylabel('Best codec saving (%)');ax.set_title('Storage saving needs accuracy context');ax.grid(alpha=.15)
save(fig,'accuracy')
print('Saved four decision figures.')
