"""Create a comprehensive comparison without changing existing reports or data."""
from pathlib import Path
from collections import Counter
import csv, hashlib, json, subprocess, os
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from pypdf import PdfReader
import runpy
from PIL import Image as PILImage

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
DATA=ROOT/'experiments_report_v2/tables/weight_widths_all_models_20261019'
def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
physical=read(DATA/'physical_sizes.csv')
best=read(DATA/'best_measured_widths.csv')
layer_path=ROOT/'professor_report/tables/validated_layers.csv'
layers=read(layer_path)
names={'cct':'CCT','convnextv2_nano':'ConvNeXtV2 Nano','densenet121':'DenseNet121','googlenet':'GoogLeNet','inception_v3':'Inception v3','mobilenet_v2':'MobileNetV2','mobilenet_v4':'MobileNetV4','resnet18':'ResNet18','vgg16_bn':'VGG16 BN'}
sources=[DATA/'physical_sizes.csv',DATA/'best_measured_widths.csv',layer_path,ROOT/'compression_analysis/validated_codecs.py',ROOT/'compression_analysis/codecs.py']
untouched=[p for folder in ('professor_report','experiments_report_v2','bdi_fpc_comparison') for p in (ROOT/folder).glob('*') if p.suffix in ('.pdf','.html','.md') and 'comprehensive' not in p.name]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
before={str(p):sha(p) for p in untouched}
existing_pdf=OUT/'bdi_fpc_comparison_comprehensive.pdf'
preserved_titles=[p.extract_text().splitlines()[0] for p in PdfReader(existing_pdf).pages] if existing_pdf.exists() else []
plot_env=os.environ.copy()
plot_env['PYTHONPATH']=str(ROOT/'.analysis_deps')
plot_env['PYTHONDONTWRITEBYTECODE']='1'
subprocess.run([r'C:/Users/Pc/AppData/Local/Programs/Python/Python312/python.exe',str(OUT/'build_readability_figures.py')],env=plot_env,check=True)
styles=getSampleStyleSheet()
for name,size,leading,color in [('BodyC',10,14,'#263b4d'),('NoteC',8.3,11,'#536779'),('CellC',8.6,11,'#263b4d'),('SmallCellC',7.8,10,'#263b4d')]:
    styles.add(ParagraphStyle(name=name,fontName='Helvetica',fontSize=size,leading=leading,textColor=colors.HexColor(color),spaceAfter=7 if name in ('BodyC','NoteC') else 0))
styles.add(ParagraphStyle(name='HeadC',fontName='Helvetica-Bold',fontSize=14,leading=18,spaceBefore=12,spaceAfter=8,textColor=colors.HexColor('#12354a')))
styles.add(ParagraphStyle(name='TitleC',fontName='Helvetica-Bold',fontSize=26,leading=31,spaceAfter=10,textColor=colors.HexColor('#12354a')))
story=[]; md=[]; checked=0
def para(t,style='BodyC'):
    story.append(Paragraph(t,styles[style]));md.append(t.replace('<b>','**').replace('</b>','**'))
def head(t,title=False):
    para(t,'TitleC' if title else 'HeadC')
def page(title):
    if story:story.append(PageBreak())
    head(title,True)
def readability_figure(name):
    path=OUT/'readability_figures'/(name+'.png')
    with PILImage.open(path) as im:height=495*im.height/im.width
    story.append(Image(str(path),width=495,height=height));story.append(Spacer(1,6))
    md.append('!['+name+'](readability_figures/'+name+'.png)')

def table(headers,data,widths,small=False,chart=None):
    st='SmallCellC' if small else 'CellC'
    rows=[[Paragraph('<b>'+escape(str(v))+'</b>',styles[st]) for v in headers]]
    rows += [[Paragraph(escape(str(v)),styles[st]) for v in row] for row in data]
    t=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#d9e7ee')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f0f5f8'),colors.white]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,-1),(-1,-1),0.5,colors.HexColor('#b7cad5'))]))
    if chart:readability_figure(chart)
    else:story.append(t);story.append(Spacer(1,6))
    md.append('| '+' | '.join(headers)+' |\n|'+'|'.join('---' for _ in headers)+'|\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in data))
def winner(a,b):return 'Tie' if a==b else 'BDI' if a<b else 'FPC'
def model_table(width):
    global checked
    rows=[]
    for m,label in names.items():
        pair={r['codec']:r for r in physical if r['model']==m and r['representation']=='int8' and r['policy']=='dynamic' and r['logical_bytes']==str(width) and r['population']=='complete_blocks' and r['accounting']=='packed'}
        assert len(pair)==2
        a,b=(pair[c] for c in ('bdi','fpc'))
        assert a['n']==b['n'] and a['source_bytes']==b['source_bytes']
        for r in pair.values():
            assert abs(100*(1-int(r['encoded_bytes'])/int(r['source_bytes']))-float(r['saved_percent']))<1e-9
            checked+=1
        rows.append([label,f"{float(a['saved_percent']):.2f}%",f"{float(b['saved_percent']):.2f}%",winner(int(a['encoded_bytes']),int(b['encoded_bytes']))])
    table(['Model','BDI saving','FPC saving','Smaller output'],rows,[177,100,100,118],chart='blocks_'+str(width))

page('BDI vs FPC')
para('Comprehensive comparison | 21 October 2026','NoteC')
head('Main findings')
para('<b>FPC gives the larger storage reduction for the measured GoogLeNet, Inception v3, ResNet18 and VGG16 BN INT8 weights at 64, 128, 256 and 512 bytes.</b> BDI is competitive on blocks dominated by a common base, repeated values or zeros. Its model-level gains on the remaining checkpoints are small, and a relative win can still mean expansion.')
table(['Situation','Preferred starting point','Reason'],[
['Low range around one base; small immediates','BDI','Compact base/delta representation with predictable field widths.'],
['All-zero or repeated 8-byte block','BDI','Dedicated zero and repeated-value modes avoid per-word patterns.'],
['Mixed compressible 32-bit patterns','FPC','Each word can use a different pattern; no shared-base requirement.'],
['Mostly incompressible bytes','Raw storage may be smaller','Both packed codecs carry metadata and can expand data.']],[156,137,202])
head('Scope and definitions')
para('The four width matrices compare <b>INT8 per-tensor dynamic weights</b> on complete source blocks. Both codecs see identical represented bytes at each width. Saving is 100 x (1 - total encoded bytes / total source bytes), so higher is better. Negative savings mean expansion. Darker cells indicate larger savings; printed values show small differences. Winners use exact byte totals, including differences hidden by rounding.')
para('Packed streams include codec modes, prefixes or selectors, payload and final byte alignment. Complete-block tables exclude unpadded tails, saved quantization scales and external tensor/allocator metadata. They cover parameters whose final name is weight, rather than every checkpoint byte. Different block widths may include different complete-block populations; the whole-tensor comparison on page 4 retains tails and scales.')
para('These are storage results for the recorded checkpoints and quantization method. Both codecs are lossless on their represented input; quantization can affect model accuracy. Existing checkpoint-quality limitations remain relevant. No new model inference or compression experiment is run for this report. [1-3]','NoteC')

page('64- and 128-byte blocks')
para('INT8 per-tensor dynamic weights | Packed complete blocks | Saving relative to the same uncompressed INT8 bytes','NoteC')
head('64-byte source blocks');model_table(64)
para('FPC saves 58.96% for GoogLeNet and 70.60% for Inception v3, versus 45.26% and 60.55% with BDI. ResNet18 benefits from FPC while BDI expands its data. The five BDI-winning models still expand under both codecs at this width.')
head('128-byte source blocks');model_table(128)
para('FPC remains ahead on the same four models. BDI loses compression on GoogLeNet and Inception as the block grows, while its overhead is amortized on several less compressible models. A larger block is therefore not automatically better for BDI. [1]','NoteC')

page('256- and 512-byte blocks')
para('INT8 per-tensor dynamic weights | Packed complete blocks | Same definitions as page 2','NoteC')
head('256-byte source blocks');model_table(256)
para('FPC reaches 59.32% saving for GoogLeNet and 71.21% for Inception v3. MobileNetV2 has a small positive BDI saving. CCT ties exactly; an exact tie is distinct from two percentages rounding to the same value.')
head('512-byte source blocks');model_table(512)
para('FPC reaches 59.44% and 71.39% saving for GoogLeNet and Inception v3, while BDI falls to 29.23% and 49.20%. CCT, ConvNeXtV2 Nano and MobileNetV4 tie exactly in this complete-block population. Their whole-tensor outcomes can differ once short tensors and tails are retained. [1]','NoteC')

page('Choosing a block width')
para('Whole selected weight-tensor footprints | Packed streams, unpadded tails and saved scale directories included','NoteC')
para('For a deployment choice, total stored bytes are more useful than complete-block percentages alone. The table selects each codec\'s best measured width from 16, 32, 64, 128, 256 and 512 bytes. BDI and FPC may choose different widths; this is a codec-level choice, not a per-block hybrid. [1,2]')
best_rows=[]
for m,label in names.items():
    pair={r['codec']:r for r in best if r['model']==m and r['representation']=='int8' and r['policy']=='dynamic'}
    a,b=pair['bdi'],pair['fpc']
    for r in pair.values():
        observed=[x for x in physical if x['model']==m and x['representation']=='int8' and x['policy']=='dynamic' and x['codec']==r['codec'] and x['population']=='all_including_unpadded_tails' and x['accounting']=='packed']
        assert abs(max(float(x['saved_with_scales_percent']) for x in observed)-float(r['saved_with_scales_percent']))<1e-9
    best_rows.append([label,a['best_measured_width'],f"{float(a['saved_with_scales_percent']):.2f}%",b['best_measured_width'],f"{float(b['saved_with_scales_percent']):.2f}%"])
table(['Model','BDI width (B)','BDI saving','FPC width (B)','FPC saving'],best_rows,[159,84,84,84,84],chart='best_width')
head('What changes with width')
para('<b>BDI:</b> larger blocks spread fixed mode/base costs across more bytes, but every value must fit an available base/delta organization. One incompatible region can force a worse mode or RAW. For GoogLeNet and Inception v3, the best measured BDI width is 16 bytes, despite its higher overhead per source byte.')
para('<b>FPC:</b> per-word patterns accommodate variation inside a block. In these INT8 model footprints, its best measured width is 512 bytes for all nine models. The result is specific to the tested widths and data, rather than a claim that still larger blocks always help.')
para('<b>Tails explain apparent reversals:</b> a tensor shorter than 512 bytes has no complete 512-byte block but still contributes an unpadded tail to the total footprint. Thus CCT can tie at -0.20% on complete blocks while BDI saves 0.10% over all selected tensor bytes including scales.')
head('Practical storage decision')
para('FPC is the strongest storage candidate for the highly compressible GoogLeNet and Inception checkpoints. BDI\'s best savings on CCT, DenseNet121 and MobileNetV2/V4 are only 0.10-0.67%; external directories or allocator costs could outweigh these small gains. Both codecs expand ConvNeXtV2 Nano even at their best measured widths. These totals still exclude biases, buffers, tensor shape/offset directories, allocator alignment and runtime state.')

# Validated layer table uses packed bytes of complete blocks only.
lr=[r for r in layers if r['role']=='weights' and r['representation']=='int8' and r['policy']=='dynamic' and int(r['logical_bytes']) in (64,128,256,512)]
paired={}
for r in lr:paired.setdefault((r['model'],int(r['logical_bytes']),r['layer']),{})[r['codec']]=r
layer_export=[];counts={}
for (m,w,layer),pair in sorted(paired.items()):
    assert len(pair)==2
    a,b=pair['bdi'],pair['fpc']
    assert a['n']==b['n'] and a['source_bytes']==b['source_bytes']
    win=winner(int(a['encoded_bytes']),int(b['encoded_bytes']))
    counts.setdefault((m,w),Counter())[win]+=1
    layer_export.append(dict(model=m,logical_bytes=w,layer=layer,layer_type=a['layer_type'],complete_blocks=int(a['n']),source_bytes=int(a['source_bytes']),bdi_encoded_bytes=int(a['encoded_bytes']),fpc_encoded_bytes=int(b['encoded_bytes']),bdi_saved_percent=float(a['saved_percent']),fpc_saved_percent=float(b['saved_percent']),smaller_output=win))
for (m,w),counter in counts.items():
    for codec in ('bdi','fpc'):
        rows=[pair[codec] for (model,width,_),pair in paired.items() if model==m and width==w]
        target=next(x for x in physical if x['model']==m and x['logical_bytes']==str(w) and x['representation']=='int8' and x['policy']=='dynamic' and x['codec']==codec and x['accounting']=='packed' and x['population']=='complete_blocks')
        for field in ('n','source_bytes','encoded_bytes'):assert sum(int(x[field]) for x in rows)==int(target[field]),(m,w,codec,field)
with (OUT/'bdi_fpc_comparison_layers.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(layer_export[0]));writer.writeheader();writer.writerows(layer_export)


plot_env=os.environ.copy()
plot_env['PYTHONPATH']=str(ROOT/'.analysis_deps')
plot_env['PYTHONDONTWRITEBYTECODE']='1'
subprocess.run([r'C:/Users/Pc/AppData/Local/Programs/Python/Python312/python.exe',str(OUT/'build_layer_figures.py')],env=plot_env,check=True)
from PIL import Image as PILImage

def figure(name,width=495):
    path=OUT/'layer_figures'/(name+'.png')
    with PILImage.open(path) as im:height=width*im.height/im.width
    story.append(Image(str(path),width=width,height=height))
    story.append(Spacer(1,6))
    md.append('!['+name+'](layer_figures/'+name+'.png)')

def model_layers(m,w=64):
    return [r for r in layer_export if r['model']==m and r['logical_bytes']==w]

def totals(rs):
    source=sum(r['source_bytes'] for r in rs)
    return source,*[100*(1-sum(r[c+'_encoded_bytes'] for r in rs)/source) for c in ('bdi','fpc')]

page('Understanding the layers')
para('Layer analysis | INT8 per-tensor dynamic weights | Packed complete blocks | 64-byte blocks unless specified','NoteC')
head('Read a layer result in three steps')
para('<b>1. Does either codec save space?</b> A layer saving of 80% means 100 source bytes become 20 stored bytes on average. A negative saving means the layer becomes larger. A tie can mean both codecs compress well, or both expand.')
para('<b>2. Which codec is smaller?</b> Compare BDI and FPC within the same layer. The following pages plot every available layer so that local wins and exceptions are visible.')
para('<b>3. Is that layer large enough to matter?</b> Saving 20 extra percentage points on a tiny normalization tensor can matter less than saving 1 point on a large convolution tensor. Whole-model saving must weight each layer by its source bytes.')
figure('overview')
para('<b>How to read the graphs:</b> blue means the layer is smaller with BDI, gold means it is smaller with FPC, and gray means an exact byte tie. The left graph counts layers equally; the right graph weights the same layers by their uncompressed bytes. These are source-data shares, not the amount of saving.','NoteC')
para('<b>Main lesson:</b> BDI wins some layers in CCT, ConvNeXt and MobileNetV4, but those layers hold less than 1% of each model\'s complete-block weight bytes. Most bytes tie and expand slightly. In GoogLeNet and Inception, FPC-favoring layers hold 93.43% and 81.85% of the bytes, respectively, so their advantages affect much more of the model.')
head('Available coverage')
para('The next five pages cover all 25 CCT, 54 ConvNeXtV2 Nano, 38 MobileNetV4, 99 GoogLeNet and 177 Inception v3 layers with at least one complete 64-byte block. These are module-associated weight tensors, not all activations or every parameter in a module. The existing validated layer table has no equivalent summaries for DenseNet121, MobileNetV2, ResNet18 or VGG16 BN. Larger-width summaries are available for CCT and MobileNetV4 only. [1,3]','NoteC')

explanations={
'cct':('Normalization layers favor BDI; large layers tie',
'All ten BDI-favoring layers are normalization weights. Together they contain only 0.383% of the source bytes. The linear/attention and convolution weights dominate storage and tie at -1.56% saving: 64-byte source blocks become 65 packed bytes. Thus 85.94% saving on individual normalization layers does not translate into meaningful model compression.',
'The top-six difference bars are each only 28 bytes (0.027 KiB) in BDI\'s favor. They show how a visually strong percentage advantage can correspond to very few bytes.'),
'convnextv2_nano':('Almost all weight bytes tie',
'All 13 BDI-favoring layers are LayerNorm weights. They contain only 0.061% of the complete-block source bytes. The 41 tied convolution and linear layers hold 99.939% of the bytes and expand by 1.56%. The normalization gains are therefore too small to offset the dominant expansion.',
'Even the largest layer-level codec differences are only 70 bytes (0.068 KiB). The useful conclusion is that neither codec compresses the dominant weights in this checkpoint.'),
'mobilenet_v4':('BDI helps BatchNorm, but convolution dominates',
'The 17 BatchNorm layers favor BDI, with 85.94% saving versus 64.06% for FPC. However, they contain only 0.875% of source bytes. The 20 convolution layers and classifier tie at -1.56% and hold the other 99.125%. Both codecs therefore expand the complete 64-byte population overall.',
'The largest BDI advantages are 70 bytes per layer. The lower graph ranks byte differences, so the many small normalization wins are kept in proportion to their storage impact.'),
'googlenet':('FPC wins across the large convolution weights',
'FPC is smaller in 64 of 99 layers, which together hold 93.43% of the source bytes. Convolution weights account for 99.70% of bytes, so their codec differences dominate. One convolution layer favors BDI, and 34 layers tie; neither exception overturns FPC\'s total saving of 58.96% versus 45.26% for BDI.',
'The largest FPC advantage is inception5b.branch2.1.conv: 279,973 fewer stored bytes (273.4 KiB) than BDI. This one layer supplies a substantial part of the model-level codec gap. The bar chart ranks absolute byte differences, not percentage differences.'),
'inception_v3':('Some BDI wins coexist with a broad FPC advantage',
'FPC is smaller in 117 of 177 layers, covering 81.85% of source bytes. Nine BDI-favoring layers still hold 10.06% of bytes; they are real exceptions worth inspecting. Convolution weights account for 99.83% of bytes overall. FPC\'s broad advantage there produces 70.60% model saving versus 60.55% with BDI.',
'The largest FPC advantages come from Mixed_7c convolution branches. Mixed_7c.branch3x3_2b.conv alone stores 252,376 fewer bytes (246.5 KiB) with FPC. A few BDI-favoring layers do not negate these larger cumulative FPC savings.')}

for m in ('cct','convnextv2_nano','mobilenet_v4','googlenet','inception_v3'):
    page(names[m]+': layer results')
    subtitle,explain,impact=explanations[m]
    head(subtitle)
    rs=model_layers(m);src,bs,fs=totals(rs)
    c=counts[m,64]
    para(f"{len(rs)} layers | {src/1024:,.1f} KiB source bytes | BDI saving {bs:.2f}% | FPC saving {fs:.2f}% | Wins: {c['BDI']} BDI, {c['FPC']} FPC, {c['Tie']} ties",'NoteC')
    figure(m+'_all_layers')
    para('<b>Upper graph:</b> higher means more compression. Each point is one complete-block layer result; blue circles are BDI and gold crosses are FPC. Coincident markers mean a tie. The dashed zero line separates compression from expansion. Lines guide the eye through registration order; they are not an execution trace.','NoteC')
    para(explain)
    figure(m+'_difference')
    para(impact,'NoteC')
    family=[]
    for kind in sorted({r['layer_type'] for r in rs}):
        group=[r for r in rs if r['layer_type']==kind]
        n,b,f=totals(group)
        label={'NonDynamicallyQuantizableLinear':'Attention output linear'}.get(kind,kind)
        family.append([label,str(len(group)),f'{100*n/src:.3f}%',f'{b:.2f}%',f'{f:.2f}%'])
    table(['Layer type','Layers','Source-byte share','BDI saving','FPC saving'],family,[170,48,111,83,83],True)
    para('Type-level savings use summed bytes, not an average of layer percentages. Only complete blocks are included. The six ranked layers are selected for the largest absolute codec byte differences, not as a representative sample. [3]','NoteC')

page('Layers at larger block widths')
para('Only CCT and MobileNetV4 have existing validated layer summaries at 128, 256 and 512 bytes.','NoteC')
figure('width_effect')
para('<b>How to read:</b> each point combines all available layers at that width using their source-byte weights. Values below zero mean expansion. These plots reconcile to the complete-block tables on pages 2-3, rather than the whole-tensor totals on page 4. [1,3]')
width_rows=[]
for m in ('cct','mobilenet_v4'):
    for w in (64,128,256,512):
        rs=model_layers(m,w);src,bs,fs=totals(rs);c=counts[m,w]
        norm=sum(r['source_bytes'] for r in rs if 'Norm' in r['layer_type'])
        width_rows.append([names[m],str(w),str(len(rs)),f'{100*norm/src:.3f}%',f"{c['BDI']} / {c['FPC']} / {c['Tie']}"])
table(['Model','Width (B)','Layers','Normalization byte share','BDI / FPC / ties'],width_rows,[126,65,55,130,119],True)
para('<b>Why do the layer counts fall?</b> A layer shorter than the block width has no complete block, so it drops out of these summaries. At 256 and 512 bytes for CCT, and at 512 bytes for MobileNetV4, normalization tensors contribute no complete blocks. The remaining large-layer data tie and expand. This is a change in the included population, not evidence that the omitted normalization weights became incompressible.')
para('<b>What to choose:</b> for these two models, the broad lesson is to inspect the large convolution/linear weights first. Their behavior controls the footprint. Whole-tensor decisions must also retain small tensors, unpadded tails and scales; page 4 includes those costs. Layer-dependent codec selection could exploit local wins, but its selector and directory costs are not measured here.','NoteC')
head('Sources and complete layer data')
para('[1] experiments_report_v2/tables/weight_widths_all_models_20261019/physical_sizes.csv. [2] best_measured_widths.csv in the same folder. [3] professor_report/tables/validated_layers.csv; methodology.md. Codec definitions: compression_analysis/validated_codecs.py and codecs.py. The 523 available layer/width pairs and exact totals are in bdi_fpc_comparison_layers.csv. Source hashes and reconciliation checks are in comprehensive_validation.json. Figures are exported as PNG and PDF in layer_figures/. No new model or codec experiments were run.','NoteC')

# Physical capacity curves reuse exact histograms, never re-encode blocks.
hist_sources=[ROOT/f'experiments_report_v2/tables/physical_capacity_histograms_{suffix}.csv' for suffix in ('64_128','256_512')]
sources.extend(hist_sources)
hist=[r for path in hist_sources for r in read(path) if r['model'] in ('googlenet','inception_v3')]
cdf_checks=0
for m in ('googlenet','inception_v3'):
    for w in (64,128,256,512):
        for c in ('bdi','fpc'):
            for fmt in ('packed','framed','fallback'):
                rs=sorted([r for r in hist if r['model']==m and r['logical_bytes']==str(w) and r['codec']==c and r['accounting']==fmt],key=lambda r:int(r['encoded_bytes']))
                target=next(r for r in physical if r['model']==m and r['logical_bytes']==str(w) and r['representation']=='int8' and r['policy']=='dynamic' and r['codec']==c and r['accounting']==fmt and r['population']=='complete_blocks')
                assert sum(int(r['count']) for r in rs)==int(target['n'])
                assert sum(int(r['count'])*int(r['encoded_bytes']) for r in rs)==int(target['encoded_bytes'])
                running=0
                for r in rs:
                    running+=int(r['count'])
                    assert running==int(r['cumulative_count'])
                    assert abs(100*running/int(target['n'])-float(r['cdf_percent']))<1e-9
                assert float(rs[-1]['cdf_percent'])==100
                cdf_checks+=1
subprocess.run([r'C:/Users/Pc/AppData/Local/Programs/Python/Python312/python.exe',str(OUT/'build_capacity_figures.py')],env=plot_env,check=True)
def coverage(m,w,c,capacity,fmt='packed'):
    rs=[r for r in hist if r['model']==m and r['logical_bytes']==str(w) and r['codec']==c and r['accounting']==fmt]
    return 100*sum(int(r['count']) for r in rs if int(r['encoded_bytes'])<=capacity)/int(rs[0]['total_complete_blocks'])
def capacity_figure(stem):
    path=OUT/'capacity_figures'/(stem+'.png')
    with PILImage.open(path) as im: height=495*im.height/im.width
    story.append(Image(str(path),width=495,height=height));story.append(Spacer(1,6))
    md.append('!['+stem+'](capacity_figures/'+stem+'.png)')

page('How to read capacity CDFs')
para('GoogLeNet and Inception v3 only | INT8 per-tensor dynamic weights | Exact physical emitted bytes','NoteC')
head('What a physical capacity CDF measures')
para('A physical capacity CDF answers: <b>if each encoded block gets a slot of C bytes, what percentage of blocks fit?</b> CDF means cumulative distribution function. Here it is the cumulative fraction of measured block sizes at or below C. It uses actual emitted bytes, including codec metadata and byte alignment, rather than just compressed payload bits.')
para('<b>Horizontal axis:</b> C, the stored-byte capacity you allow for one block. <b>Vertical axis:</b> the percentage of complete blocks whose encoded size is no greater than C. The source block width B is fixed within each panel; C is allowed to vary. For example, B = 256 means 256 original bytes per block, even when the stored slot is only C = 128 bytes.')
head('Which curve is better?')
para('<b>At the same C, higher is better:</b> more blocks fit in that slot. <b>At the same target coverage, further left is better:</b> less capacity is required. A curve starting at a smaller byte size does not automatically win at other capacities. If curves cross, neither codec is better for every capacity.')
para('<b>Your 256-byte example does show a BDI advantage at very small capacities.</b> For packed streams, BDI is higher at integer capacities of 1-6 bytes for both models. Its all-zero mode needs only 1 byte; FPC uses word-pattern/zero-run metadata and needs more bytes for the same zero blocks. But FPC covers more blocks at useful larger capacities, including C = 128. The low blue plateau means many BDI blocks still do not fit, not that they occupy less space.')
table(['C for B = 256','GoogLeNet BDI','GoogLeNet FPC','Inception BDI','Inception FPC'],[[f'{cap} bytes']+[f'{coverage(m,256,c,cap):.2f}%' for m in ('googlenet','inception_v3') for c in ('bdi','fpc')] for cap in (1,8,64,128,256,257)],[91,101,101,101,101],True)
para('<b>Concrete reading:</b> at C = 128 bytes, 66.29% of GoogLeNet blocks overflow with BDI, compared with 38.00% with FPC. BDI packs some blocks extremely tightly, but many others remain near RAW size. Both packed curves reach 100% at C = 257 because a RAW 256-byte block includes mode/alignment overhead.')
head('Capacity coverage versus total saving')
para('The CDF counts blocks that fit a chosen threshold. The saving tables sum all stored bytes. These are different questions. A codec can win at a tiny capacity but lose the mean size because its remaining blocks are much larger. At B = 256, FPC still saves 59.32% versus BDI\'s 33.77% for GoogLeNet, and 71.21% versus 53.38% for Inception. A fixed-slot design also needs an overflow policy and directory; this CDF alone does not measure their storage cost. [1,4]','NoteC')

for widths in ((64,128),(256,512)):
    page(f'Capacity CDFs: {widths[0]} and {widths[1]} B')
    para('Two models only | Complete blocks | Higher coverage at the same capacity is better','NoteC')
    capacity_figure('cdf_'+'_'.join(map(str,widths)))
    para('<b>Legend:</b> blue = BDI; gold = FPC. Solid = packed; dashed = framed; dotted = fallback. Compare matching line styles to compare codecs. The vertical guides mark half the original block width (B/2) and the original width (B). Each panel has its own byte scale and block count.','NoteC')
    capacity_rows=[]
    for w in widths:
        for m in ('googlenet','inception_v3'):
            capacity_rows.append([names[m],str(w),str(w//2),f'{coverage(m,w,"bdi",w//2):.2f}%',f'{coverage(m,w,"fpc",w//2):.2f}%'])
    table(['Model','B: source bytes','C: slot bytes','BDI packed fits','FPC packed fits'],capacity_rows,[137,84,84,95,95],True)
    if widths==(64,128):
        para('<b>Interpretation:</b> FPC fits more blocks into half-size slots for both models at both widths. BDI\'s packed advantage is confined to C = 1 byte at B = 64, and C = 1-3 bytes at B = 128. These intervals are calculated from the exact histograms; they are difficult to see at the full horizontal scale. Both codecs eventually reach 100%, so the location of the curve before that point matters.')
    else:
        para('<b>Interpretation:</b> BDI covers a visible group of very small blocks, then stays nearly flat until the large jump near RAW size. FPC\'s rising gold curves show many more intermediate-size blocks. At B = 512, the packed BDI advantage is confined to C = 1-12 bytes; at the half-size C = 256, FPC again fits substantially more blocks in both models.')
    para('<b>Physical formats:</b> packed is the canonical bitstream; framed carries a 7-byte header with the canonical mode repacked; fallback stores a 1-byte flag plus the shorter of raw source or packed bytes. For a full RAW block the sizes are B+1 packed, B+7 framed and B+1 fallback. Extra format bytes shift capacity curves to the right. Tails, quantization scales, external directories, allocator alignment and overflow handling are excluded.','NoteC')
    para('[4] Exact histograms: experiments_report_v2/tables/physical_capacity_histograms_64_128.csv and physical_capacity_histograms_256_512.csv. All 48 displayed curves were checked against the physical_sizes.csv block counts and encoded-byte totals. The two-model subset is saved as bdi_fpc_comparison_capacity_histograms.csv; standalone figures are in capacity_figures/.','NoteC')

addition_state=runpy.run_path(str(OUT/'report_additions.py'),init_globals=globals())

def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#bdcdd7'));canvas.line(50,35,545,35)
    canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#536779'))
    canvas.drawString(50,22,'BDI / FPC COMPARISON | COMPREHENSIVE');canvas.drawRightString(545,22,str(doc.page))
pdf=OUT/'bdi_fpc_comparison_comprehensive.pdf'
SimpleDocTemplate(str(pdf),pagesize=A4,leftMargin=50,rightMargin=50,topMargin=35,bottomMargin=47,title='BDI vs FPC - Comprehensive Comparison',author='Compression Study').build(story,onFirstPage=footer,onLaterPages=footer)
reader=PdfReader(pdf)
assert len(reader.pages)==22, f'Expected 22 pages, got {len(reader.pages)}'
all_text=' '.join(' '.join(p.extract_text().split()) for p in reader.pages)
assert all(' '.join(t.split()) in all_text for t in preserved_titles), 'Existing section title removed'
assert 'decompression' not in ''.join(p.extract_text() for p in reader.pages).lower()
assert checked==72
assert before=={str(p):sha(p) for p in untouched},'Existing report changed'
for i,p in enumerate(reader.pages):assert len(p.extract_text())>500,(i,'sparse page')
(OUT/'bdi_fpc_comparison_comprehensive.md').write_text('\n\n'.join(md)+'\n',encoding='utf-8')
qa=dict(pages=len(reader.pages),physical_numeric_rows_checked=checked,paired_layer_rows=len(layer_export),layer_groups_reconciled=len(counts),existing_reports_unchanged=True,sources={str(p.relative_to(ROOT)):sha(p) for p in sources},layer_figures=12,capacity_cdf_figures=2,capacity_curves_verified=cdf_checks,capacity_models=['googlenet','inception_v3'],speed_section_removed=True)
qa.update(addition_state['new_checks'])
qa['previous_section_titles_preserved']=bool(preserved_titles)
qa['readability_figures']=10
qa['full_accuracy_matrix_results']=99
qa['accuracy_change_matrix_results']=90
(OUT/'comprehensive_validation.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
poppler=Path(r'C:/Users/Pc/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe')
qa_dir=OUT/'comprehensive_qa';qa_dir.mkdir(exist_ok=True)
subprocess.run([str(poppler),'-scale-to','1400','-png',str(pdf),str(qa_dir/'page')],check=True)
print(json.dumps(qa,indent=2))
