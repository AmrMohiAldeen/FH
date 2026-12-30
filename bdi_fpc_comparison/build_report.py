"""Build a one-page comparison from existing measurements; originals are read only."""
from pathlib import Path
import csv
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from pypdf import PdfReader

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SOURCE = ROOT/'experiments_report_v2/tables/weight_widths_all_models_20261019/physical_sizes.csv'
rows = list(csv.DictReader(SOURCE.open(newline='')))
selected = [r for r in rows if r['logical_bytes']=='64' and r['accounting']=='packed'
            and r['population']=='complete_blocks' and r['representation']=='int8'
            and r['policy']=='dynamic']
assert len(selected)==18
names = {'cct':'CCT', 'convnextv2_nano':'ConvNeXtV2 Nano', 'densenet121':'DenseNet121',
         'googlenet':'GoogLeNet', 'inception_v3':'Inception v3', 'mobilenet_v2':'MobileNetV2',
         'mobilenet_v4':'MobileNetV4', 'resnet18':'ResNet18', 'vgg16_bn':'VGG16 BN'}

lead = 'BDI is best suited to blocks with a shared base and small deltas, all zeros, or repeated 8-byte values. FPC is best suited to a mixture of compressible 32-bit word patterns and zero runs. The measured winner depends on the represented bytes, model and block width.'
bdi = 'Base-Delta-Immediate (BDI) benefits when values fit small signed immediates or small differences from one explicit base. Its all-zero and repeated-value modes are compact. In this implementation, a complete all-zero 64-byte block uses 1 packed byte with BDI versus 2 with FPC. A single incompatible value can invalidate a BDI base/delta mode.'
fpc = 'Frequent Pattern Compression (FPC) handles each 32-bit word with its own pattern, including small signed values, repeated bytes and zero runs. It can therefore compress mixed patterns even when no BDI base/delta mode fits the whole block. Pattern prefixes cost space, so this advantage depends on enough words matching useful patterns.'
scope = 'Same-width comparison: INT8 per-tensor dynamic weights, complete 64-byte blocks, packed physical streams. Savings = 100 x (1 - encoded/source bytes). Higher is better; negative values mean expansion. Mode, prefix/selector and byte-padding costs are included; tails, scale directories and external metadata are excluded.'
decision = 'Use FPC first for the measured GoogLeNet, Inception and ResNet18 INT8 weights; VGG16 BN also favors FPC, but its gain is small. BDI wins narrowly on the other five models at 64 B, yet both expand them. At each codec\'s best measured width (16-512 B), BDI saves only 0.10-0.67% including scales on CCT, DenseNet121 and the two MobileNets; both still expand ConvNeXtV2 Nano.'
limit = 'Choose by total physical bytes at the intended representation and width. Both codecs are lossless on the same input bytes; quantization is a separate step. These results compare storage, not measured hardware speed, energy or area. Reported checkpoint-quality limitations also prevent treating these as accuracy-matched model recommendations.'

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodySmall',fontName='Helvetica',fontSize=9.3,leading=12.3,textColor=colors.HexColor('#223246'),spaceAfter=6))
styles.add(ParagraphStyle(name='SectionSmall',fontName='Helvetica-Bold',fontSize=11,leading=14,textColor=colors.HexColor('#12354a'),spaceBefore=6,spaceAfter=4))
styles.add(ParagraphStyle(name='NoteSmall',fontName='Helvetica',fontSize=8,leading=10.2,textColor=colors.HexColor('#526273'),spaceAfter=5))
styles['Title'].fontName='Helvetica-Bold'; styles['Title'].fontSize=24; styles['Title'].leading=28; styles['Title'].alignment=TA_LEFT
def p(text,style='BodySmall'): return Paragraph(text,styles[style])
story=[p('BDI vs FPC','Title'),p('A short comparison | Existing experiment results | 21 October 2026','NoteSmall'),p(lead),
       p('When BDI is better','SectionSmall'),p(bdi),p('When FPC is better','SectionSmall'),p(fpc),
       p('What the measurements show','SectionSmall'),p(scope,'NoteSmall')]
table_rows=[['Model','BDI saving','FPC saving','Smaller output']]
md_rows=[]
for model,label in names.items():
    pair={r['codec']:r for r in selected if r['model']==model}
    values={k:float(v['saved_percent']) for k,v in pair.items()}
    for r in pair.values():
        assert abs(100*(1-int(r['encoded_bytes'])/int(r['source_bytes']))-float(r['saved_percent'])) < 1e-9
    winner='BDI' if values['bdi']>values['fpc'] else 'FPC'
    row=[label,f"{values['bdi']:.2f}%",f"{values['fpc']:.2f}%",winner]
    table_rows.append(row);md_rows.append('| '+' | '.join(row)+' |')
t=Table(table_rows,colWidths=[185,96,96,118],repeatRows=1)
t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#12354a')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTNAME',(0,1),(-1,-1),'Helvetica'),('FONTSIZE',(0,0),(-1,-1),9),('LEADING',(0,0),(-1,-1),11),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eef4f7'),colors.white]),('ALIGN',(1,0),(-1,-1),'RIGHT'),('LINEBELOW',(0,-1),(-1,-1),0.5,colors.HexColor('#b9c8d2'))]))
story += [t,Spacer(1,5),p('How to choose','SectionSmall'),p(decision),p(limit,'NoteSmall'),
          p('Sources: experiments_report_v2/tables/weight_widths_all_models_20261019/{physical_sizes.csv, best_measured_widths.csv}; compression_analysis/{validated_codecs.py, codecs.py}. Existing measurements reused; no new experiment run.','NoteSmall')]
def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#cad5de'));canvas.line(50,34,545,34)
    canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#526273'))
    canvas.drawString(50,22,'BDI / FPC COMPARISON');canvas.drawRightString(545,22,str(doc.page))
pdf=OUT/'bdi_fpc_comparison.pdf'
SimpleDocTemplate(str(pdf),pagesize=A4,rightMargin=50,leftMargin=50,topMargin=36,bottomMargin=45,title='BDI vs FPC - Short Comparison',author='Compression Study').build(story,onFirstPage=footer,onLaterPages=footer)
reader=PdfReader(pdf)
assert len(reader.pages)==1, f'Expected one page, got {len(reader.pages)}'
text=reader.pages[0].extract_text()
assert all(label in text for label in names.values())
md='# BDI vs FPC\n\n'+lead+'\n\n## When BDI is better\n\n'+bdi+'\n\n## When FPC is better\n\n'+fpc+'\n\n## What the measurements show\n\n'+scope+'\n\n| Model | BDI saving | FPC saving | Smaller output |\n|---|---:|---:|---|\n'+'\n'.join(md_rows)+'\n\n## How to choose\n\n'+decision+'\n\n'+limit+'\n\nSources: `experiments_report_v2/tables/weight_widths_all_models_20261019/physical_sizes.csv`, `best_measured_widths.csv`; `compression_analysis/validated_codecs.py`, `codecs.py`. Existing measurements reused; no new experiment run.\n'
(OUT/'bdi_fpc_comparison.md').write_text(md,encoding='utf-8')
print(f'Created {pdf} ({len(reader.pages)} page); checked 18 numeric rows.')
