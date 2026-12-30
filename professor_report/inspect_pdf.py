"""Render complete deliverable PDFs and produce two-page review sheets."""
from pathlib import Path
import json,subprocess,os,shutil
from PIL import Image,ImageOps,ImageDraw
import pdfplumber
from pypdf import PdfReader

OUT=Path(__file__).resolve().parent
POPPLER=Path(os.environ.get('REPORT_PDFTOPPM') or shutil.which('pdftoppm') or r'C:/Users/Pc/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe')

def main():
    records=[]
    for stem in ['report_professor','report_professor_supplement']:
        p=OUT/(stem+'.pdf');dest=OUT/'qa/pdf_pages/revised_final'/stem;dest.mkdir(parents=True,exist_ok=True)
        # A shorter regenerated PDF must not leave pages from an earlier render.
        for pattern in ('page-*.png','review-*.png'):
            for old_image in dest.glob(pattern):
                assert old_image.resolve().parent == dest.resolve()
                old_image.unlink()
        subprocess.run([str(POPPLER),'-r','110','-png',str(p),str(dest/'page')],check=True)
        reader=PdfReader(p);texts=[];page_stats=[]
        with pdfplumber.open(p) as pdf:
            for idx,page in enumerate(pdf.pages,1):
                text=page.extract_text() or '';texts.append(text)
                assert 'file:///' not in text and 'C:/Users' not in text and 'C:\\Users' not in text
                assert f'{idx} / {len(pdf.pages)}' in text, (stem,idx,'page numbering')
                # Verify no accidental one-line/empty continuation pages.
                body=[x for x in page.chars if x['top']<page.height-35]
                if not body:raise AssertionError((stem,idx,'empty page'))
                min_y=min(c['top'] for c in body);max_y=max(c['bottom'] for c in body)
                core=[c for c in body if c.get('upright',True) and len(c.get('text','').strip()) and c['size']>1]
                page_stats.append({'page':idx,'width_pt':page.width,'height_pt':page.height,'body_text_chars':len(body),'content_top_pt':min_y,'content_bottom_pt':max_y,'minimum_upright_font_pt':min(c['size'] for c in core),'fill_height_fraction':(max_y-min_y)/(page.height-85),'text_prefix':text[:180]})
        pages=sorted(dest.glob('page-*.png'))
        for i in range(0,len(pages),2):
            pair=[Image.open(x).convert('RGB') for x in pages[i:i+2]];w=max(x.width for x in pair);h=max(x.height for x in pair)
            canvas=Image.new('RGB',(w*2+24,h+36),'#e5e5e5');draw=ImageDraw.Draw(canvas)
            for j,x in enumerate(pair):canvas.paste(x,(j*(w+24),36));draw.text((j*(w+24)+12,10),f'{stem} / page {i+j+1}',fill='#111')
            canvas.save(dest/f'review-{i//2+1:02}.png')
        (dest/'extracted_text.txt').write_text('\n\n'.join(texts),encoding='utf-8')
        records.append({'file':p.name,'pages':len(reader.pages),'page_images':str(dest),'review_sheets':len(list(dest.glob('review-*.png'))),'page_statistics':page_stats})
    (OUT/'qa/pdf_validation.json').write_text(json.dumps({'status':'rendered_for_visual_review','documents':records},indent=2))
    print([(x['file'],x['pages']) for x in records])

if __name__=='__main__':main()
