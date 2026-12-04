"""Rendu PDF, contrôle des limites de page et planches de contrôle visuel."""
import json
from pathlib import Path
import pymupdf
from PIL import Image,ImageOps,ImageDraw

ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'tmp/pdfs/controle_final';out.mkdir(exist_ok=True,parents=True)
    paths={'qualite':'rapport_qualite_donnees.pdf','correction':'output/pdf/Correction_Nettoyage_Causal.pdf',
           'technique':'output/pdf/Rapport_Technique_Rahil.pdf'}
    summary={}
    for name,path in paths.items():
        doc=pymupdf.open(ROOT/path)
        issues=[(i+1,b[:4]) for i,page in enumerate(doc) for b in page.get_text('blocks')
                if b[0]<0 or b[2]>page.rect.width+1 or b[3]>page.rect.height+1]
        assert not issues,(name,issues)
        files=[]
        for i,page in enumerate(doc):
            f=out/f'{name}_{i+1:02d}.png'
            page.get_pixmap(matrix=pymupdf.Matrix(1,1)).save(f);files.append(f)
        cols=3;thumb_w,thumb_h=300,450;rows=(len(files)+cols-1)//cols
        contact=Image.new('RGB',(cols*thumb_w,rows*thumb_h),'#e4e6eb');draw=ImageDraw.Draw(contact)
        for i,f in enumerate(files):
            with Image.open(f) as page:
                thumb=ImageOps.contain(page,(thumb_w-12,thumb_h-28))
                x=(i%cols)*thumb_w+6;y=(i//cols)*thumb_h+22
                contact.paste(thumb,(x,y));draw.text((x,y-18),f'{name} - page {i+1}',fill='#1c2033')
        contact.save(out/f'{name}_planche.png')
        summary[name]={'pages':len(doc),'texte_hors_page':issues}
    (ROOT/'.audit/correction_20261201/pdf_validation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    main()
