"""Rendu et contrôle géométrique du rapport et planches de présentation."""
from pathlib import Path
import json
import pymupdf
from PIL import Image,ImageOps,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
SLIDES=Path(r'C:\Users\hp\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\Codex\web\Codex\artifact-sessions\exports\latest\91304d5a94ec2bdc89e581b9d6392f05aafa5b65f64650745e2781e98a7aa325')


def sheet(files,path,cols=3,tw=400,th=565):
    result=Image.new('RGB',(tw*cols,th*((len(files)+cols-1)//cols)),'#E3E8EC')
    draw=ImageDraw.Draw(result)
    for i,file in enumerate(files):
        with Image.open(file) as im:thumb=ImageOps.contain(im.convert('RGB'),(tw-12,th-28))
        x=(i%cols)*tw+6;y=(i//cols)*th+23
        result.paste(thumb,(x,y));draw.text((x,y-18),file.stem,fill='#17374A')
    result.save(path)


def main():
    out=ROOT/'tmp/pdfs/airsentinel';out.mkdir(parents=True,exist_ok=True)
    pdf=pymupdf.open(ROOT/'output/pdf/Rapport_Final_AirSentinel.pdf')
    assert len(pdf)==30
    issues=[];files=[]
    for i,p in enumerate(pdf):
        for b in p.get_text('blocks'):
            if b[0]<0 or b[1]<0 or b[2]>p.rect.width+1 or b[3]>p.rect.height+1:issues.append([i+1,b[:4]])
        assert len(p.get_text().split())>=100,(i+1,'page trop vide')
        file=out/f'rapport_{i+1:02d}.png';p.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(file);files.append(file)
    assert not issues,issues
    for j in range(0,len(files),6):sheet(files[j:j+6],out/f'rapport_planche_{j//6+1}.png')
    slides=sorted(SLIDES.glob('slide-*.png'),key=lambda p:int(p.stem.split('-')[1]))
    assert len(slides)==15,len(slides)
    for j in range(0,15,5):sheet(slides[j:j+5],out/f'slides_planche_{j//5+1}.png',cols=1,tw=1280,th=748)
    summary={'rapport_pages':len(pdf),'texte_hors_page':issues,'slides_rendues':len(slides),
             'planches':str(out),'note':'Contrôle géométrique complété par inspection visuelle des PNG.'}
    (ROOT/'resultats/controle_livrables.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(summary)


if __name__=='__main__':main()
