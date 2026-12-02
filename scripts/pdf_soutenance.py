"""Copie PDF de secours des rendus validés ; la présentation modifiable reste dans Spaces."""
from pathlib import Path
import pymupdf

ROOT=Path(__file__).resolve().parents[1]
renders=Path(r'C:\Users\hp\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\Codex\web\Codex\artifact-sessions\exports\latest\91304d5a94ec2bdc89e581b9d6392f05aafa5b65f64650745e2781e98a7aa325')
if __name__=='__main__':
    doc=pymupdf.open()
    for i in range(1,16):
        p=doc.new_page(width=960,height=540)
        p.insert_image(p.rect,filename=str(renders/f'slide-{i}.png'))
    doc.set_metadata({'title':'AirSentinel — Soutenance','author':'Rahil Msouhli et Zineb',
        'subject':'PDF de secours ; original modifiable dans Spaces'})
    out=ROOT/'output/pdf/Presentation_AirSentinel.pdf'
    doc.save(out,deflate=True)
    print(out)
