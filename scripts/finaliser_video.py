"""Convertit l'enregistrement réel en MP4 de trois minutes, sans audio artificiel."""
import json
from pathlib import Path
import subprocess
import imageio_ffmpeg

ROOT=Path(__file__).resolve().parents[1]


if __name__=='__main__':
    meta=json.loads((ROOT/'.audit/finalisation_20261202/video_source.json').read_text(encoding='utf-8'))
    assert not meta['errors'] and meta['seconds']>=180
    out=ROOT/'output/video/AirSentinel_demo_3min.mp4';out.parent.mkdir(parents=True,exist_ok=True)
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg,'-y','-ss','5','-i',meta['path'],'-an','-vf','fps=20,tpad=stop_mode=clone:stop_duration=10',
        '-t','180','-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)
    info=subprocess.run([ffmpeg,'-i',str(out)],capture_output=True,text=True).stderr
    assert 'Duration: 00:03:00.00' in info,info[:1000]
    audit=ROOT/'.audit/finalisation_20261202/video_controle';audit.mkdir(exist_ok=True)
    for second in [0,15,50,90,125,150,170,179]:
        subprocess.run([ffmpeg,'-y','-ss',str(second),'-i',str(out),'-frames:v','1',str(audit/f'image_{second:03d}.png')],check=True,capture_output=True)
    (ROOT/'resultats/controle_video.json').write_text(json.dumps({'duree_secondes':180,'fichier':'output/video/AirSentinel_demo_3min.mp4',
        'nature':'Capture du vrai tableau de bord, cinq secondes de chargement retirées, légendes, sans voix',
        'erreurs_navigateur':meta['errors'],'captures_controle':[str(x.name) for x in audit.glob('*.png')]},ensure_ascii=False,indent=2),encoding='utf-8')
    print(out)
