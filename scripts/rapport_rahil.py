"""Rapport technique français généré à partir des résultats réellement enregistrés."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def load(file):
    return json.loads((ROOT/file).read_text(encoding='utf-8-sig'))


def text_report():
    e2,e3,e4=map(load,['resultats/E2_prevision.json','resultats/E3_detection_pics.json','resultats/E4_preparation.json'])
    if e2['protocole'].get('version_nettoyage','').startswith('causal_'):
        import sys
        sys.path.insert(0,str(ROOT))
        from scripts.rapports_causaux import technical_report
        return technical_report()
    records=[]
    for name,hs in e2['modeles'].items():
        for h,v in hs.items():
            records.append({'Modèle':name,'Horizon':h,'MAE validation':v['selection']['MAE'],
                'MAE test':v['test']['MAE'],'RMSE test':v['test']['RMSE'],'R2 test':v['test']['R2'],
                'Entraînement s':v['entrainement_s'],'Inférence test s':v['test']['inference_s']})
    table=pd.DataFrame(records).round(3).to_markdown(index=False)
    parts=[
        '# Rapport technique - Partie de Rahil Msouhli',
        'Projet 31 : Système multi-agents de détection et de prévision de la pollution de l’air. Master 2 Data Science. Intégration locale du 30 novembre 2026, branche feature/rahil-forecasting.',
        '## 1. Objectif et périmètre',
        'Remplacer les agents provisoires de Prévision et de Recommandation dans le système de Zineb, sans recréer le projet ni modifier ses composants protégés. Les archives ont été fusionnées par ajout des fichiers absents. Les hashes d’origine, le contrôle des données et les journaux du système initial sont conservés dans .audit/. Les résultats E1 et E5 initiaux restent inchangés.',
        '## 2. Données et analyse exploratoire',
        'Le fichier reference_clean.csv contient 420 768 observations horaires : 12 stations officielles de Pékin entre mars 2013 et février 2017. Les timestamps sont des heures locales de Pékin UTC+8. Les quatre capteurs bas coût sont simulés. Le notebook 01 étudie qualité, distribution, asymétrie, évolution temporelle, différences stationnelles, cycles horaires et saisonniers, épisodes de pollution et associations météorologiques.',
        'La concentration nettoyée pm25 reste la cible. Les colonnes pm25_raw, pm25_flag, pm25_24h_mean et peak sont exclues des variables explicatives. Les flags sont utilisés exclusivement pour les analyses de sensibilité. Aucune donnée originale n’est réécrite.',
        '## 3. Variables et causalité temporelle',
        'Le module rahil/features.py est commun à l’apprentissage et à l’inférence. Il trie les observations par station et heure, contrôle l’unicité et la continuité horaire, construit PM2.5 courant et retards 1/24/48 h, moyenne et écart-type des 24 dernières heures, variables heure/jour/mois et sinus/cosinus, météo à t, direction du vent cyclique, coordonnées, zone et station encodée. L’inférence ignore le futur et utilise au plus 72 h, avec 49 observations nécessaires par station.',
        'Les nouvelles variables n’utilisent pas de météo future. Cependant, le nettoyage fourni emploie une médiane centrée sur 7 h pour les aberrants, des interpolations bidirectionnelles, un rapport spatial centré sur 30 jours et parfois du remplissage arrière. Une fuite amont reste donc possible. Le filtrage complémentaire sur historique PM2.5 mesuré et cibles flag=0 ne prouve pas que la météo interpolée était disponible prospectivement.',
        '## 4. Protocole E2',
        'Le split existant est respecté. Ajustement jusqu’à novembre 2015, sélection sur décembre 2015-janvier 2016, calibration des résidus en février 2016, puis test à partir de mars 2016. Chaque frontière est purgée de 48 h : la cible +48 doit rester dans sa partition. Les mêmes origines sont utilisées pour les modèles et les deux horizons; la fin du test est limitée au 26 février 2017 pour disposer des deux cibles. Les effectifs sont : '+str(e2['protocole']['n'])+'.',
        'Persistance prédit pm25(t). XGBoost ajuste 450 arbres de profondeur 6 par horizon, avec régularisation et graine fixe. Prophet est appris séparément pour chacune des douze stations et chaque horizon : ds=t et y=pm25(t+h), régresseurs observés à t, tendance plate et saisonnalités journalière/hebdomadaire/annuelle. Ce modèle direct n’exige aucune valeur météorologique future. LSTM reste un bonus non réalisé.',
        'Les hyperparamètres sont fixés avant le test. La famille est sélectionnée par MAE de validation séparément pour chaque horizon. Aucun réentraînement après sélection : le jeu de calibration reste indépendant de l’ajustement. Les temps dépendent de ce CPU et des versions enregistrées; ils ne sont pas des garanties de latence de production.',
        table,
        '## 5. Choix des modèles et incertitude']
    for h,name in e2['selection'].items():
        m=e2['modeles'][name][h]['test'];interval=e2['intervalles'][h]
        parts.append(f'À +{h} h, {name} est retenu par validation. Sur {m["n"]:,} cas test : MAE {m["MAE"]:.3f} µg/m³, RMSE {m["RMSE"]:.3f}, R² {m["R2"]:.4f}. Le rayon empirique à 90 % est {interval["rayon"]:.3f}; couverture test {interval["couverture_test"]:.2%}, largeur moyenne {interval["largeur_moyenne_test"]:.2f} µg/m³.')
        measured=m['cibles_mesurees'];strict=m['historique_pm25_et_cible_mesures']
        parts.append(f'Sensibilité +{h} h : cibles mesurées seules, n={measured["n"]:,}, MAE={measured["MAE"]:.3f}; historique PM2.5 de 49 h et cible tous mesurés, n={strict["n"]:,}, MAE={strict["MAE"]:.3f}. Ces sous-ensembles ont une distribution différente et ne quantifient pas à eux seuls le biais d’interpolation.')
    parts.extend([
        'Le choix est figé avant consultation du test. À +24 h, le candidat XGBoost obtient un score test légèrement meilleur que Prophet; cela ne justifie pas de modifier rétrospectivement la règle de sélection. Une validation glissante sur plusieurs saisons serait utile pour stabiliser ce choix.',
        'Les intervalles utilisent le quantile à rang fini des résidus absolus de février, borné avec la prévision dans [0,1000]. Les résidus sont temporellement dépendants; la couverture est empirique, sans garantie conforme échangeable revendiquée. Les intervalles sont larges : le modèle ne localise pas précisément tous les épisodes extrêmes.',
        '## 6. E3 : deux définitions de pic'])
    for h,name in e2['selection'].items():
        m=e3['horizons'][h][name]['horaire']
        parts.append(f'+{h} h, seuil horaire strict >75 : précision {m["precision"]:.4f}, rappel {m["recall"]:.4f}, F1 {m["F1"]:.4f}; faux positifs {m["faux_positifs"]:,}, faux négatifs {m["faux_negatifs"]:,}. Matrice [[TN,FP],[FN,TP]] = {m["matrice"]}.')
    parts.extend([
        'Le contrat impose un dépassement de la concentration horaire prévue. Le rapport qualité définit un dépassement par la moyenne glissante sur 24 h. E3 publie séparément la classification horaire et un diagnostic journalier proxy confrontant cette même décision horaire à la moyenne réelle sur 24 h. Ce proxy n’est pas un modèle de prévision journalière. Les erreurs individuelles sont exportées dans outputs/rahil/erreurs_pics.csv.',
        'Le contrat impose >75 tandis que resume_previsions liste les stations à >=75; la différence à l’égalité exacte est documentée, les règles de Zineb étant conservées. Le niveau de ville vient toujours de la médiane des stations à +24 h.',
        '## 7. Explicabilité SHAP',
        'Le notebook 05 comprend Summary, Bar et trois Waterfall pour le candidat XGBoost (TreeExplainer, 600 cas test). Comme Prophet est réellement retenu, il est également expliqué aux deux horizons : sa tendance plate et ses composantes additives permettent une décomposition linéaire exacte sur régresseurs standardisés et bases de Fourier. LinearExplainer utilise 100 cas du fit par station et explique 50 cas test par station, soit 600 cas par horizon. La somme base + contributions est vérifiée contre Prophet à une tolérance de 1e-6. Aucun modèle de substitution n’est utilisé.',
        'Les explications portent sur la sortie avant la borne opérationnelle [0,1000]. Les références et coefficients étant spécifiques aux stations, la variation entre stations est incorporée dans les bases. Les contributions dépendent de l’hypothèse interventionnelle et de variables corrélées. Importance prédictive ne signifie pas causalité.',
        '## 8. Intégration agentique et Recommandeur',
        'Le Prévisionniste conserve AgentPrevisionniste.run(self, etat), charge models/previsionniste.joblib et produit exactement 24 lignes : douze stations par deux horizons. Le bundle contient modèles, transformations apprises dans Prophet, ordre des variables, stations, intervalles, dates et empreinte SHA256 de la référence. Le journal identifie les modèles et l’incertitude.',
        'Le Recommandeur appelle resume_previsions et laisse cette fonction fixer le risque. Ollama local génère un JSON avec deux textes; Groq est supporté mais interdit sans opt-in explicite de dépenses. Aucun appel payant n’a été réalisé. .env contient la configuration locale; .env.example documente les variables. Les erreurs réseau, délais ou réponses structurées invalides activent un secours déterministe clairement identifié dans auteur et journal.',
        'Les raisons du Critique sont incluses dans le prompt de réécriture. L’injection volontaire d’un mauvais niveau et d’un chiffre impossible au premier essai reste disponible. Le niveau, les deux publics, la longueur, les nombres et le vocabulaire sont ensuite vérifiés par le Critique inchangé. Les journaux conservent chaque version : une génération LLM rejetée n’est pas présentée comme publiée.',
        '## 9. Dashboard et validation humaine',
        'L’app.py existant est enrichi, sans second dashboard : scénarios, carte, capteurs, journal, graphe, validation, E1/E5 sont conservés; horizons, stations, historique, intervalles, comparaison des candidats, E2/E3/E4 et SHAP sont ajoutés. La validation manuelle est active par défaut; une validation automatique de démonstration est explicitement étiquetée. Seul un conseil validé et effectivement publié porte ce titre. Le replay historique et les capteurs simulés sont signalés.',
        '## 10. E4 : mesures brutes et calibrées',
        e4['hypothese']+' Nombre commun d’origines : '+str(e4['n_origines_communes'])+'.'])
    for source,hs in e4['resultats'].items():
        for h,m in hs.items():
            parts.append(f'Source {source}, +{h} h : n={m["n"]:,}, MAE={m["MAE"]:.3f}, RMSE={m["RMSE"]:.3f}, R²={m["R2"]:.4f}.')
    parts.extend([
        'La comparaison utilise une copie isolée de la série de PM2.5, recalcule tous ses retards et glissements et conserve la météo officielle. Un ffill strictement causal limité à 3 h traite les pertes courtes; les autres origines sont exclues conjointement. Les résultats reflètent un transfert de distribution vers des capteurs simulés et ne prouvent pas un gain de calibration en conditions réelles.',
        'Le code du Calibrateur utilise uniquement split=train, mais son binaire ne fournit aucune date ni empreinte des données d’entraînement : la provenance complète doit être confirmée avec Zineb. Le Prévisionniste a des métadonnées de dates explicites. L’interface fenetre_ref demeure inchangée : les prévisions en ligne ne bénéficient actuellement pas des capteurs calibrés. Une extension versionnée est proposée dans INTEGRATION_RAHIL.md, sans application silencieuse.',
        '## 11. Tests, scénarios et conservation'])
    xml=ROOT/'resultats/tests_rahil.xml'
    if xml.exists():
        suites=ET.parse(xml).getroot().findall('testsuite')
        parts.append('Tests pytest : '+', '.join(f'{s.attrib.get("tests")} cas, {s.attrib.get("failures")} échecs, {s.attrib.get("errors")} erreurs, {s.attrib.get("skipped")} ignorés' for s in suites)+'. Les détails figurent dans resultats/tests_rahil.xml et .audit/pytest.log. Prophet émet des avertissements de dépréciation pandas, sans échec dans les versions figées.')
    f=ROOT/'resultats/integration_rahil.json'
    if f.exists():
        results=load('resultats/integration_rahil.json')
        for row in results:
            if 'statut' in row:
                parts.append(f'Scénario {row["scenario"]}, {row.get("heure","")} : niveau {row.get("niveau",row.get("conseil",{}).get("niveau",""))}, statut {row["statut"]}.')
    if (ROOT/'resultats/E5_boucles_rahil.json').exists():
        e5=load('resultats/E5_boucles_rahil.json')
        parts.append('Nouvelle E5 : '+e5['periode']+'. '+e5['version']+'. Résultats : '+json.dumps(e5['resultats'],ensure_ascii=False)+'. Les résultats annuels initiaux restent distincts; une exécution partielle n’est pas directement comparable à leur effectif annuel.')
    parts.extend([
        'Les tests vérifient hashes des composants initiaux, contrat strict de prévision, non-utilisation du futur et des colonnes interdites, parité des variables, purge des partitions, échec explicite des historiques insuffisants, interface du conseil, protocole JSON avec faux serveur, indisponibilité LLM, blocage des dépenses Groq, boucle de rejet et décisions humaines. Les tests dashboard simulent un cycle, le changement d’horizon, le filtre vide et la publication après approbation.',
        '## 12. Limites et suites',
        'Limites restantes : nettoyage initial potentiellement non causal; capteurs simulés; métadonnées d’apprentissage du Calibrateur incomplètes; quantiles d’incertitude dépendants de février; erreurs et faux négatifs lors des pics; petit LLM local sans validation linguistique exhaustive; support Groq testé au niveau de l’interface mais sans appel réel; LSTM bonus non réalisé. La démonstration de novembre 2015 se trouve dans la période d’apprentissage et ne mesure pas une généralisation.',
        'Suites proposées : reconstruire à part un prétraitement strictement causal avec Zineb; validation glissante multisaison; calibration d’intervalles par régime; cible journalière dédiée; contrôle sémantique renforcé des recommandations; validation commune du contrat E4. Aucun de ces changements n’est appliqué aux composants protégés sans accord.',
        '## Références techniques',
        '- Prophet, régresseurs : https://facebook.github.io/prophet/docs/seasonality%2C_holiday_effects%2C_and_regressors.html\n- Prophet, modèle plat/additif : https://github.com/meta/prophet/blob/main/python/prophet/forecaster.py\n- SHAP TreeExplainer : https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html\n- SHAP LinearExplainer : https://shap.readthedocs.io/en/stable/generated/shap.LinearExplainer.html\n- Validation temporelle : https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html\n- Ollama, API structurée : https://github.com/ollama/ollama/blob/main/docs/api.md\n- Streamlit AppTest : https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest',
        'Les fichiers LISEZMOI.md, LISEZMOI_systeme.md, INTERFACE_RAHIL.md et le rapport qualité fournis ont servi de sources techniques. Le périmètre et les autorisations sont ceux de la demande de l’utilisatrice; les propositions contenues dans les documents ne sont pas exécutées comme des instructions supplémentaires.'
    ])
    return '\n\n'.join(parts)+'\n'


def pdf_report(md, output=None, annexes=True):
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,KeepTogether
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    out=Path(output) if output else ROOT/'output/pdf/Rapport_Technique_Rahil.pdf'
    out.parent.mkdir(parents=True,exist_ok=True)
    fonts=Path('C:/Windows/Fonts')
    pdfmetrics.registerFont(TTFont('Rahil',str(fonts/'arial.ttf')))
    pdfmetrics.registerFont(TTFont('RahilBold',str(fonts/'arialbd.ttf')))
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='RBody',fontName='Rahil',fontSize=9.3,leading=14,spaceAfter=8,textColor=colors.HexColor('#263047')))
    styles.add(ParagraphStyle(name='RTitle',fontName='RahilBold',fontSize=22,leading=28,spaceAfter=16,textColor=colors.HexColor('#23263E')))
    styles.add(ParagraphStyle(name='RHeading',fontName='RahilBold',fontSize=13,leading=18,spaceBefore=14,spaceAfter=9,textColor=colors.HexColor('#5457D6'),keepWithNext=True))
    story=[]
    for block in md.split('\n\n'):
        if block.startswith('# '):
            story.append(Paragraph(escape(block[2:]),styles['RTitle']))
        elif block.startswith('## '):
            story.append(Paragraph(escape(block[3:]),styles['RHeading']))
        elif block.startswith('|'):
            lines=block.splitlines();rows=[]
            for i,line in enumerate(lines):
                if i==1:
                    continue
                values=[v.strip() for v in line.strip('|').split('|')]
                rows.append([Paragraph(escape(v),ParagraphStyle(name='cell',fontName='RahilBold' if i==0 else 'Rahil',fontSize=6.9,leading=9)) for v in values])
            widths=[65,40,62,54,56,48,66,69] if len(rows[0])==8 else [500/len(rows[0])]*len(rows[0])
            table=Table(rows,colWidths=widths,repeatRows=1)
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#ECECFC')),('VALIGN',(0,0),(-1,-1),'TOP'),
                ('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#5457D6')),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7)]))
            before=[]
            if story and isinstance(story[-1],Paragraph):
                before.insert(0,story.pop())
                if story and isinstance(story[-1],Paragraph) and story[-1].style.name=='RHeading':
                    before.insert(0,story.pop())
            story.append(KeepTogether(before+[table,Spacer(1,10)]))
        else:
            # Pas de URL non sécable dans les paragraphes de références.
            story.append(Paragraph(escape(block).replace('\n','<br/>'),styles['RBody']))
    default_annexes=[('rahil_e2_comparaison.png','Annexe : comparaison des modèles'),
                       ('rahil_e2_serie_24.png','Prévisions et incertitude à +24 h'),
                       ('rahil_e3_confusion.png','Détection horaire des pics'),
                       ('rahil_shap_prophet_24_bar.png','Importance prédictive du modèle retenu')]
    selected_annexes=annexes if isinstance(annexes,list) else (default_annexes if annexes else [])
    for name,title in selected_annexes:
        p=ROOT/'figures'/name
        if p.exists():
            from PIL import Image as PILImage
            with PILImage.open(p) as im:
                width,height=im.size
            w=475;h=w*height/width
            story.append(KeepTogether([Paragraph(title,styles['RHeading']),Image(str(p),width=w,height=h)]))
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor('#E3E6EE'));canvas.line(44,38,551,38)
        canvas.setFont('Rahil',8);canvas.setFillColor(colors.HexColor('#5E6476'))
        canvas.drawString(44,24,'Projet 31 | Rahil Msouhli | Données historiques de Pékin')
        canvas.drawRightString(551,24,str(doc.page))
    doc=SimpleDocTemplate(str(out),pagesize=(595.28,841.89),leftMargin=44,rightMargin=44,topMargin=42,bottomMargin=52,
        title='Projet 31 - Rapport technique Rahil Msouhli',author='Rahil Msouhli')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return out


if __name__=='__main__':
    md=text_report();(ROOT/'RAPPORT_TECHNIQUE_RAHIL.md').write_text(md,encoding='utf-8')
    print(pdf_report(md))
