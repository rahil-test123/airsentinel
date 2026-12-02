"""Recommandeur LLM local (Ollama) ou Groq avec secours explicitement identifié."""
import json
import os
import re
import time
from pathlib import Path
import requests
from dotenv import load_dotenv
from agents.regles import resume_previsions

SCHEMA={'type':'object','properties':{
    'texte_public':{'type':'string','maxLength':250},'texte_sensibles':{'type':'string','maxLength':250}},
    'required':['texte_public','texte_sensibles'],'additionalProperties':False}

FALLBACK={
    'faible':('Le niveau prévu permet de maintenir les activités habituelles.',
              'Personnes sensibles : adaptez vos activités selon les consignes locales.'),
    'modéré':('Le niveau prévu est modéré. Privilégiez les espaces éloignés des axes très fréquentés.',
              'Personnes sensibles : limitez les efforts intenses dehors.'),
    'élevé':('Pollution élevée prévue : limitez les activités physiques intenses dehors.',
             'Enfants, personnes âgées et asthmatiques : évitez les efforts intenses en extérieur.'),
    'très élevé':('Pollution très élevée prévue : évitez les efforts dehors et suivez les consignes locales.',
                  'Enfants, personnes âgées et asthmatiques : réduisez les sorties et les efforts en extérieur.')}

PLAN={
    'faible':{'public':'maintenez les activités habituelles en suivant les consignes locales',
              'sensibles':'adaptez vos activités aux consignes locales, sans promettre une absence de risque'},
    'modéré':{'public':'privilégiez des espaces éloignés du trafic intense',
              'sensibles':'limitez les efforts physiques intenses dehors'},
    'élevé':{'public':'limitez les efforts physiques intenses dehors',
             'sensibles':'évitez les activités physiques intenses dehors et limitez les sorties non indispensables'},
    'très élevé':{'public':'évitez les efforts physiques dehors et suivez les consignes locales',
                  'sensibles':'réduisez les sorties non indispensables et les efforts physiques dehors'}}


class AgentRecommandeur:
    nom='Recommandeur (LLM avec secours explicite)'

    def __init__(self,provider=None):
        load_dotenv(Path(__file__).resolve().parents[1]/'.env',override=False)
        self.provider=(provider or os.getenv('RAHIL_LLM_PROVIDER','ollama')).lower()
        self.unavailable_until=0.0

    @staticmethod
    def prompt(resume,raisons):
        return ('Tu reformules en français des consignes de réduction de l’exposition à la pollution. '
            'Réponds en JSON : texte_public et texte_sensibles. Une phrase différente par public, moins de 30 mots chacune, '
            'maximum 250 caractères chacune et total inférieur à 600. '
            'Reformule uniquement les actions autorisées ci-dessous, sans ajouter de durée, de nombre (même en lettres), '
            'de délai, de garantie ou d’autre action. Ne prétends pas que sortir moins réduit la pollution elle-même. '
            'Adresse-toi au lecteur à l’impératif. Commence le texte sensible par « Personnes sensibles : ». '
            'Au risque élevé ou très élevé, utilise « limitez », « évitez » ou « réduisez ». '
            'Aucun vocabulaire médical : diagnostic, traitement, médicament, guérir, ordonnance, prescrire. '
            'Le niveau de risque est fixé; ne le recalcule pas. La concentration de ville est une médiane, pas une moyenne. '
            'Ne cite aucune concentration. '
            'Exemple de deux textes distincts pour un risque élevé : '
            '{"texte_public":"Limitez les efforts physiques intenses à l’extérieur.",'
            '"texte_sensibles":"Personnes sensibles : évitez les efforts intenses dehors et réduisez les sorties non indispensables."}. '
            'Adapte cet exemple au niveau et aux actions autorisées. '
            '\nActions autorisées : '+json.dumps(PLAN[resume['niveau']],ensure_ascii=False)+
            '\nPrévisions factuelles à +24 h : '+json.dumps(resume,ensure_ascii=False)+
            '\nRaisons du rejet précédent à corriger : '+json.dumps(raisons,ensure_ascii=False))

    def generate(self,prompt):
        if self.provider in ('disabled','deterministic','secours'):
            raise RuntimeError('mode déterministe demandé explicitement')
        if time.monotonic()<self.unavailable_until:
            raise RuntimeError('fournisseur indisponible : circuit temporairement ouvert')
        timeout=float(os.getenv('RAHIL_LLM_TIMEOUT','90'))
        if self.provider=='ollama':
            model=os.getenv('OLLAMA_MODEL','qwen2.5:1.5b')
            url=os.getenv('OLLAMA_URL','http://127.0.0.1:11434').rstrip('/')
            response=requests.post(url+'/api/generate',timeout=(3,timeout),json={
                'model':model,'prompt':prompt,'format':SCHEMA,'stream':False,
                'options':{'temperature':0,'seed':31,'num_predict':220,'num_ctx':2048,'num_thread':4}})
            response.raise_for_status()
            text=response.json()['response']
            author=f'Recommandeur (LLM Ollama : {model})'
        elif self.provider=='groq':
            if os.getenv('RAHIL_ALLOW_PAID_API','false').lower()!='true':
                raise RuntimeError('Groq bloqué : accord sur les dépenses absent')
            key,model=os.getenv('GROQ_API_KEY'),os.getenv('GROQ_MODEL')
            if not key or not model:
                raise RuntimeError('Configuration Groq incomplète')
            response=requests.post('https://api.groq.com/openai/v1/chat/completions',timeout=(3,timeout),
                headers={'Authorization':'Bearer '+key},json={'model':model,'temperature':0,
                'messages':[{'role':'user','content':prompt}],
                'response_format':{'type':'json_object'}})
            response.raise_for_status()
            text=response.json()['choices'][0]['message']['content']
            author=f'Recommandeur (LLM Groq : {model})'
        else:
            raise ValueError('Fournisseur LLM inconnu')
        content=json.loads(text)
        if not isinstance(content,dict) or set(content)!=set(SCHEMA['required']):
            raise ValueError('Clés JSON du conseil incorrectes')
        if not all(isinstance(v,str) and v.strip() for v in content.values()):
            raise ValueError('Textes LLM absents ou incorrects')
        # Normalisation des étiquettes uniquement; les actions restent celles du LLM.
        public=re.sub(r'^\s*(?:personnes sensibles|grand public)\s*:\s*','',content['texte_public'],flags=re.IGNORECASE).strip()
        if not public:
            raise ValueError('Message grand public vide')
        content['texte_public']=public[0].upper()+public[1:]
        content['texte_sensibles']=content['texte_sensibles'].strip()
        if not content['texte_sensibles'].casefold().startswith('personnes sensibles'):
            content['texte_sensibles']='Personnes sensibles : '+content['texte_sensibles']
        sensitive_action=re.sub(r'^personnes sensibles\s*:\s*','',content['texte_sensibles'],flags=re.IGNORECASE).strip()
        if content['texte_public'].casefold()==sensitive_action.casefold():
            raise ValueError('Les deux publics doivent recevoir des textes distincts')
        if sum(len(v) for v in content.values())+1>600:
            raise ValueError('Textes LLM au-delà de 600 caractères')
        combined=' '.join(content.values())
        if re.search(r'\d|\b(?:minutes?|heures?|jours?|semaines?)\b',combined,flags=re.IGNORECASE):
            raise ValueError('Nombre ou durée non autorisé dans la formulation LLM')
        return content['texte_public'],content['texte_sensibles'],author

    def run(self, etat):
        resume=resume_previsions(etat['previsions'])
        essai=etat.get('essais_conseil',0)
        raisons=etat.get('critique',{}).get('raisons',[]) if essai>0 else []
        t=time.perf_counter();detail='génération réelle par le LLM'
        try:
            public,sensibles,author=self.generate(self.prompt(resume,raisons))
        except (requests.RequestException,ValueError,KeyError,TypeError,RuntimeError) as error:
            public,sensibles=FALLBACK[resume['niveau']]
            author='Recommandeur (secours déterministe)'
            detail=f'LLM indisponible ou réponse invalide ({type(error).__name__}); secours déterministe'
            if isinstance(error,RuntimeError):
                detail+=' : '+str(error)
            self.unavailable_until=time.monotonic()+30
        niveau=resume['niveau']
        if etat.get('injecter_erreur_conseil') and essai==0:
            niveau='faible' if niveau!='faible' else 'élevé'
            public='Pollution prévue : 99999 µg/m³. '+public
            detail+='; erreur volontaire injectée au premier essai'
        etat['conseil']={'niveau':niveau,'horizon_h':24,'texte_public':public,
            'texte_sensibles':sensibles,'version':essai+1,'auteur':author}
        etat['essais_conseil']=essai+1
        etat.setdefault('journal',[]).append({'heure':str(etat['heure']),'agent':'Recommandeur',
            'decision':'conseil rédigé','raison':f'niveau « {niveau} », version {essai+1}; {detail}'+
            ('; réécrit après rejet : '+'; '.join(raisons) if raisons else ''),
            'mode':author,'duree_s':round(time.perf_counter()-t,3),'conseil':etat['conseil'].copy()})
        return etat
