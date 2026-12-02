"""Relecture locale structurée, complément des règles déterministes du Critique."""
import json
import os
import requests
from agents.critique import AgentCritique


class CritiqueLocal(AgentCritique):
    @staticmethod
    def relecture_llm(conseil,resume):
        schema={'type':'object','properties':{'valide':{'type':'boolean'},'raison':{'type':'string'}},'required':['valide','raison'],'additionalProperties':False}
        prompt=('Vérifie ce conseil de pollution. Le niveau attendu est fourni. Les règles numériques ont déjà été vérifiées. '
            'Accepte un conseil bref, prudent, cohérent avec le niveau et sans diagnostic ni prescription. '
            'Le conseil ne doit pas forcément contenir de chiffres. Renvoie le JSON demandé.\n'
            +json.dumps({'resume':resume,'conseil':conseil},ensure_ascii=False))
        try:
            r=requests.post(os.getenv('OLLAMA_URL','http://127.0.0.1:11434').rstrip('/')+'/api/generate',
                json={'model':os.getenv('OLLAMA_MODEL','qwen2.5:1.5b'),'prompt':prompt,'format':schema,'stream':False,
                      'options':{'temperature':0,'num_predict':160}},timeout=(5,90))
            r.raise_for_status();body=json.loads(r.json()['response'])
            if type(body.get('valide')) is not bool or not isinstance(body.get('raison'),str):
                raise ValueError('Schéma de relecture invalide')
            return body['valide'],'LLM Ollama : '+body['raison']
        except (requests.RequestException,ValueError,KeyError):
            # Échec explicite; les règles restent actives et la provenance ne prétend pas une relecture.
            return None,'LLM Ollama indisponible; contrôle déterministe seul'
