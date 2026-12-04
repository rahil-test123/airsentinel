"""Saisie locale masquée de la clé OpenAQ, sans journal ni transmission."""
import argparse
from pathlib import Path
import tkinter as tk
from tkinter import messagebox
from dotenv import set_key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env', type=Path, default=Path(__file__).resolve().parents[1] / '.env')
    args = p.parse_args()
    fenetre = tk.Tk()
    fenetre.title('AirSentinel — Configuration OpenAQ')
    fenetre.geometry('610x240')
    fenetre.resizable(False, False)
    tk.Label(fenetre, text='Clé API personnelle OpenAQ', font=('Segoe UI', 14, 'bold')).pack(pady=(18, 8))
    tk.Label(fenetre, text='Copie ta clé depuis explore.openaq.org/account, puis colle-la ici.\nElle sera enregistrée uniquement dans le fichier .env local.', font=('Segoe UI', 10)).pack()
    saisie = tk.Entry(fenetre, show='*', width=62, font=('Segoe UI', 11))
    saisie.pack(pady=14)
    def sauver():
        cle = saisie.get().strip()
        if not cle or '\n' in cle or '\r' in cle:
            messagebox.showerror('Clé invalide', 'Colle uniquement la clé API, sur une seule ligne.')
            return
        try:
            args.env.parent.mkdir(parents=True, exist_ok=True)
            set_key(str(args.env), 'OPENAQ_API_KEY', cle, quote_mode='always')
        except OSError:
            messagebox.showerror('Enregistrement impossible', 'Le fichier .env ne peut pas être écrit.')
            return
        saisie.delete(0, tk.END)
        fenetre.destroy()
    tk.Button(fenetre, text='Enregistrer localement', command=sauver, font=('Segoe UI', 11)).pack()
    saisie.focus_set()
    fenetre.mainloop()


if __name__ == '__main__':
    main()
