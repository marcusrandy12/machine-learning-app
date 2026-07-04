"""
report.py
---------
Generation automatique d'un rapport PDF synthetique destine a un recruteur,
a partir d'un profil de joueur (existant ou simule) et de son analyse
(prediction, verdict, forces/faiblesses, explication SHAP).

Utilise fpdf2 (pur Python, aucune dependance systeme). Le texte est
nettoye pour l'encodage Latin-1 (les polices "core" de fpdf2 ne
supportent pas les emojis, mais gerent nativement les accents francais).
"""

from datetime import datetime
from fpdf import FPDF, XPos, YPos


def _clean(text: str) -> str:
    """Retire les caracteres non representables en Latin-1 (emojis, etc.)
    tout en conservant les accents francais."""
    if text is None:
        return ""
    return str(text).encode("latin-1", "ignore").decode("latin-1")


class RecruiterReport(FPDF):
    dataset_label = "Jeu de donnees actif"

    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(30, 41, 59)
        self.cell(0, 10, _clean("Sport Analytique — Rapport Recruteur"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 5, _clean(f"Genere le {datetime.now().strftime('%d/%m/%Y a %H:%M')} — {self.dataset_label}"),
                   new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(220, 220, 220)
        self.line(10, self.get_y() + 2, 200, self.get_y() + 2)
        self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 7)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, _clean(
            "Rapport genere automatiquement a partir d'un modele statistique (n=52 joueurs). "
            "A utiliser en complement du scouting terrain/video, jamais comme verdict autonome."
        ), align="C")

    def section_title(self, title):
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(30, 41, 59)
        self.cell(0, 8, _clean(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

    def body_text(self, text, size=10.5):
        self.set_font("Helvetica", "", size)
        self.set_text_color(50, 50, 50)
        self.multi_cell(0, 6, _clean(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

    def bullet(self, text, color=(50, 50, 50)):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(*color)
        self.multi_cell(0, 6, _clean(f"- {text}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def verdict_box(self, verdict_label, justification, hex_color):
        r, g, b = tuple(int(hex_color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
        self.set_fill_color(r, g, b)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 12)
        y_start = self.get_y()
        self.multi_cell(0, 8, _clean(f"Verdict : {verdict_label}"), fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 6, _clean(justification), fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(0, 0, 0)
        self.ln(3)


def generate_recruiter_report(
    player_name: str,
    team: str,
    position: str,
    note: float,
    label: str,
    label_color: str,
    description: str,
    forces: list,
    faiblesses: list,
    verdict: dict,
    reliability_sentence: str,
    top_positive_factors: list = None,
    top_negative_factors: list = None,
    key_stats: dict = None,
    dataset_label: str = "Jeu de donnees actif",
) -> bytes:
    """
    Construit le rapport PDF et retourne son contenu en bytes
    (pret a etre transmis a st.download_button).
    """
    pdf = RecruiterReport()
    pdf.dataset_label = dataset_label
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # --- Identite du joueur ---
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(20, 20, 20)
    pdf.cell(0, 9, _clean(player_name), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(0, 6, _clean(f"{team} — {position}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)

    # --- Note et niveau ---
    r, g, b = tuple(int(label_color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(r, g, b)
    pdf.cell(0, 12, _clean(f"Note d'Efficacite : {note:.2f}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, _clean(f"Niveau : {label}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(80, 80, 80)
    pdf.multi_cell(0, 6, _clean(description), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)

    # --- Statistiques cles ---
    if key_stats:
        pdf.section_title("Statistiques cles")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(50, 50, 50)
        for k, v in key_stats.items():
            pdf.cell(0, 6, _clean(f"- {k} : {v}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)

    # --- Verdict de recrutement ---
    pdf.section_title("Verdict de recrutement")
    pdf.verdict_box(verdict["verdict"], verdict["justification"], verdict["color"])

    # --- Forces / faiblesses ---
    pdf.section_title("Points forts")
    if forces:
        for f in forces:
            pdf.bullet(f, color=(26, 122, 60))
    else:
        pdf.body_text("Aucun point fort marquant releve.")
    pdf.ln(2)

    pdf.section_title("Points de vigilance")
    if faiblesses:
        for f in faiblesses:
            pdf.bullet(f, color=(192, 57, 43))
    else:
        pdf.body_text("Aucun signal negatif marquant.")
    pdf.ln(2)

    # --- Explication de la prediction (SHAP) ---
    if top_positive_factors or top_negative_factors:
        pdf.section_title("Pourquoi cette note ? (explication du modele)")
        if top_positive_factors:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(26, 122, 60)
            pdf.cell(0, 6, _clean("Facteurs qui augmentent la note :"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            for f in top_positive_factors:
                pdf.bullet(f, color=(26, 122, 60))
        if top_negative_factors:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(192, 57, 43)
            pdf.cell(0, 6, _clean("Facteurs qui diminuent la note :"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            for f in top_negative_factors:
                pdf.bullet(f, color=(192, 57, 43))
        pdf.ln(2)

    # --- Fiabilite ---
    pdf.section_title("Fiabilite de cette estimation")
    pdf.body_text(reliability_sentence)

    return bytes(pdf.output())
