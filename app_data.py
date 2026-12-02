"""DataClean & Forecast — nettoyage automatique de fichiers de ventes et prévisions.

Lancement : python -m streamlit run app_data.py
"""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression

# ---------------------------------------------------------------------------
# Configuration générale
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="DataClean & Forecast",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLONNES_ATTENDUES = ["Date", "Produit", "Categorie", "Quantite", "Prix_Unitaire", "Cout_Unitaire"]

# Variantes de noms de colonnes acceptées (clé = nom normalisé sans accent, minuscule)
ALIAS_COLONNES = {
    "date": "Date",
    "date_vente": "Date",
    "produit": "Produit",
    "article": "Produit",
    "categorie": "Categorie",
    "famille": "Categorie",
    "quantite": "Quantite",
    "qte": "Quantite",
    "qty": "Quantite",
    "prix_unitaire": "Prix_Unitaire",
    "prix": "Prix_Unitaire",
    "pu": "Prix_Unitaire",
    "prix_de_vente": "Prix_Unitaire",
    "cout_unitaire": "Cout_Unitaire",
    "cout": "Cout_Unitaire",
    "cout_achat": "Cout_Unitaire",
    "prix_achat": "Cout_Unitaire",
}

MOIS_FR = ["janv.", "févr.", "mars", "avr.", "mai", "juin",
           "juil.", "août", "sept.", "oct.", "nov.", "déc."]

COULEURS = {
    "ca": "#2563EB",
    "marge": "#059669",
    "tendance": "#94A3B8",
    "prevision": "#D97706",
    "bande": "rgba(217, 119, 6, 0.15)",
}
PALETTE_CATEGORIES = ["#2563EB", "#059669", "#D97706", "#7C3AED", "#DB2777", "#0891B2", "#65A30D", "#DC2626"]

ESP = " "  # espace insécable

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 10px;
        padding: 14px 18px;
    }
    div[data-testid="stMetricLabel"] p { font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Formatage à la française
# ---------------------------------------------------------------------------

def fr_nombre(x: float, decimales: int = 0) -> str:
    """1234567.891 -> '1 234 567,89' (espace insécable comme séparateur de milliers)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"{x:,.{decimales}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ESP)


def fr_euros(x: float, decimales: int = 0) -> str:
    return f"{fr_nombre(x, decimales)}{ESP}€"


def fr_pct(x: float, decimales: int = 1) -> str:
    return f"{fr_nombre(x, decimales)}{ESP}%"


def libelle_mois(periode: pd.Period) -> str:
    return f"{MOIS_FR[periode.month - 1]} {periode.year}"


def sans_accents(texte: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", texte) if not unicodedata.combining(c))


# ---------------------------------------------------------------------------
# 1. Générateur de données brutes de test
# ---------------------------------------------------------------------------

CATALOGUE = [
    # (Produit, Catégorie, Prix unitaire, Coût unitaire, poids de vente)
    ("Ordinateur portable Pro 14", "Électronique", 1249.90, 890.00, 3),
    ("Écran 27 pouces", "Électronique", 289.00, 198.00, 5),
    ("Casque Bluetooth", "Électronique", 129.90, 71.50, 6),
    ("Souris ergonomique", "Accessoires", 49.90, 21.00, 8),
    ("Clavier mécanique", "Accessoires", 89.00, 47.00, 6),
    ("Sac à dos ordinateur", "Accessoires", 59.90, 24.50, 5),
    ("Chaise de bureau", "Mobilier", 349.00, 205.00, 4),
    ("Bureau assis-debout", "Mobilier", 599.00, 388.00, 2),
    ("Lampe LED", "Mobilier", 39.90, 15.80, 5),
    ("Ramette papier A4", "Fournitures", 6.50, 3.40, 9),
    ("Stylos (lot de 10)", "Fournitures", 8.90, 3.10, 7),
    ("Cartouche d'encre", "Fournitures", 34.90, 17.20, 6),
]


def _montant_texte_fr(x: float, avec_euro: bool = True) -> str:
    s = f"{x:,.2f}".replace(",", " ").replace(".", ",")
    return f"{s} €" if avec_euro else s


@st.cache_data(show_spinner=False)
def generer_fichier_test(graine: int = 42) -> bytes:
    """Génère un fichier Excel de ventes (12 mois, ~250 lignes) truffé d'anomalies réalistes."""
    rng = np.random.default_rng(graine)
    aujourd_hui = date.today()
    fin = pd.Period(aujourd_hui, freq="M") - 1          # dernier mois complet
    mois = pd.period_range(end=fin, periods=12, freq="M")

    poids = np.array([p[4] for p in CATALOGUE], dtype=float)
    poids /= poids.sum()
    saison = [1.15, 0.85, 0.90, 0.95, 1.00, 0.95, 0.85, 0.80, 1.10, 1.05, 1.10, 1.25]  # janv. → déc.

    lignes = []
    for i, m in enumerate(mois):
        nb = int(round(17 + i * 0.6 + rng.normal(0, 1.5)))
        for _ in range(nb):
            produit, cat, prix, cout, _ = CATALOGUE[rng.choice(len(CATALOGUE), p=poids)]
            jour = int(rng.integers(1, m.days_in_month + 1))
            qte_base = 1 if prix > 250 else int(rng.integers(1, 6))
            qte = max(1, int(round(qte_base * saison[m.month - 1] * (1 + i * 0.03) + rng.normal(0, 0.6))))
            prix_applique = round(prix * rng.choice([1, 1, 1, 0.95, 0.9]), 2)  # remises ponctuelles
            lignes.append({
                "Date": datetime(m.year, m.month, jour),
                "Produit": produit,
                "Categorie": cat,
                "Quantite": qte,
                "Prix_Unitaire": prix_applique,
                "Cout_Unitaire": cout,
            })

    df = pd.DataFrame(lignes).astype(object)
    n = len(df)

    # --- Anomalie 2 : formats de dates incohérents ---------------------------------
    for idx in range(n):
        d = df.at[idx, "Date"]
        tirage = rng.random()
        if tirage < 0.30:
            df.at[idx, "Date"] = d.strftime("%Y-%m-%d")
        elif tirage < 0.55:
            df.at[idx, "Date"] = d.strftime("%d/%m/%Y")
        elif tirage < 0.62:
            df.at[idx, "Date"] = d.strftime("%d-%m-%Y")
        # sinon : vraie date Excel
    for idx, txt in zip(rng.choice(n, 4, replace=False), ["date inconnue", "32/13/2026", "à vérifier", "N/A"]):
        df.at[idx, "Date"] = txt

    # --- Anomalie 3 : prix avec €, espaces, virgules ---------------------------------
    for col, taux in (("Prix_Unitaire", 0.55), ("Cout_Unitaire", 0.30)):
        for idx in range(n):
            if rng.random() < taux:
                v = float(df.at[idx, col])
                style = rng.integers(0, 4)
                if style == 0:
                    df.at[idx, col] = _montant_texte_fr(v)            # "1 249,90 €"
                elif style == 1:
                    df.at[idx, col] = _montant_texte_fr(v, False)     # "1 249,90"
                elif style == 2:
                    df.at[idx, col] = f"{v:.2f}€"                    # "1249.90€"
                else:
                    df.at[idx, col] = f" {str(v).replace('.', ',')} "  # " 1249,9 "

    # --- Anomalie 4 : espaces parasites et casse incohérente -------------------------
    for idx in range(n):
        if rng.random() < 0.40:
            cat = df.at[idx, "Categorie"]
            variantes = [f"  {cat.lower()} ", sans_accents(cat), cat.upper(), sans_accents(cat).upper(),
                         f"{cat} ", cat.lower()]
            df.at[idx, "Categorie"] = variantes[rng.integers(0, len(variantes))]
        if rng.random() < 0.12:
            prod = df.at[idx, "Produit"]
            variantes = [f" {prod}", f"{prod}  ", prod.upper(), prod.lower(), prod.replace(" ", "  ", 1)]
            df.at[idx, "Produit"] = variantes[rng.integers(0, len(variantes))]

    # --- Anomalie 5 : valeurs manquantes et aberrantes --------------------------------
    for col, nb in (("Quantite", 3), ("Prix_Unitaire", 2), ("Produit", 2), ("Categorie", 2), ("Cout_Unitaire", 1)):
        for idx in rng.choice(n, nb, replace=False):
            df.at[idx, col] = np.nan
    for idx, val in zip(rng.choice(n, 6, replace=False), [-2, 0, -1, 0, -5, -3]):
        df.at[idx, "Quantite"] = val

    # --- Anomalie 1 : doublons exacts --------------------------------------------------
    copies = df.iloc[rng.choice(n, 12, replace=False)]
    df = pd.concat([df, copies], ignore_index=True)
    df = df.sample(frac=1, random_state=graine).reset_index(drop=True)

    tampon = io.BytesIO()
    with pd.ExcelWriter(tampon, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Ventes")
        ws = writer.sheets["Ventes"]
        for lettre, largeur in zip("ABCDEF", (14, 30, 18, 10, 16, 16)):
            ws.column_dimensions[lettre].width = largeur
        for cell in ws["A"][1:]:
            if isinstance(cell.value, datetime):
                cell.number_format = "DD/MM/YYYY"
    return tampon.getvalue()


# ---------------------------------------------------------------------------
# 2. Lecture et pipeline de nettoyage
# ---------------------------------------------------------------------------

class ErreurFichier(Exception):
    """Erreur de lecture ou de structure, avec un message destiné à l'utilisateur."""


@dataclass
class RapportQualite:
    lignes_importees: int = 0
    doublons: int = 0
    lignes_ecartees: int = 0
    lignes_conservees: int = 0
    dates_normalisees: int = 0
    montants_normalises: int = 0
    textes_normalises: int = 0
    journal: list = field(default_factory=list)

    @property
    def formats_normalises(self) -> int:
        return self.dates_normalisees + self.montants_normalises + self.textes_normalises

    def noter(self, ligne: int, colonne: str, type_: str, avant, apres) -> None:
        self.journal.append({
            "Ligne (fichier)": ligne,
            "Colonne": colonne,
            "Type de correction": type_,
            "Valeur d'origine": "(vide)" if _est_vide(avant) else str(avant),
            "Valeur corrigée / action": str(apres),
        })


def _est_vide(v) -> bool:
    if v is None:
        return True
    if isinstance(v, str):
        return v.strip() == ""
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def lire_fichier(nom: str, contenu: bytes) -> pd.DataFrame:
    nom = nom.lower()
    try:
        if nom.endswith((".xlsx", ".xlsm", ".xls")):
            df = pd.read_excel(io.BytesIO(contenu), dtype=object)
        elif nom.endswith((".csv", ".txt")):
            df = None
            for encodage in ("utf-8-sig", "cp1252", "latin-1"):
                try:
                    df = pd.read_csv(io.BytesIO(contenu), sep=None, engine="python",
                                     dtype=str, encoding=encodage, keep_default_na=True)
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                raise ErreurFichier("L'encodage du fichier CSV n'a pas pu être reconnu (essayez UTF-8).")
            df = df.astype(object)
        else:
            raise ErreurFichier("Format non pris en charge. Importez un fichier **.csv** ou **.xlsx**.")
    except ErreurFichier:
        raise
    except Exception as exc:  # fichier corrompu, mauvais format…
        raise ErreurFichier(f"Le fichier n'a pas pu être lu ({type(exc).__name__} : {exc}).") from exc

    df = df.dropna(how="all")  # lignes totalement vides
    if df.empty:
        raise ErreurFichier("Le fichier ne contient aucune ligne de données.")
    return df


def harmoniser_colonnes(df: pd.DataFrame) -> pd.DataFrame:
    """Renomme les colonnes reconnues vers les noms attendus ; lève une erreur claire si certaines manquent."""
    correspondance = {}
    for col in df.columns:
        cle = re.sub(r"[\s\-\.]+", "_", sans_accents(str(col)).strip().lower())
        cible = ALIAS_COLONNES.get(cle)
        if cible and cible not in correspondance.values():
            correspondance[col] = cible
    manquantes = [c for c in COLONNES_ATTENDUES if c not in correspondance.values()]
    if manquantes:
        trouvees = ", ".join(f"`{c}`" for c in df.columns) or "(aucune)"
        raise ErreurFichier(
            "Le fichier ne contient pas toutes les colonnes attendues.\n\n"
            f"- **Colonnes manquantes :** {', '.join(f'`{c}`' for c in manquantes)}\n"
            f"- **Colonnes trouvées :** {trouvees}\n"
            f"- **Colonnes attendues :** {', '.join(f'`{c}`' for c in COLONNES_ATTENDUES)}\n\n"
            "Renommez les en-têtes de votre fichier (la casse et les accents sont ignorés), "
            "ou téléchargez le fichier de test dans la barre latérale pour voir le format attendu."
        )
    return df.rename(columns=correspondance)[COLONNES_ATTENDUES]


_FORMATS_DATE = ["%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y/%m/%d", "%d/%m/%y",
                 "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S"]


def convertir_date(v) -> tuple[pd.Timestamp | None, bool]:
    """Retourne (date, format_modifié). date=None si invalide."""
    if _est_vide(v):
        return None, False
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return pd.Timestamp(v).normalize(), False
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        if 20000 < float(v) < 80000:  # numéro de série Excel
            return (pd.Timestamp("1899-12-30") + pd.to_timedelta(float(v), unit="D")).normalize(), True
        return None, False
    s = str(v).strip()
    for fmt in _FORMATS_DATE:
        try:
            ts = pd.Timestamp(datetime.strptime(s, fmt)).normalize()
            return ts, fmt != "%Y-%m-%d"
        except ValueError:
            continue
    return None, False


_RE_NOMBRE = re.compile(r"^[+-]?\d+(\.\d+)?$")


def convertir_nombre(v) -> tuple[float | None, bool]:
    """'1 250,50 €' -> 1250.5. Retourne (valeur, format_modifié). valeur=None si illisible."""
    if _est_vide(v):
        return None, False
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(v), False
    brut = str(v)
    s = brut.strip()
    if _RE_NOMBRE.match(s):
        return float(s), s != brut
    s = (s.replace("€", "").replace("EUR", "").replace("eur", "")
          .replace(" ", "").replace(" ", "").replace(" ", "").replace("'", ""))
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")   # 1.250,50
        else:
            s = s.replace(",", "")                     # 1,250.50
    elif "," in s:
        s = s.replace(",", ".")
    if _RE_NOMBRE.match(s):
        return float(s), True
    return None, False


def _nettoyer_texte(v) -> str | None:
    if _est_vide(v):
        return None
    return re.sub(r"\s+", " ", str(v)).strip()


def _harmoniser_libelles(serie: pd.Series) -> pd.Series:
    """Regroupe les variantes ('ELECTRONIQUE', ' électronique ') sous une forme canonique ('Électronique')."""
    propres = [_nettoyer_texte(v) for v in serie]
    cles = [None if s is None else sans_accents(s).lower() for s in propres]
    variantes: dict[str, dict[str, int]] = {}
    for cle, texte in zip(cles, propres):
        if cle is not None:
            variantes.setdefault(cle, {}).setdefault(texte, 0)
            variantes[cle][texte] += 1
    canonique = {}
    for cle, compte in variantes.items():
        # préférence : variante accentuée, puis casse « naturelle » (ni tout majuscule ni tout minuscule), puis la plus fréquente
        meilleure = max(compte, key=lambda x: (x != sans_accents(x), not (x.isupper() or x.islower()), compte[x]))
        canonique[cle] = meilleure[0].upper() + meilleure[1:]
    return pd.Series([None if c is None else canonique[c] for c in cles], index=serie.index, dtype=object)


def nettoyer(nom: str, contenu: bytes) -> tuple[pd.DataFrame, RapportQualite]:
    df, rapport = _nettoyer_cache(nom, contenu)
    return df, RapportQualite(**rapport)


@st.cache_data(show_spinner=False)
def _nettoyer_cache(nom: str, contenu: bytes) -> tuple[pd.DataFrame, dict]:
    """Version mise en cache (renvoie des types simples, sérialisables par pickle)."""
    brut = harmoniser_colonnes(lire_fichier(nom, contenu))  # index d'origine conservé (n° de ligne)
    rapport = RapportQualite(lignes_importees=len(brut))
    num_ligne = lambda i: int(i) + 2  # +1 pour l'en-tête, +1 car Excel commence à 1

    # --- Étape 1 : doublons exacts -------------------------------------------------------
    cles = brut.astype(str).apply(tuple, axis=1)
    premiere_occurrence: dict = {}
    a_supprimer = []
    for i, cle in cles.items():
        if cle in premiere_occurrence:
            a_supprimer.append(i)
            rapport.noter(num_ligne(i), "(ligne entière)", "Doublon supprimé", "",
                          f"Doublon exact de la ligne {num_ligne(premiere_occurrence[cle])}")
        else:
            premiere_occurrence[cle] = i
    rapport.doublons = len(a_supprimer)
    df = brut.drop(index=a_supprimer)

    # --- Étape 2 : normalisation des formats ----------------------------------------------
    propre = pd.DataFrame(index=df.index)

    dates = []
    for i, v in df["Date"].items():
        ts, modifie = convertir_date(v)
        dates.append(ts)
        if ts is not None and modifie:
            rapport.dates_normalisees += 1
            rapport.noter(num_ligne(i), "Date", "Format de date", v, ts.strftime("%d/%m/%Y"))
    propre["Date"] = pd.to_datetime(pd.Series(dates, index=df.index, dtype=object))

    for col in ("Produit", "Categorie"):
        harmonise = _harmoniser_libelles(df[col])
        for i in df.index:
            avant, apres = df.at[i, col], harmonise.at[i]
            if apres is not None and str(avant) != apres:
                rapport.textes_normalises += 1
                rapport.noter(num_ligne(i), col, "Texte (espaces / casse)", f"«{avant}»", f"«{apres}»")
        propre[col] = harmonise

    # Catégorie manquante : la vente reste exploitable, on la classe à part
    for i in propre.index[propre["Categorie"].isna()]:
        propre.at[i, "Categorie"] = "Non classé"
        rapport.textes_normalises += 1
        rapport.noter(num_ligne(i), "Categorie", "Valeur manquante complétée", None, "Non classé")

    for col in ("Quantite", "Prix_Unitaire", "Cout_Unitaire"):
        valeurs = []
        for i, v in df[col].items():
            x, modifie = convertir_nombre(v)
            valeurs.append(np.nan if x is None else x)
            if x is not None and modifie:
                rapport.montants_normalises += 1
                rapport.noter(num_ligne(i), col, "Format numérique / devise", v,
                              fr_nombre(x, 2 if col != "Quantite" else 0))
        propre[col] = pd.Series(valeurs, index=df.index, dtype=float)

    # --- Étape 3 : lignes incomplètes ou aberrantes ---------------------------------------
    regles = [
        (propre["Date"].isna(), "Date manquante ou invalide"),
        (propre["Produit"].isna(), "Produit manquant"),
        (propre["Quantite"].isna(), "Quantité manquante ou illisible"),
        (propre["Prix_Unitaire"].isna(), "Prix unitaire manquant ou illisible"),
        (propre["Cout_Unitaire"].isna(), "Coût unitaire manquant ou illisible"),
        (propre["Quantite"] <= 0, "Quantité négative ou nulle"),
        (propre["Prix_Unitaire"] <= 0, "Prix unitaire négatif ou nul"),
        (propre["Cout_Unitaire"] < 0, "Coût unitaire négatif"),
    ]
    motifs = pd.Series("", index=propre.index)
    for masque, motif in regles:
        masque = masque.fillna(False)
        motifs[masque] = motifs[masque].map(lambda m, mo=motif: f"{m} ; {mo}" if m else mo)
    ecartees = motifs[motifs != ""]
    for i, motif in ecartees.items():
        apercu = " | ".join("∅" if _est_vide(df.at[i, c]) else str(df.at[i, c]) for c in COLONNES_ATTENDUES)
        rapport.noter(num_ligne(i), "(ligne entière)", "Ligne écartée", apercu, motif)
    rapport.lignes_ecartees = len(ecartees)

    propre = propre.drop(index=ecartees.index)
    propre["Chiffre_Affaires"] = propre["Quantite"] * propre["Prix_Unitaire"]
    propre["Cout_Total"] = propre["Quantite"] * propre["Cout_Unitaire"]
    propre["Marge_Brute"] = propre["Chiffre_Affaires"] - propre["Cout_Total"]
    propre = propre.sort_values("Date").reset_index(drop=True)
    rapport.lignes_conservees = len(propre)
    return propre, asdict(rapport)


def exporter_excel(df: pd.DataFrame, rapport: RapportQualite) -> bytes:
    tampon = io.BytesIO()
    with pd.ExcelWriter(tampon, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Ventes_propres")
        ws = writer.sheets["Ventes_propres"]
        largeurs = {"A": 12, "B": 30, "C": 16, "D": 10, "E": 14, "F": 14, "G": 18, "H": 14, "I": 14}
        for lettre, largeur in largeurs.items():
            ws.column_dimensions[lettre].width = largeur
        for ligne in ws.iter_rows(min_row=2):
            ligne[0].number_format = "DD/MM/YYYY"
            ligne[3].number_format = "0"
            for cell in ligne[4:]:
                cell.number_format = '#,##0.00 "€"'
        ws.freeze_panes = "A2"

        journal = pd.DataFrame(rapport.journal)
        if not journal.empty:
            journal.to_excel(writer, index=False, sheet_name="Journal_corrections")
            wj = writer.sheets["Journal_corrections"]
            for lettre, largeur in zip("ABCDE", (14, 16, 26, 60, 45)):
                wj.column_dimensions[lettre].width = largeur
    return tampon.getvalue()


# ---------------------------------------------------------------------------
# 3. Prévisions
# ---------------------------------------------------------------------------

# Quantiles de Student à 97,5 % (intervalle bilatéral à 95 %)
_T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
          10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
          18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000}


def quantile_student(ddl: int) -> float:
    if ddl in _T_975:
        return _T_975[ddl]
    cles = sorted(k for k in _T_975 if k <= ddl)
    return _T_975[cles[-1]] if ddl <= 60 else 1.96


@dataclass
class Prevision:
    historique: pd.Series          # CA mensuel, index = Period
    ajuste: np.ndarray             # tendance sur l'historique
    futurs: list                   # Periods des mois prévus
    tendance_futur: np.ndarray
    bas: np.ndarray
    haut: np.ndarray
    pente: float
    r2: float


def prevoir(ca_mensuel: pd.Series, horizon: int = 3) -> Prevision:
    ca_mensuel = ca_mensuel.sort_index()  # ordre chronologique strict : t = 0, 1, 2… suit le calendrier
    n = len(ca_mensuel)
    t = np.arange(n).reshape(-1, 1)
    y = ca_mensuel.to_numpy(dtype=float)
    modele = LinearRegression().fit(t, y)
    ajuste = modele.predict(t)
    t_futur = np.arange(n, n + horizon).reshape(-1, 1)
    pred = modele.predict(t_futur)

    # Intervalle de prédiction à 95 % (régression linéaire simple)
    residus = y - ajuste
    s = np.sqrt((residus ** 2).sum() / (n - 2))
    t_moy = t.mean()
    sxx = ((t - t_moy) ** 2).sum()
    marge = quantile_student(n - 2) * s * np.sqrt(1 + 1 / n + (t_futur.ravel() - t_moy) ** 2 / sxx)

    return Prevision(
        historique=ca_mensuel,
        ajuste=ajuste,
        futurs=[ca_mensuel.index[-1] + k for k in range(1, horizon + 1)],
        tendance_futur=pred,
        bas=np.maximum(pred - marge, 0),
        haut=pred + marge,
        pente=float(modele.coef_[0]),
        r2=float(modele.score(t, y)),
    )


# ---------------------------------------------------------------------------
# 4. Graphiques
# ---------------------------------------------------------------------------

def _mise_en_page(fig: go.Figure, hauteur: int = 420) -> go.Figure:
    fig.update_layout(
        height=hauteur,
        separators=", ",  # décimale = virgule, milliers = espace
        # Titre en haut du cadre, légende juste au-dessus de la zone de tracé : la marge
        # supérieure de 95 px laisse un espace dédié à chacun, sans chevauchement.
        margin=dict(t=95, b=40, l=40, r=20),
        title=dict(y=0.95, yanchor="top", x=0, xanchor="left", font=dict(size=16)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(font_size=13),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=13),
    )
    # automargin : la marge s'élargit si les libellés d'axe (montants, noms de produits) dépassent
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", zeroline=False, automargin=True)
    fig.update_xaxes(showgrid=False, automargin=True)
    return fig


def graphique_mensuel(mensuel: pd.DataFrame) -> go.Figure:
    x = [libelle_mois(p) for p in mensuel.index]
    fig = go.Figure()
    fig.add_bar(x=x, y=mensuel["Chiffre_Affaires"], name="Chiffre d'affaires", marker_color=COULEURS["ca"],
                hovertemplate="%{x}<br>CA : %{y:,.0f} €<extra></extra>")
    fig.add_scatter(x=x, y=mensuel["Marge_Brute"], name="Marge brute", mode="lines+markers",
                    line=dict(color=COULEURS["marge"], width=3), marker=dict(size=7),
                    hovertemplate="%{x}<br>Marge : %{y:,.0f} €<extra></extra>")
    fig.update_yaxes(ticksuffix=" €", tickformat=",.0f")
    fig.update_layout(title="Évolution mensuelle du chiffre d'affaires et de la marge brute", hovermode="x unified")
    return _mise_en_page(fig)


def graphique_top_produits(df: pd.DataFrame, top: int = 10) -> go.Figure:
    par_produit = (df.groupby("Produit")[["Marge_Brute", "Chiffre_Affaires"]].sum()
                   .sort_values("Marge_Brute", ascending=False).head(top).iloc[::-1])
    taux = par_produit["Marge_Brute"] / par_produit["Chiffre_Affaires"] * 100
    fig = go.Figure(go.Bar(
        x=par_produit["Marge_Brute"], y=par_produit.index, orientation="h",
        marker_color=COULEURS["marge"],
        text=[fr_euros(v) for v in par_produit["Marge_Brute"]], textposition="auto",
        customdata=np.column_stack([par_produit["Chiffre_Affaires"], taux]),
        hovertemplate="<b>%{y}</b><br>Marge : %{x:,.0f} €<br>CA : %{customdata[0]:,.0f} €"
                      "<br>Taux de marge : %{customdata[1]:.1f} %<extra></extra>",
    ))
    fig.update_xaxes(ticksuffix=" €", tickformat=",.0f")
    fig.update_layout(title=f"Top {len(par_produit)} produits par marge brute générée")
    return _mise_en_page(fig, hauteur=max(360, 42 * len(par_produit) + 80))


def graphique_categories(df: pd.DataFrame) -> go.Figure:
    par_cat = df.groupby("Categorie")["Chiffre_Affaires"].sum().sort_values(ascending=False)
    fig = go.Figure(go.Pie(
        labels=par_cat.index, values=par_cat.values, hole=0.55, sort=False, automargin=True,
        marker=dict(colors=PALETTE_CATEGORIES[: len(par_cat)], line=dict(color="white", width=2)),
        texttemplate="%{label}<br>%{percent:.1%}",
        hovertemplate="<b>%{label}</b><br>CA : %{value:,.0f} €<br>Part : %{percent:.1%}<extra></extra>",
    ))
    fig.update_layout(
        title="Répartition du chiffre d'affaires par catégorie", showlegend=False,
        annotations=[dict(text=f"<b>{fr_euros(par_cat.sum())}</b><br>CA total", showarrow=False, font_size=14)],
    )
    return _mise_en_page(fig, hauteur=420)


def graphique_prevision(p: Prevision) -> go.Figure:
    x_hist = [libelle_mois(m) for m in p.historique.index]
    x_fut = [libelle_mois(m) for m in p.futurs]
    dernier_x, dernier_y = x_hist[-1], float(p.historique.iloc[-1])

    fig = go.Figure()
    # Bande de confiance (scénarios prudent / optimiste)
    fig.add_scatter(x=[dernier_x] + x_fut, y=[dernier_y] + list(p.haut), mode="lines",
                    line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=[dernier_x] + x_fut, y=[dernier_y] + list(p.bas), mode="lines",
                    line=dict(width=0), fill="tonexty", fillcolor=COULEURS["bande"],
                    name="Intervalle de confiance 95 % (prudent ↔ optimiste)", hoverinfo="skip")
    # Tendance
    fig.add_scatter(x=x_hist + x_fut, y=list(p.ajuste) + list(p.tendance_futur), mode="lines",
                    name="Droite de tendance", line=dict(color=COULEURS["tendance"], width=2, dash="dash"),
                    hovertemplate="%{x}<br>Tendance : %{y:,.0f} €<extra></extra>")
    # Historique réel
    fig.add_scatter(x=x_hist, y=p.historique.values, mode="lines+markers", name="CA réel",
                    line=dict(color=COULEURS["ca"], width=3), marker=dict(size=7),
                    hovertemplate="%{x}<br>CA réel : %{y:,.0f} €<extra></extra>")
    # Projection
    fig.add_scatter(x=[dernier_x] + x_fut, y=[dernier_y] + list(p.tendance_futur), mode="lines+markers",
                    name="Prévision", line=dict(color=COULEURS["prevision"], width=3, dash="dot"),
                    marker=dict(size=8, symbol="diamond"),
                    customdata=np.column_stack([[dernier_y] + list(p.bas), [dernier_y] + list(p.haut)]),
                    hovertemplate="%{x}<br>Prévision : %{y:,.0f} €<br>Prudent : %{customdata[0]:,.0f} €"
                                  "<br>Optimiste : %{customdata[1]:,.0f} €<extra></extra>")
    fig.add_vline(x=len(x_hist) - 1, line=dict(color="rgba(128,128,128,0.5)", dash="dot", width=1))
    # Axe catégoriel : sans ordre explicite, Plotly classe les mois dans l'ordre où il les rencontre
    # (la bande de confiance, tracée en premier, placerait les mois prévus à gauche de l'historique).
    fig.update_xaxes(categoryorder="array", categoryarray=x_hist + x_fut)
    fig.update_yaxes(ticksuffix=" €", tickformat=",.0f", rangemode="tozero")
    fig.update_layout(title="Chiffre d'affaires mensuel : historique et projection à 3 mois")
    return _mise_en_page(fig, hauteur=460)


# ---------------------------------------------------------------------------
# 5. Interface
# ---------------------------------------------------------------------------

def barre_laterale() -> tuple[str, bytes] | None:
    with st.sidebar:
        st.header("📊 DataClean & Forecast")
        st.caption("Nettoyage automatique de fichiers de ventes, tableau de bord financier et prévisions.")

        st.subheader("1. Fichier de test")
        st.write("Pas de fichier sous la main ? Téléchargez un export de ventes brut volontairement "
                 "« sale » (doublons, dates incohérentes, montants en texte, valeurs manquantes…).")
        fichier_test = generer_fichier_test()
        st.download_button(
            "Télécharger un fichier de ventes brut de test (.xlsx)",
            data=fichier_test,
            file_name="ventes_brutes_test.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            icon="⬇️",
            width="stretch",
        )
        if st.button("Ou l'analyser directement", icon="⚡", width="stretch"):
            st.session_state["source_test"] = True

        st.divider()
        st.subheader("2. Votre fichier")
        fichier = st.file_uploader("Importer un fichier de ventes (CSV ou Excel)", type=["csv", "xlsx"],
                                   help="Colonnes attendues : " + ", ".join(COLONNES_ATTENDUES))
        st.caption("Colonnes attendues : " + ", ".join(f"`{c}`" for c in COLONNES_ATTENDUES))

    if fichier is not None:
        st.session_state["source_test"] = False
        return fichier.name, fichier.getvalue()
    if st.session_state.get("source_test"):
        return "ventes_brutes_test.xlsx", fichier_test
    return None


def ecran_accueil() -> None:
    st.title("DataClean & Forecast")
    st.markdown("#### Du fichier de ventes brut au tableau de bord financier, en quelques secondes.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**🧹 Nettoyage automatique**\n\nDoublons, dates hétérogènes, montants au format texte, "
                    "libellés incohérents, valeurs manquantes ou aberrantes.")
    with c2:
        st.markdown("**📈 Tableau de bord**\n\nChiffre d'affaires, marge brute, panier moyen, top produits "
                    "et répartition par catégorie.")
    with c3:
        st.markdown("**🔮 Prévisions à 3 mois**\n\nTendance linéaire sur l'historique mensuel avec "
                    "scénarios prudent et optimiste.")
    st.info("👈 Importez un fichier **CSV** ou **Excel** dans la barre latérale, ou utilisez le fichier de test "
            "pour découvrir l'outil.")


def section_rapport(df: pd.DataFrame, rapport: RapportQualite, nom: str) -> None:
    st.header("🧹 Rapport de qualité des données")
    st.caption(f"Fichier analysé : **{nom}** — {fr_nombre(rapport.lignes_importees)} lignes importées, "
               f"{fr_nombre(rapport.lignes_conservees)} lignes exploitables après nettoyage.")

    c1, c2, c3, c4 = st.columns(4)
    taux_conserv = rapport.lignes_conservees / rapport.lignes_importees * 100 if rapport.lignes_importees else 0
    c1.metric("Lignes conservées", fr_nombre(rapport.lignes_conservees),
              help=f"{fr_pct(taux_conserv)} des lignes importées")
    c2.metric("Doublons supprimés", fr_nombre(rapport.doublons),
              help="Lignes strictement identiques à une ligne précédente.")
    c3.metric("Lignes écartées", fr_nombre(rapport.lignes_ecartees),
              help="Lignes incomplètes (date, produit, quantité ou prix manquant/illisible) "
                   "ou aberrantes (quantité ≤ 0, prix ≤ 0, coût négatif).")
    c4.metric("Formats normalisés", fr_nombre(rapport.formats_normalises),
              help="Cellules corrigées automatiquement : dates, montants et textes.")
    st.caption(f"Détail des normalisations : **{fr_nombre(rapport.dates_normalisees)}** dates · "
               f"**{fr_nombre(rapport.montants_normalises)}** montants / quantités · "
               f"**{fr_nombre(rapport.textes_normalises)}** textes (espaces, casse, valeurs complétées).")

    col_detail, col_export = st.columns([3, 1], vertical_alignment="top")
    with col_detail:
        with st.expander("Voir le détail des anomalies corrigées"):
            journal = pd.DataFrame(rapport.journal)
            if journal.empty:
                st.success("Aucune anomalie détectée : le fichier était déjà propre.")
            else:
                types = sorted(journal["Type de correction"].unique())
                choix = st.multiselect("Filtrer par type de correction", types, default=types)
                vue = journal[journal["Type de correction"].isin(choix)].sort_values(["Ligne (fichier)", "Colonne"])
                st.dataframe(vue, hide_index=True, width="stretch", height=360)
                st.caption(f"{fr_nombre(len(vue))} correction(s) affichée(s). Le numéro de ligne correspond "
                           "à la ligne dans le fichier d'origine (en-tête = ligne 1).")
    with col_export:
        st.download_button(
            "Télécharger le fichier Excel nettoyé",
            data=exporter_excel(df, rapport),
            file_name="ventes_propres.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            icon="📥", type="primary", width="stretch",
        )
        st.caption("Inclut un onglet *Journal_corrections* listant chaque modification.")


def section_kpis(df: pd.DataFrame) -> None:
    ca = df["Chiffre_Affaires"].sum()
    marge = df["Marge_Brute"].sum()
    taux = marge / ca * 100 if ca else 0
    panier = ca / len(df) if len(df) else 0
    debut, fin = df["Date"].min(), df["Date"].max()

    st.header("💶 Tableau de bord financier")
    st.caption(f"Période couverte : du {debut:%d/%m/%Y} au {fin:%d/%m/%Y} — {fr_nombre(len(df))} ventes.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Chiffre d'affaires total", fr_euros(ca))
    c2.metric("Marge brute totale", fr_euros(marge), help="Chiffre d'affaires − coût d'achat des produits vendus.")
    c3.metric("Taux de marge moyen", fr_pct(taux), help="Marge brute totale / chiffre d'affaires total.")
    c4.metric("Panier moyen", fr_euros(panier, 2), help="Chiffre d'affaires moyen par ligne de vente.")


def mensualiser(df: pd.DataFrame) -> pd.DataFrame:
    mensuel = df.groupby(df["Date"].dt.to_period("M"))[["Chiffre_Affaires", "Marge_Brute"]].sum()
    periode = pd.period_range(mensuel.index.min(), mensuel.index.max(), freq="M")  # croissant, sans trou
    return mensuel.reindex(periode, fill_value=0.0).sort_index()


def onglet_evolution(df: pd.DataFrame, mensuel: pd.DataFrame) -> None:
    st.plotly_chart(graphique_mensuel(mensuel), width="stretch")
    g1, g2 = st.columns([3, 2])
    with g1:
        st.plotly_chart(graphique_top_produits(df), width="stretch")
    with g2:
        st.plotly_chart(graphique_categories(df), width="stretch")

    with st.expander("Voir le tableau mensuel"):
        tableau = pd.DataFrame({
            "Mois": [libelle_mois(p) for p in mensuel.index],
            "Chiffre d'affaires": [fr_euros(v) for v in mensuel["Chiffre_Affaires"]],
            "Marge brute": [fr_euros(v) for v in mensuel["Marge_Brute"]],
            "Taux de marge": [fr_pct(m / c * 100) if c else "—"
                              for c, m in zip(mensuel["Chiffre_Affaires"], mensuel["Marge_Brute"])],
        })
        st.dataframe(tableau, hide_index=True, width="stretch")


def onglet_previsions(mensuel: pd.DataFrame) -> None:
    ca = mensuel["Chiffre_Affaires"]
    if len(ca) < 4:
        st.warning(f"La prévision nécessite au moins **4 mois** d'historique ; le fichier n'en couvre que "
                   f"{len(ca)}. Importez un historique plus long pour activer cet onglet.")
        return

    p = prevoir(ca)
    st.plotly_chart(graphique_prevision(p), width="stretch")

    c1, c2, c3 = st.columns(3)
    sens = "hausse" if p.pente >= 0 else "baisse"
    c1.metric("Tendance mensuelle", f"{'+' if p.pente >= 0 else '−'}{fr_euros(abs(p.pente))}",
              help=f"Variation moyenne du CA d'un mois sur l'autre ({sens}).")
    c2.metric("CA prévu sur 3 mois", fr_euros(p.tendance_futur.sum()),
              help=f"Fourchette : {fr_euros(p.bas.sum())} à {fr_euros(p.haut.sum())}")
    c3.metric("Qualité d'ajustement (R²)", fr_nombre(p.r2, 2),
              help="Part de la variation du CA expliquée par la tendance (0 = aucune, 1 = parfaite).")

    st.subheader("Détail chiffré des prévisions")
    tableau = pd.DataFrame({
        "Mois": [libelle_mois(m) for m in p.futurs],
        "Scénario prudent": [fr_euros(v) for v in p.bas],
        "Prévision centrale": [fr_euros(v) for v in p.tendance_futur],
        "Scénario optimiste": [fr_euros(v) for v in p.haut],
    })
    total = pd.DataFrame([{
        "Mois": "Total 3 mois",
        "Scénario prudent": fr_euros(p.bas.sum()),
        "Prévision centrale": fr_euros(p.tendance_futur.sum()),
        "Scénario optimiste": fr_euros(p.haut.sum()),
    }])
    st.dataframe(pd.concat([tableau, total], ignore_index=True), hide_index=True, width="stretch")

    with st.expander("Méthode de calcul"):
        st.markdown(
            f"""
- **Modèle** : régression linéaire (`scikit-learn`) du chiffre d'affaires mensuel en fonction du temps,
  ajustée sur **{len(ca)} mois** d'historique (les mois sans vente comptent pour 0 €).
- **Prévision centrale** : prolongement de la droite de tendance sur les 3 mois suivants.
- **Scénarios prudent / optimiste** : bornes d'un intervalle de prédiction à 95 % calculé à partir de la
  dispersion des écarts entre le CA réel et la tendance (loi de Student, {len(ca) - 2} degrés de liberté).
  L'intervalle s'élargit à mesure que l'on s'éloigne de l'historique.
- **Limites** : le modèle capte une tendance de fond mais pas la saisonnalité annuelle (il faudrait au moins
  24 mois d'historique). Un R² faible signale un CA très irrégulier : les prévisions sont alors indicatives.
"""
        )


def main() -> None:
    source = barre_laterale()
    if source is None:
        ecran_accueil()
        return

    nom, contenu = source
    try:
        with st.spinner("Nettoyage des données en cours…"):
            df, rapport = nettoyer(nom, contenu)
    except ErreurFichier as err:
        st.title("DataClean & Forecast")
        st.error(f"**Impossible d'analyser le fichier « {nom} ».**\n\n{err}", icon="🚫")
        return

    if df.empty:
        st.title("DataClean & Forecast")
        st.error("Après nettoyage, **aucune ligne exploitable** ne subsiste : toutes les lignes étaient "
                 "incomplètes ou aberrantes. Vérifiez le contenu du fichier.", icon="⚠️")
        section_rapport(df, rapport, nom)
        return

    st.title("DataClean & Forecast")
    section_rapport(df, rapport, nom)
    st.divider()
    section_kpis(df)

    mensuel = mensualiser(df)
    onglet1, onglet2 = st.tabs(["📊 Évolution & Rentabilité", "🔮 Prévisions à 3 mois"])
    with onglet1:
        onglet_evolution(df, mensuel)
    with onglet2:
        onglet_previsions(mensuel)

    with st.expander("Aperçu des données nettoyées"):
        apercu = df.copy()
        apercu["Date"] = apercu["Date"].dt.strftime("%d/%m/%Y")
        for col in ("Prix_Unitaire", "Cout_Unitaire", "Chiffre_Affaires", "Cout_Total", "Marge_Brute"):
            apercu[col] = apercu[col].map(lambda v: fr_euros(v, 2))
        apercu["Quantite"] = apercu["Quantite"].map(lambda v: fr_nombre(v, 0))
        st.dataframe(apercu, hide_index=True, width="stretch", height=360)


main()
