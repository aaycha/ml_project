"""Interface web chaleureuse pour tester l'API de prédiction (Atelier 6 - Excellence)."""
import os
from datetime import datetime

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
OPTIONS = ["No", "Steady", "Up", "Down"]
LIBELLES_OPTIONS = {
    "No": "Aucun",
    "Steady": "Stable",
    "Up": "Augmenté",
    "Down": "Diminué",
    "Yes": "Oui",
}

MEDICAMENTS = [
    ("insulin", "Insuline"),
    ("metformin", "Metformine"),
    ("glimepiride", "Glimépiride"),
    ("glipizide", "Glipizide"),
    ("glyburide", "Glyburide"),
    ("pioglitazone", "Pioglitazone"),
    ("rosiglitazone", "Rosiglitazone"),
]

DEFAULTS = {
    "insulin": "Steady",
    "metformin": "No",
    "glimepiride": "No",
    "glipizide": "No",
    "glyburide": "No",
    "pioglitazone": "No",
    "rosiglitazone": "No",
    "diabetesMed": "Yes",
    "time_in_hospital": 3,
    "num_medications": 10,
    "diag_1": "250",
    "diag_2": "Unknown",
    "diag_3": "Unknown",
}

SITUATIONS = {
    "Séjour court et simple": {
        **DEFAULTS,
        "insulin": "No",
        "diabetesMed": "No",
        "time_in_hospital": 2,
        "num_medications": 5,
    },
    "Situation habituelle": dict(DEFAULTS),
    "Situation plus complexe": {
        **DEFAULTS,
        "insulin": "Up",
        "metformin": "Steady",
        "glipizide": "Steady",
        "time_in_hospital": 12,
        "num_medications": 40,
    },
}

st.set_page_config(page_title="Un regard sur votre traitement", page_icon="🤍")

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #FBF5EE 0%, #F4E8DC 100%); }
    html, body, [class*="css"] { color: #4E3B2F; }
    h1, h2, h3, h4 { font-family: Georgia, 'Times New Roman', serif; color: #5B4636; }

    [data-testid="stSidebar"] { background: #F1E4D8; border-right: 1px solid #E5D2C1; }

    div[data-testid="stForm"] {
        background: #FFFAF5;
        border: 1px solid #E8D5C4;
        border-radius: 20px;
        padding: 1.2rem 1.4rem;
    }

    .stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background: #B88B74; color: #FFFaf5; border: none;
        border-radius: 999px; padding: 0.55rem 1.6rem; font-weight: 600;
    }
    .stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        background: #A27761; color: #FFFaf5;
    }

    .stTabs [data-baseweb="tab"] { font-weight: 600; color: #8A6F5C; }
    .stTabs [aria-selected="true"] { color: #5B4636; }

    .hero {
        background: linear-gradient(120deg, #EBD5C3, #F6E9DD);
        border: 1px solid #E2CBB8;
        border-radius: 24px;
        padding: 1.8rem 2rem;
        margin-bottom: 1.4rem;
    }
    .hero h1 { margin: 0 0 0.3rem 0; font-size: 2rem; }
    .hero p { margin: 0; color: #6F5645; font-size: 1.05rem; }

    .etape {
        font-family: Georgia, 'Times New Roman', serif;
        color: #5B4636; font-size: 1.25rem; margin: 1rem 0 0.2rem 0;
    }
    .etape span {
        display: inline-block; background: #D9B8A2; color: #FFFaf5;
        border-radius: 50%; width: 1.9rem; height: 1.9rem; line-height: 1.9rem;
        text-align: center; font-size: 1rem; margin-right: 0.5rem;
    }

    .resultat {
        background: #FFFaf5; border: 1px solid #E8D5C4;
        border-left: 8px solid #C79A82; border-radius: 20px;
        padding: 1.4rem 1.6rem; margin: 1.2rem 0 1rem 0;
    }
    .resultat h2 { margin: 0 0 0.4rem 0; font-size: 1.5rem; }
    .resultat p { margin: 0.3rem 0; font-size: 1.05rem; }

    .barre-titre { display: flex; justify-content: space-between; margin-top: 0.8rem; }
    .barre-fond { background: #EFE0D3; border-radius: 999px; height: 16px; overflow: hidden; }
    .barre-ch { background: #C79A82; height: 16px; border-radius: 999px; }
    .barre-no { background: #A8A07F; height: 16px; border-radius: 999px; }

    .note {
        background: #F6EBDF; border-radius: 14px; padding: 0.9rem 1.1rem;
        color: #7A6150; font-size: 0.95rem; margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# État de la session
# --------------------------------------------------------------------------
for cle, valeur in DEFAULTS.items():
    st.session_state.setdefault(cle, valeur)
st.session_state.setdefault("prenom", "")
st.session_state.setdefault("historique", [])
st.session_state.setdefault("dernier_resultat", None)


def libelle(valeur):
    """Traduit une valeur technique en mot simple."""
    return LIBELLES_OPTIONS.get(valeur, valeur)


def appliquer_situation(nom):
    """Charge une situation type dans le formulaire."""
    st.session_state.update(SITUATIONS[nom])


def api_disponible():
    """Vérifie que l'API répond."""
    try:
        return requests.get(f"{API_URL}/", timeout=2).status_code == 200
    except requests.RequestException:
        return False


# --------------------------------------------------------------------------
# Barre latérale
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("🤍 Bienvenue")
    st.text_input(
        "Votre prénom (facultatif)",
        key="prenom",
        help="Il sert uniquement à vous saluer. Il n'est ni envoyé ni enregistré.",
    )

    st.divider()
    st.subheader("Besoin d'un exemple ?")
    st.caption("Un clic remplit le formulaire pour vous.")
    for nom in SITUATIONS:
        st.button(nom, on_click=appliquer_situation, args=(nom,), key=f"sit_{nom}")

    st.divider()
    if api_disponible():
        st.success("Le service de prédiction est prêt.")
    else:
        st.error("Le service de prédiction ne répond pas pour le moment.")

# --------------------------------------------------------------------------
# En-tête
# --------------------------------------------------------------------------
prenom = st.session_state["prenom"].strip()
salutation = f"Bonjour {prenom}" if prenom else "Bonjour"

st.markdown(
    f"""
    <div class="hero">
        <h1>{salutation} 🤍</h1>
        <p>Quelques questions simples, puis une estimation claire de l'évolution
        possible du traitement. Prenez votre temps, il n'y a pas de mauvaise réponse.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

onglet_pred, onglet_histo, onglet_info = st.tabs(
    ["🌿 Mon estimation", "🕘 Mes essais", "ℹ️ Comment ça marche"]
)

# --------------------------------------------------------------------------
# Onglet Estimation
# --------------------------------------------------------------------------
with onglet_pred:
    with st.form("formulaire_patient"):
        st.markdown(
            '<div class="etape"><span>1</span>Les traitements en cours</div>',
            unsafe_allow_html=True,
        )
        st.caption("Pour chaque médicament : est-il pris, stable, augmenté ou diminué ?")
        colonnes = st.columns(4)
        for i, (cle, nom) in enumerate(MEDICAMENTS):
            with colonnes[i % 4]:
                st.selectbox(nom, OPTIONS, key=cle, format_func=libelle)
        with colonnes[3]:
            st.selectbox(
                "Traitement antidiabétique",
                ["Yes", "No"],
                key="diabetesMed",
                format_func=libelle,
                help="La personne suit-elle un traitement contre le diabète ?",
            )

        st.markdown(
            '<div class="etape"><span>2</span>Le séjour à l\'hôpital</div>',
            unsafe_allow_html=True,
        )
        col_a, col_b = st.columns(2)
        with col_a:
            st.slider(
                "Nombre de jours passés à l'hôpital",
                1,
                14,
                key="time_in_hospital",
            )
        with col_b:
            st.slider(
                "Nombre de médicaments différents",
                1,
                80,
                key="num_medications",
            )

        st.markdown(
            '<div class="etape"><span>3</span>Les diagnostics</div>',
            unsafe_allow_html=True,
        )
        st.caption("Laissez les valeurs proposées si vous ne les connaissez pas.")
        col_d1, col_d2, col_d3 = st.columns(3)
        with col_d1:
            st.text_input("Diagnostic principal", key="diag_1")
        with col_d2:
            st.text_input("Diagnostic secondaire", key="diag_2")
        with col_d3:
            st.text_input("Autre diagnostic", key="diag_3")

        envoye = st.form_submit_button("Voir l'estimation")

    if envoye:
        donnees = {
            "diabetesMed": st.session_state["diabetesMed"],
            "diag_1": st.session_state["diag_1"],
            "diag_2": st.session_state["diag_2"],
            "diag_3": st.session_state["diag_3"],
            "glimepiride": st.session_state["glimepiride"],
            "glipizide": st.session_state["glipizide"],
            "glyburide": st.session_state["glyburide"],
            "insulin": st.session_state["insulin"],
            "metformin": st.session_state["metformin"],
            "num_medications": st.session_state["num_medications"],
            "pioglitazone": st.session_state["pioglitazone"],
            "rosiglitazone": st.session_state["rosiglitazone"],
            "time_in_hospital": st.session_state["time_in_hospital"],
        }
        try:
            with st.spinner("Un instant, le modèle réfléchit..."):
                reponse = requests.post(f"{API_URL}/predict", json=donnees, timeout=10)
                reponse.raise_for_status()
            resultat = reponse.json()
            st.session_state["dernier_resultat"] = resultat
            st.session_state["historique"].append(
                {
                    "Heure": datetime.now().strftime("%H:%M:%S"),
                    "Insuline": libelle(donnees["insulin"]),
                    "Médicaments": donnees["num_medications"],
                    "Jours": donnees["time_in_hospital"],
                    "Estimation": (
                        "Changement probable"
                        if resultat["label"] == "Ch"
                        else "Traitement stable"
                    ),
                    "Changement (%)": round(resultat["probabilites"]["Ch"] * 100, 1),
                    "Stable (%)": round(resultat["probabilites"]["No"] * 100, 1),
                }
            )
        except requests.RequestException:
            st.session_state["dernier_resultat"] = None
            st.error(
                "Le service de prédiction ne répond pas pour le moment. "
                "Réessayez dans quelques instants."
            )

    resultat = st.session_state["dernier_resultat"]
    if resultat:
        p_ch = resultat["probabilites"]["Ch"]
        p_no = resultat["probabilites"]["No"]
        pct_ch = round(p_ch * 100)
        pct_no = round(p_no * 100)

        if resultat["label"] == "Ch":
            titre = "Un ajustement du traitement semble plutôt probable"
            phrase = (
                f"Selon le modèle, il y a environ <b>{pct_ch} %</b> de chances "
                "que le traitement soit modifié pendant le séjour."
            )
        else:
            titre = "Le traitement semble plutôt devoir rester le même"
            phrase = (
                f"Selon le modèle, il y a environ <b>{pct_no} %</b> de chances "
                "que le traitement reste inchangé pendant le séjour."
            )

        nuance = ""
        if max(p_ch, p_no) < 0.6:
            nuance = (
                "<p>Le modèle hésite ici : les deux issues sont proches. "
                "Il vaut mieux lire ce résultat avec beaucoup de prudence.</p>"
            )

        st.markdown(
            f"""
            <div class="resultat">
                <h2>{titre}</h2>
                <p>{phrase}</p>
                {nuance}
                <div class="barre-titre"><span>Changement de traitement</span>
                    <b>{pct_ch} %</b></div>
                <div class="barre-fond"><div class="barre-ch"
                    style="width:{pct_ch}%"></div></div>
                <div class="barre-titre"><span>Traitement inchangé</span>
                    <b>{pct_no} %</b></div>
                <div class="barre-fond"><div class="barre-no"
                    style="width:{pct_no}%"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="note">
                🤍 Cet outil est un exercice pédagogique. Il donne une estimation
                statistique, pas un avis médical : seule une équipe soignante peut
                décider d'un traitement.
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Voir la réponse technique de l'API"):
            st.json(resultat)

# --------------------------------------------------------------------------
# Onglet Historique
# --------------------------------------------------------------------------
with onglet_histo:
    historique = st.session_state["historique"]
    if not historique:
        st.info("Vous n'avez pas encore fait d'estimation. Elles s'afficheront ici.")
    else:
        st.caption(
            "Vos essais de cette session. Ils restent sur cet écran et disparaissent "
            "quand vous fermez la page."
        )
        tableau = pd.DataFrame(historique)
        st.dataframe(tableau, hide_index=True)
        col_h1, col_h2 = st.columns(2)
        with col_h1:
            st.download_button(
                "Télécharger en CSV",
                tableau.to_csv(index=False).encode("utf-8"),
                file_name="mes_estimations.csv",
                mime="text/csv",
            )
        with col_h2:
            if st.button("Effacer mes essais"):
                st.session_state["historique"] = []
                st.session_state["dernier_resultat"] = None
                st.rerun()

# --------------------------------------------------------------------------
# Onglet À propos
# --------------------------------------------------------------------------
with onglet_info:
    st.subheader("Comment ça marche, en trois phrases")
    st.markdown(
        """
        1. Vous décrivez la situation : traitements, durée du séjour, diagnostics.
        2. Un modèle d'apprentissage automatique, entraîné sur des milliers de dossiers
           anonymisés, compare cette situation à celles qu'il a déjà vues.
        3. Il en déduit la probabilité que le traitement soit modifié ou non.
        """
    )
    st.subheader("Sous le capot")
    st.markdown(
        """
        - **Interface** : Streamlit (cette page)
        - **API** : FastAPI, route `POST /predict`
        - **Modèle** : AdaBoost (scikit-learn)
        - **Suivi des expériences** : MLflow
        - **Automatisation** : Prefect
        - **Livraison** : images Docker publiées sur Docker Hub
        """
    )
