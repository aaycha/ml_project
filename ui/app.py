"""Interface web pour tester l'API de prédiction (Atelier 6 - Excellence)."""
import os
from datetime import datetime

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
OPTIONS = ["No", "Steady", "Up", "Down"]

MEDICAMENTS = [
    ("insulin", "Insuline"),
    ("metformin", "Metformine"),
    ("glimepiride", "Glimepiride"),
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

PRESETS = {
    "Cas simple": {
        **DEFAULTS,
        "insulin": "No",
        "diabetesMed": "No",
        "time_in_hospital": 2,
        "num_medications": 5,
    },
    "Cas standard": dict(DEFAULTS),
    "Cas complexe": {
        **DEFAULTS,
        "insulin": "Up",
        "metformin": "Steady",
        "glipizide": "Steady",
        "time_in_hospital": 12,
        "num_medications": 40,
    },
}

RESULTATS = {
    "Ch": {
        "titre": "Changement de traitement probable",
        "couleur": "#e8590c",
        "fond": "#fff4e6",
    },
    "No": {
        "titre": "Pas de changement de traitement probable",
        "couleur": "#2b8a3e",
        "fond": "#ebfbee",
    },
}

st.set_page_config(
    page_title="Prédiction diabète",
    page_icon="🩺",
    layout="wide",
)

st.markdown(
    """
    <style>
    .entete {
        background: linear-gradient(90deg, #1c7ed6, #5f3dc4);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .entete h1 { margin: 0; font-size: 1.9rem; color: white; }
    .entete p { margin: 0.3rem 0 0 0; opacity: 0.9; }
    .carte {
        padding: 1.2rem 1.5rem;
        border-radius: 14px;
        border-left: 8px solid;
        margin: 0.8rem 0 1rem 0;
    }
    .carte h2 { margin: 0; font-size: 1.5rem; }
    .carte p { margin: 0.3rem 0 0 0; color: #495057; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# État de la session
# --------------------------------------------------------------------------
for cle, valeur in DEFAULTS.items():
    st.session_state.setdefault(cle, valeur)
st.session_state.setdefault("historique", [])
st.session_state.setdefault("dernier_resultat", None)


def appliquer_exemple(nom):
    """Charge un cas d'exemple dans les champs du formulaire."""
    st.session_state.update(PRESETS[nom])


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
    st.header("⚙️ Paramètres")
    if api_disponible():
        st.success("API connectée")
    else:
        st.error("API injoignable")
    st.caption(f"Adresse : {API_URL}")

    st.divider()
    st.subheader("Cas d'exemple")
    for nom in PRESETS:
        st.button(nom, on_click=appliquer_exemple, args=(nom,), key=f"preset_{nom}")

    st.divider()
    st.caption(
        "Application pédagogique. Les résultats ne constituent pas "
        "un avis médical."
    )

# --------------------------------------------------------------------------
# En-tête
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="entete">
        <h1>🩺 Prédiction du changement de traitement</h1>
        <p>Modèle AdaBoost servi par une API FastAPI, suivi avec MLflow</p>
    </div>
    """,
    unsafe_allow_html=True,
)

onglet_pred, onglet_histo, onglet_info = st.tabs(
    ["🔮 Prédiction", "🕘 Historique", "ℹ️ À propos"]
)

# --------------------------------------------------------------------------
# Onglet Prédiction
# --------------------------------------------------------------------------
with onglet_pred:
    with st.form("formulaire_patient"):
        st.subheader("💊 Traitements")
        colonnes = st.columns(4)
        for i, (cle, libelle) in enumerate(MEDICAMENTS):
            with colonnes[i % 4]:
                st.selectbox(libelle, OPTIONS, key=cle)
        with colonnes[3]:
            st.selectbox("Traitement antidiabétique", ["Yes", "No"], key="diabetesMed")

        st.subheader("🏥 Séjour")
        col_a, col_b = st.columns(2)
        with col_a:
            st.slider("Jours à l'hôpital", 1, 14, key="time_in_hospital")
        with col_b:
            st.slider("Nombre de médicaments", 1, 80, key="num_medications")

        st.subheader("🧾 Diagnostics")
        col_d1, col_d2, col_d3 = st.columns(3)
        with col_d1:
            st.text_input("Diagnostic 1", key="diag_1")
        with col_d2:
            st.text_input("Diagnostic 2", key="diag_2")
        with col_d3:
            st.text_input("Diagnostic 3", key="diag_3")

        envoye = st.form_submit_button("Prédire", type="primary")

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
            with st.spinner("Appel de l'API..."):
                reponse = requests.post(f"{API_URL}/predict", json=donnees, timeout=10)
                reponse.raise_for_status()
            resultat = reponse.json()
            st.session_state["dernier_resultat"] = resultat
            st.session_state["historique"].append(
                {
                    "Heure": datetime.now().strftime("%H:%M:%S"),
                    "Insuline": donnees["insulin"],
                    "Médicaments": donnees["num_medications"],
                    "Jours": donnees["time_in_hospital"],
                    "Résultat": resultat["label"],
                    "P(Ch) %": round(resultat["probabilites"]["Ch"] * 100, 1),
                    "P(No) %": round(resultat["probabilites"]["No"] * 100, 1),
                }
            )
        except requests.RequestException as exc:
            st.session_state["dernier_resultat"] = None
            st.error(f"Erreur d'appel à l'API : {exc}")

    resultat = st.session_state["dernier_resultat"]
    if resultat:
        style = RESULTATS[resultat["label"]]
        st.markdown(
            f"""
            <div class="carte" style="background:{style['fond']};
                 border-color:{style['couleur']};">
                <h2 style="color:{style['couleur']};">{style['titre']}</h2>
                <p>Classe prédite : <b>{resultat['label']}</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        p_ch = resultat["probabilites"]["Ch"]
        p_no = resultat["probabilites"]["No"]
        m1, m2 = st.columns(2)
        m1.metric("Changement (Ch)", f"{p_ch * 100:.1f} %")
        m2.metric("Pas de changement (No)", f"{p_no * 100:.1f} %")
        st.progress(p_ch, text="Probabilité de changement de traitement")
        st.bar_chart(pd.Series(resultat["probabilites"]))
        with st.expander("Réponse brute de l'API"):
            st.json(resultat)

# --------------------------------------------------------------------------
# Onglet Historique
# --------------------------------------------------------------------------
with onglet_histo:
    historique = st.session_state["historique"]
    if not historique:
        st.info("Aucune prédiction pour le moment.")
    else:
        tableau = pd.DataFrame(historique)
        st.dataframe(tableau, hide_index=True)
        col_h1, col_h2 = st.columns(2)
        with col_h1:
            st.download_button(
                "Télécharger en CSV",
                tableau.to_csv(index=False).encode("utf-8"),
                file_name="historique_predictions.csv",
                mime="text/csv",
            )
        with col_h2:
            if st.button("Effacer l'historique"):
                st.session_state["historique"] = []
                st.session_state["dernier_resultat"] = None
                st.rerun()

# --------------------------------------------------------------------------
# Onglet À propos
# --------------------------------------------------------------------------
with onglet_info:
    st.subheader("Architecture")
    st.markdown(
        """
        - **Interface** : Streamlit (ce site, port 8501)
        - **API** : FastAPI, route `POST /predict` (port 8000, documentation `/docs`)
        - **Modèle** : AdaBoost scikit-learn, chargé depuis le disque
        - **Suivi** : MLflow (paramètres, métriques, modèles)
        - **Automatisation** : Prefect (flows `train`, `evaluate`, `cd`...)
        - **Déploiement** : images Docker publiées sur Docker Hub
        """
    )
    st.subheader("Classes prédites")
    st.markdown(
        """
        - **Ch** : le traitement est modifié pendant le séjour
        - **No** : le traitement reste inchangé
        """
    )
