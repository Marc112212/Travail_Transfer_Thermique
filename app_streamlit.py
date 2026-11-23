"""Interface Streamlit pour la simulation - hors sol avec traçage.

Application prévue pour une exécution locale, par une personne à la fois.
"""
from __future__ import annotations

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import simulation_hors_sol_tracage as cas3
import Simul_sol_tracage as cas1
import Simul_sol_no_trac as cas2

with st.sidebar:
    choix_modele = st.selectbox(
        "Configuration",
        ["Sol — Préchauffage à l'entrée", "Sol — Traçage", "Hors sol — Traçage"],
    )

if choix_modele == "Sol — Préchauffage à l'entrée":
    modele = cas2
elif choix_modele == "Sol — Traçage":
    modele = cas1
else:
    modele = cas3


st.set_page_config(
    page_title="GMC-3005 | Traçage thermique",
    page_icon="🌡️",
    layout="wide",
)

st.title("🌡️ Chauffage d'une conduite hors sol")
st.markdown("**GMC-3005 — Configuration 3 : conduite isolée avec traçage thermique**")
st.info(
    "Modèle thermique quasi stationnaire, eau en écoulement. "
    "Les valeurs proposées pour l'isolation, le climat et la température de l'eau "
    "sont illustratives : elles doivent être justifiées avant d'utiliser les résultats dans le TP."
)

with st.sidebar:
    st.header("1. Météorologie")
    fichier_meteo = st.file_uploader(
        "Importer un CSV de météo horaire (facultatif)",
        type=["csv"],
        help=("Colonnes exigées : date_heure, temperature_C, vent_m_s. "
              "Facultative : temperature_eau_entree_C."),
    )
    if fichier_meteo is None:
        st.warning("Aucun CSV : météo synthétique de test (8 760 heures).")
    else:
        st.success(f"Fichier choisi : {fichier_meteo.name}")

    st.header("2. Paramètres")
    with st.form("parametres_simulation"):
        st.markdown("**Conduite**")
        longueur = st.number_input("Longueur (m)", min_value=1.0,
                                    value=5300.0, step=100.0)
        diametre = st.number_input("Diamètre intérieur supposé (mm)",
                                    min_value=10.0, value=150.0, step=10.0)
        debit = st.number_input("Débit (m³/jour)",
                                min_value=1.0, value=950.0, step=50.0)
        ep_paroi = st.number_input("Épaisseur de paroi (mm)",
                                   min_value=0.1, value=10.0, step=1.0)
        k_paroi = st.number_input("Conductivité paroi (W/m·K)",
                                  min_value=0.001, value=0.40, step=0.05,
                                  format="%.3f")
        
        st.markdown("**Isolation et convection**")
        ep_isolant = st.number_input("Épaisseur isolant (mm)",
                                     min_value=1.0, value=50.0, step=5.0)
        k_isolant = st.number_input("Conductivité isolant (W/m·K)",
                                    min_value=0.001, value=0.035, step=0.005,
                                    format="%.3f")
        
        st.markdown("**Paramètres du sol (enfouissement)**")
        profondeur_sol = st.number_input("Profondeur d'enfouissement (m)",
                                          min_value=0.2, value=1.0, step=0.1)
        k_sol = st.number_input("Conductivité du sol (W/m·K)",
                                 min_value=0.05, value=1.0, step=0.1, format="%.2f")
        t_sol_defaut = st.number_input("Température du sol par défaut (°C)",
                                        min_value=-40.0, max_value=20.0, value=-20.0, step=1.0)
        
        st.markdown("**Paramètres du sol et préchauffage à l'entrée**")
        puissance_prechauffage_max = st.number_input(
            "Puissance max. du préchauffeur à l'entrée (kW)",
            min_value=0.0, value=500.0, step=25.0
        )

        st.caption("hᵢ sera calculé automatiquement avec Re, Pr et Nu selon la température locale de l’eau.")
        mode_props = st.selectbox(
            "Source des propriétés de l'eau",
            options=["table", "coolprop"] if modele.COOLPROP_DISPONIBLE else ["table"],
            format_func=lambda x: "Interpolation d'une table (sans ajout)" if x == "table" else "CoolProp (haute précision)",
            help="La table est valable pour l'eau liquide entre 0 et 90 °C. CoolProp est facultatif."
        )
        nb_segments = st.number_input("Segments de calcul", min_value=10, max_value=250, value=80, step=10)
        st.caption("En mode CoolProp, les propriétés sont évaluées à 2 bar absolus (hypothèse à confirmer).")
        st.markdown("**Eau et traçage**")
        t_entree = st.number_input("Eau à l'entrée (°C), si absente du CSV",
                                    min_value=0.0, max_value=40.0,
                                    value=4.0, step=0.5)
        t_securite = st.number_input("Température minimale admissible (°C)",
                                     min_value=0.0, max_value=20.0,
                                     value=2.0, step=0.5)
        puissance_cable = st.number_input("Puissance maximale du câble (W/m)",
                                          min_value=0.0, value=30.0, step=5.0)
        st.markdown("**Scénario extrême de dimensionnement**")
        t_extreme = st.number_input("Air, scénario extrême (°C)",
                                    min_value=-80.0, max_value=20.0,
                                    value=-50.0, step=1.0)
        vent_extreme = st.number_input("Vent, scénario extrême (m/s)",
                                       min_value=0.0, max_value=60.0,
                                       value=15.0, step=1.0)
        t_eau_extreme = st.number_input("Eau à l'entrée, scénario extrême (°C)",
                                       min_value=0.0, max_value=30.0,
                                       value=4.0, step=0.5,
                                       help="Valeur choisie séparément des données horaires.")
        lancer = st.form_submit_button("▶ Lancer la simulation", use_container_width=True)

# Cette interface est pour l'exécution LOCALE par un seul utilisateur. Faites attention.
config = {
    "LONGUEUR_M": longueur,
    "DIAMETRE_INTERIEUR_M": diametre / 1000.0,
    "DEBIT_M3_JOUR": debit,

    "EPAISSEUR_PAROI_M": ep_paroi / 1000.0,
    "K_PAROI_W_MK": k_paroi,

    "EPAISSEUR_ISOLANT_M": ep_isolant / 1000.0,
    "K_ISOLANT_W_MK": k_isolant,

    "PROFONDEUR_SOL_M": profondeur_sol,
    "K_SOL_W_MK": k_sol,
    "T_SOL_DEFAUT_C": t_sol_defaut,

    "MODE_PROPRIETES_EAU": mode_props,
    "N_SEGMENTS": int(nb_segments),
    "T_ENTREE_EAU_C": t_entree,
    "T_SECURITE_C": t_securite,

    "PUISSANCE_CABLE_MAX_W_M": puissance_cable,
    "PUISSANCE_PRECHAUFFAGE_MAX_KW": puissance_prechauffage_max,

    "T_AIR_DIMENSIONNEMENT_C": t_extreme,
    "VENT_DIMENSIONNEMENT_M_S": vent_extreme,

    
}

if lancer:
    if t_entree < t_securite and fichier_meteo is None and choix_modele != "Sol — Préchauffage à l'entrée":
        st.error("L'eau à l'entrée est plus froide que le seuil de sécurité : "
                 "un préchauffage à la station serait nécessaire.")
    elif t_eau_extreme < t_securite and choix_modele != "Sol — Préchauffage à l'entrée":
        st.error("Dans le scénario extrême, l'eau à l'entrée est sous le "
                 "seuil de sécurité. Le modèle actuel ne simule pas le préchauffage.")
    else:
        try:
            for nom, valeur in config.items():
                setattr(modele, nom, valeur)
            donnees = (modele.meteo_de_demonstration() if fichier_meteo is None
                       else modele.charger_meteo(fichier_meteo))
            if hasattr(modele, "T_SOL_DEFAUT_C"):
                donnees = donnees.copy()
                donnees["temperature_sol_C"] = float(t_sol_defaut)
            sorties = modele.simuler(donnees)
            extreme = pd.DataFrame({
                "date_heure": [pd.Timestamp("2025-01-01 00:00:00")],
                "temperature_C": [t_extreme],
                "temperature_sol_C": [t_sol_defaut],
                "vent_m_s": [vent_extreme],
                "temperature_eau_entree_C": [t_eau_extreme],
            })
            calcul_extreme = modele.simuler(extreme)
            puissance_extreme_kw = (
                float(calcul_extreme["tracage_requis_W_m"].iloc[0]) * longueur / 1000.0
            )
            st.session_state["derniere_simulation"] = {
                "sorties": sorties,
                "demo": fichier_meteo is None,
                "config": config.copy(),
                "puissance_extreme_kw": puissance_extreme_kw,
                "t_extreme": t_extreme,
                "vent_extreme": vent_extreme,
                "t_eau_extreme": t_eau_extreme,
            }
        except (ValueError, KeyError, RuntimeError, OverflowError) as exc:
            st.error(f"Simulation impossible : {exc}")

if "derniere_simulation" not in st.session_state:
    st.markdown("### Comment commencer")
    st.write("1. Modifie les paramètres dans le panneau de gauche, au besoin.")
    st.write("2. Importe éventuellement un fichier météo CSV contenant les données horaires.")
    st.write("3. Clique sur **Lancer la simulation** pour afficher les résultats.")
    st.code(
        "date_heure,temperature_C,vent_m_s,temperature_eau_entree_C\n"
        "2025-01-01 00:00,-28.4,5.2,4.0\n"
        "2025-01-01 01:00,-29.0,5.4,4.0",
        language="csv",
    )
    st.stop()

sim = st.session_state["derniere_simulation"]
resultat = sim["sorties"]
cfg = sim["config"]
heures = len(resultat)
energie_kwh = float(resultat["puissance_tracage_kW"].sum())
puissance_max_kw = float(resultat["puissance_tracage_kW"].max())
puissance_requise_max_kw = (float(resultat["tracage_requis_W_m"].max())
                             * cfg["LONGUEUR_M"] / 1000.0)
nb_non_protege = int((~resultat["conduite_protegee"]).sum())
nb_depassements = int((~resultat["capacite_suffisante"]).sum())
if choix_modele == "Sol — Préchauffage à l'entrée":
    puissance_installee_kw = cfg["PUISSANCE_PRECHAUFFAGE_MAX_KW"]
else:
    puissance_installee_kw = cfg["PUISSANCE_CABLE_MAX_W_M"] * cfg["LONGUEUR_M"] / 1000.0
diesel_equiv_l = (energie_kwh /
                  (modele.RENDEMENT_GENERATRICE * modele.PCI_DIESEL_KWH_L))

st.markdown("### Résultats de la dernière simulation")
if sim["demo"]:
    st.warning("Météo SYNTHÉTIQUE : résultats de démonstration seulement. "
               "Ne pas les citer comme résultats réels pour Puvirnituq.")
else:
    st.caption("Résultats calculés à partir du CSV fourni. "
               "La qualité dépend des données et des hypothèses choisies.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Puissance max. appelée", f"{puissance_max_kw:,.1f} kW")
c2.metric("Énergie sur la période", f"{energie_kwh:,.0f} kWh")
c3.metric("Puissance installée", f"{puissance_installee_kw:,.1f} kW")
c4.metric("Heures sous le seuil", str(nb_non_protege))

c5, c6, c7, c8 = st.columns(4)
c5.metric("Puissance requise, cas extrême", f"{sim['puissance_extreme_kw']:,.1f} kW")
c6.metric("Puissance requise max. CSV", f"{puissance_requise_max_kw:,.1f} kW")
c7.metric("Heures de capacité insuffisante", str(nb_depassements))
c8.metric("Diesel équivalent sur la période", f"{diesel_equiv_l:,.0f} L")

st.caption(
    f"Période : {resultat['date_heure'].iloc[0]} au "
    f"{resultat['date_heure'].iloc[-1]} ({heures:,} heures). "
    "Le diesel équivalent est celui de la production électrique en centrale, "
    "pas une consommation directe du câble."
)
if heures not in (8760, 8784):
    st.warning("Le fichier ne couvre pas une année complète : l'énergie affichée "
               "correspond uniquement aux heures fournies.")
if bool(resultat['gel_possible'].any()):
    st.error("ATTENTION : le modèle calcule une température sous 0 °C. Le gel réel ne peut pas être simulé avec ce modèle d'eau liquide (pas de chaleur latente).")
st.info(f"Pour la dernière simulation : hᵢ moyen varie de {resultat['h_interieur_moy_W_m2K'].min():.0f} à {resultat['h_interieur_moy_W_m2K'].max():.0f} W/(m²·K). "
        f"Re moyen varie de {resultat['Re_moy'].min():,.0f} à {resultat['Re_moy'].max():,.0f}.")
if resultat['Re_moy'].min() < 4000:
    st.warning("Au moins un cas quitte le domaine turbulent : hᵢ devient approximatif.")
if nb_depassements:
    st.error("La puissance maximale de câble choisie est insuffisante pendant "
             f"{nb_depassements} heures. Ajuste la capacité ou l'isolation.")
else:
    st.success("La capacité du câble suffit pour toutes les heures simulées.")
if sim["puissance_extreme_kw"] > puissance_installee_kw + 1e-8:
    st.warning("Le scénario extrême de dimensionnement exige davantage "
               "que la puissance totale installée : vérifier le dimensionnement.")

onglet_graphiques, onglet_profil, onglet_proprietes, onglet_tableau, onglet_hypotheses = st.tabs([
    "📈 Graphiques annuels", "🌡️ Profil dans la conduite", "💧 Propriétés de l'eau",
    "📋 Tableau et exports", "🔎 Hypothèses"
])

with onglet_graphiques:
    fig, axs = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    dates = resultat["date_heure"]
    axs[0].plot(dates, resultat["temperature_C"], linewidth=0.7, label="Air extérieur")
    axs[0].plot(dates, resultat["T_sortie_C"], linewidth=0.8, label="Eau à la sortie")
    axs[0].axhline(cfg["T_SECURITE_C"], linestyle="--", color="tab:red",
                    label="Seuil de sécurité")
    axs[0].set_ylabel("Température (°C)")
    axs[0].legend(loc="best")
    axs[0].grid(alpha=0.25)
    axs[1].plot(dates, resultat["puissance_tracage_kW"], linewidth=0.7)
    axs[1].set_ylabel("Traçage (kW)")
    axs[1].set_xlabel("Date")
    axs[1].grid(alpha=0.25)
    fig.tight_layout()
    buffer_png = BytesIO()
    fig.savefig(buffer_png, format="png", dpi=170, bbox_inches="tight")
    st.pyplot(fig)
    plt.close(fig)
    st.download_button("⬇ Télécharger le graphique PNG",
                       buffer_png.getvalue(), file_name="resultats_tracage_interface.png",
                       mime="image/png")

with onglet_profil:
    # Sélection de la date et de l'heure à partir des données simulées.
    horodatages = pd.to_datetime(resultat["date_heure"])
    jour_choisi = st.date_input(
        "Choisir une date",
        value=horodatages.iloc[0].date(),
        min_value=horodatages.min().date(),
        max_value=horodatages.max().date(),
    )
    indices_du_jour = np.flatnonzero(
        (horodatages.dt.date == jour_choisi).to_numpy()
    ).tolist()
    if not indices_du_jour:
        st.warning("Aucune donnée pour cette date. Choisis un jour présent dans le fichier météo.")
    else:
        ligne = st.selectbox(
            "Choisir une heure",
            options=indices_du_jour,
            format_func=lambda idx: horodatages.iloc[idx].strftime("%H:%M"),
        )
        r = resultat.iloc[ligne]
        # Restituer la configuration utilisée lors de la dernière simulation.
        for nom, valeur in cfg.items():
            setattr(modele, nom, valeur)
        x, profil = modele.profil_pour_heure(r)
        fig_p, ax = plt.subplots(figsize=(10, 4))
        ax.plot(x / 1000.0, profil, linewidth=2.0, label="Température de l'eau")
        ax.axhline(cfg["T_SECURITE_C"], linestyle="--", color="tab:red",
                   label="Seuil de sécurité")
        ax.set(xlabel="Distance depuis la station (km)",
               ylabel="Température de l'eau (°C)",
               title=f"Profil à {r['date_heure']}")
        ax.grid(alpha=0.25)
        ax.legend()
        fig_p.tight_layout()
        st.pyplot(fig_p)
        plt.close(fig_p)
        st.write(f"À cette heure : **{float(r['puissance_tracage_kW']):.2f} kW** de "
                 f"traçage, température de sortie **{float(r['T_sortie_C']):.2f} °C**.")

with onglet_proprietes:
    st.markdown("**Évolution des propriétés et de la convection interne**")
    st.caption("Les valeurs horaires sont des moyennes spatiales sur les segments de conduite, sauf rho et cp qui sont données à l'entrée.")
    fig_w, axs_w = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axs_w[0].plot(resultat["date_heure"], resultat["h_interieur_moy_W_m2K"])
    axs_w[0].set_ylabel("hᵢ moyen (W/m²·K)")
    axs_w[0].grid(alpha=0.25)
    axs_w[1].plot(resultat["date_heure"], resultat["Re_moy"], label="Re moyen")
    axs_w[1].set_ylabel("Reynolds moyen (-)")
    axs_w[1].set_xlabel("Date")
    axs_w[1].grid(alpha=0.25)
    fig_w.tight_layout()
    st.pyplot(fig_w)
    plt.close(fig_w)
    st.markdown("**Exemples de propriétés en fonction de T**")
    t_tests = np.array([0., 4., 10., 20., 30., 40.])
    rho, cp, mu, kw = modele.proprietes_eau(t_tests, cfg["MODE_PROPRIETES_EAU"], modele.PRESSION_EAU_PA)
    st.dataframe(pd.DataFrame({"T (°C)": t_tests, "rho (kg/m³)": rho,
                                "cp (J/kg·K)": cp, "mu (Pa·s)": mu,
                                "k (W/m·K)": kw, "Pr (-)": mu*cp/kw}),
                 hide_index=True, use_container_width=True)

with onglet_tableau:
    st.dataframe(resultat, use_container_width=True, hide_index=True)
    csv_bytes = resultat.to_csv(index=False).encode("utf-8-sig")
    st.download_button("⬇ Télécharger les résultats horaires (CSV)", csv_bytes,
                       file_name="resultats_hors_sol_tracage_interface.csv",
                       mime="text/csv")
    st.caption("Chaque ligne correspond à 1 heure. Les colonnes h_interieur_moy, Re_moy, Pr_moy et Nu_moy "
               "permettent de suivre les propriétés variables le long de la conduite.")

with onglet_hypotheses:
    st.markdown("**Paramètres employés lors du dernier calcul**")
    st.dataframe(pd.DataFrame({"Paramètre": list(cfg.keys()),
                               "Valeur": list(cfg.values())}),
                 hide_index=True, use_container_width=True)
    st.write(f"Température extrême choisie : {sim['t_extreme']} °C; "
             f"vent extrême : {sim['vent_extreme']} m/s; "
             f"eau à l'entrée : {sim['t_eau_extreme']} °C.")
    st.markdown("**Limites du modèle**")
    st.write("- Écoulement permanent à chaque heure (pas de gel transitoire ni d'arrêt de pompe).")
    st.write("- Traçage supposé uniforme et modulable de 0 à la puissance maximale du câble.")
    st.write("- L'eau entrant dans la conduite doit déjà respecter le seuil de sécurité.")
    st.write("- Rayonnement modélisé en supposant les environs à la température de l'air.")
    st.write("- Chauffage du bâtiment et de l'eau en amont non inclus.")
    st.write("- Aucun coût, fiabilité, rendement de commande ou perte électrique auxiliaire modélisé.")
    st.write("- Le dimensionnement extrême est une hypothèse séparée des mesures météo horaires.")
    st.write("- Les propriétés de l'eau sont recalculées par segment (table par interpolation ou CoolProp), mais le débit est constant à chaque heure.")
    st.write("- Pour T < 0 °C, les propriétés sont plafonnées à celles de 0 °C : aucun changement de phase ni formation de glace n'est modélisé.")
    st.write("- Dittus-Boelter est utilisé pour l'écoulement turbulent. En régime laminaire ou transitoire, les résultats de hᵢ sont approximatifs.")
    st.write("- La météo synthétique et les matériaux proposés sont des hypothèses non validées.")
