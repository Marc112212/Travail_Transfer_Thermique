"""GMC-3005 - Conduite hors sol avec traçage thermique (simulation horaire).

Dépendances : numpy, pandas, matplotlib
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------- Paramètres à justifier -------------------------------
# Tirés du TP (valeurs approximatives)
LONGUEUR_M = 5300.0
DIAMETRE_INTERIEUR_M = 0.150   # le TP ne précise pas intérieur/ext. ???
DEBIT_M3_JOUR = 950.0

# Hypothèses illustratives, à remplacer par des valeurs sourcées
EPAISSEUR_PAROI_M = 0.010
K_PAROI_W_MK = 0.40             # exemple : conduite en PEHD
EPAISSEUR_ISOLANT_M = 0.050
K_ISOLANT_W_MK = 0.035
T_ENTREE_EAU_C = 4.0            # eau arrivant dans la conduite (pas T_m imposée)
T_SECURITE_C = 2.0              # température minimale souhaitée (hypothèse)
PUISSANCE_CABLE_MAX_W_M = 30.0 # capacité du câble par mètre de conduite
T_AIR_DIMENSIONNEMENT_C = -50.0  # illustratif : remplacer par un vrai pire cas
VENT_DIMENSIONNEMENT_M_S = 15.0 # illustratif : remplacer par un vrai pire cas

# Propriétés de l'eau approximées à 4 °C
RHO_EAU_KG_M3 = 1000.0
CP_EAU_J_KGK = 4200.0
H_INTERIEUR_W_M2K = 1200.0    # à réévaluer

# Propriétés simplifiées de l'air (pour calcul préliminaire)
K_AIR_W_MK = 0.024
NU_AIR_M2_S = 1.4e-5
PR_AIR = 0.71
H_CONVECTION_NATURELLE_MIN = 4.0  # plancher approximatif, W/(m² K)
EMISSIVITE = 0.90
SIGMA = 5.670374419e-8

# Hypothèse de conversion de l'électricité en diesel équivalent
RENDEMENT_GENERATRICE = 0.40  # rendement typique cité dans le TP
PCI_DIESEL_KWH_L = 9.9        # ordre de grandeur illustratif, à sourcer

DOSSIER_SORTIE = Path(__file__).resolve().parent


def meteo_de_demonstration():
    """Exemple ARTIFICIEL pour tester le code, PAS un fichier météo réel."""
    dates = pd.date_range('2025-01-01', periods=8760, freq='h')
    jours = np.arange(len(dates)) / 24.0
    # Profil arbitraire : froid en janvier, plus doux en juillet.
    air = -13.0 - 22.0 * np.cos(2.0 * np.pi * jours / 365.0)
    air += 4.0 * np.sin(2.0 * np.pi * jours / 9.0)
    vent = 5.0 + 2.0 * np.sin(2.0 * np.pi * jours / 6.0)
    return pd.DataFrame({'date_heure': dates, 'temperature_C': air,
                         'vent_m_s': np.maximum(vent, 0.0)})


def charger_meteo(chemin):
    if chemin is None:
        print('ATTENTION : météo SYNTHÉTIQUE pour démonstration uniquement.')
        return meteo_de_demonstration()
    data = pd.read_csv(chemin)
    colonnes = {'date_heure', 'temperature_C', 'vent_m_s'}
    manquantes = colonnes - set(data.columns)
    if manquantes:
        raise ValueError(f'Colonnes manquantes dans le CSV : {sorted(manquantes)}')
    colonnes_lues = ['date_heure', 'temperature_C', 'vent_m_s']
    if 'temperature_eau_entree_C' in data.columns:
        colonnes_lues.append('temperature_eau_entree_C')
    data = data[colonnes_lues].copy()
    data['date_heure'] = pd.to_datetime(data['date_heure'])
    data = data.sort_values('date_heure').reset_index(drop=True)
    if data.isna().any().any():
        raise ValueError('Le fichier météo contient des données manquantes.')
    if (data['vent_m_s'] < 0).any():
        raise ValueError('La vitesse du vent doit être positive ou nulle.')
    if not data['date_heure'].diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError('La météo doit avoir des pas horaires continus.')
    if len(data) not in (8760, 8784):
        print('ATTENTION : le fichier ne contient pas une année complète '
              '(8760 ou 8784 heures). L’énergie sera celle de la période fournie.')
    return data


def coefficient_convection_externe(vent_m_s, t_air_c, diam_ext_m):
    """Convection sur cylindre en écoulement transversal + rayonnement simplifié.

    Churchill-Bernstein pour la convection forcée; plancher de convection
    naturelle simplifié. Le rayonnement suppose que les environs rayonnants
    sont à la température de l'air (approximation à documenter).
    """
    re = vent_m_s * diam_ext_m / NU_AIR_M2_S
    nu = (0.3 + (0.62 * np.sqrt(re) * PR_AIR**(1/3)) /
          (1 + (0.4 / PR_AIR)**(2/3))**0.25 *
          (1 + (re / 282000.0)**(5/8))**(4/5))
    h_force = nu * K_AIR_W_MK / diam_ext_m
    h_conv = np.maximum(h_force, H_CONVECTION_NATURELLE_MIN)
    t_k = np.maximum(t_air_c + 273.15, 100.0)
    h_rad = 4 * EMISSIVITE * SIGMA * t_k**3
    return h_conv + h_rad


def simuler(data, epaisseur_isolant_m=EPAISSEUR_ISOLANT_M):
    """Calcul horaire de la puissance minimale de traçage uniforme."""
    t_entree = (data['temperature_eau_entree_C'].to_numpy(dtype=float)
                if 'temperature_eau_entree_C' in data.columns
                else np.full(len(data), T_ENTREE_EAU_C))
    if (t_entree < T_SECURITE_C).any():
        raise ValueError('T_entrée < T_sécurité : un préchauffage à la station est requis.')
    if epaisseur_isolant_m <= 0 or DEBIT_M3_JOUR <= 0:
        raise ValueError('Épaisseur isolante et débit doivent être strictement positifs.')

    ri = DIAMETRE_INTERIEUR_M / 2
    rp = ri + EPAISSEUR_PAROI_M
    ro = rp + epaisseur_isolant_m
    d_exterieur = 2 * ro
    debit_kg_s = RHO_EAU_KG_M3 * DEBIT_M3_JOUR / 86400.0
    capacite_w_k = debit_kg_s * CP_EAU_J_KGK

    # Résistance thermiques PAR MÈTRE, en K.m/W
    r_interne = 1 / (2 * np.pi * ri * H_INTERIEUR_W_M2K)
    r_paroi = np.log(rp / ri) / (2 * np.pi * K_PAROI_W_MK)
    r_vers_eau = r_interne + r_paroi
    r_isolant = np.log(ro / rp) / (2 * np.pi * K_ISOLANT_W_MK)

    t_air = data['temperature_C'].to_numpy(dtype=float)
    vent = data['vent_m_s'].to_numpy(dtype=float)
    h_ext = coefficient_convection_externe(vent, t_air, d_exterieur)
    r_air = 1 / (2 * np.pi * ro * h_ext)
    r_vers_air = r_isolant + r_air
    r_total = r_vers_eau + r_vers_air

    # Solution exacte du bilan stationnaire local :
    # m_dot cp dT/dx = (T_air + q'_cable R_vers_air - T)/(R_total)
    # T(x) = T_eq + (T_entree - T_eq)*exp(-x/(m_dot cp R_total))
    a = np.exp(-LONGUEUR_M / (capacite_w_k * r_total))
    un_moins_a = -np.expm1(-LONGUEUR_M / (capacite_w_k * r_total))

    # On résout pour q'_cable tel que T_sortie = T_SECURITE_C.
    # Si l'eau est déjà assez chaude sans traçage, on met q' = 0.
    q_requis = ((T_SECURITE_C - a * t_entree) / un_moins_a - t_air) / r_vers_air
    q_requis = np.maximum(0.0, q_requis)
    q_installe = np.minimum(q_requis, PUISSANCE_CABLE_MAX_W_M)

    t_equilibre = t_air + q_installe * r_vers_air
    t_sortie = t_equilibre + (t_entree - t_equilibre) * a

    # Moyenne spatiale analytique de T(x) et vérification bilan énergie
    facteur_moyen = un_moins_a / (-np.log(a))
    t_moyenne = t_equilibre + (t_entree - t_equilibre) * facteur_moyen
    pertes_air_w = LONGUEUR_M * (t_moyenne - t_air + q_installe * r_vers_eau) / r_total
    chaleur_eau_w = capacite_w_k * (t_sortie - t_entree)
    puissance_tracee_w = q_installe * LONGUEUR_M
    erreur_bilan_w = puissance_tracee_w - pertes_air_w - chaleur_eau_w

    if np.max(np.abs(erreur_bilan_w)) > 1e-5:
        raise RuntimeError('Le bilan énergétique ne se ferme pas.')

    resultat = data.copy()
    resultat['temperature_eau_entree_C'] = t_entree
    resultat['h_exterieur_W_m2K'] = h_ext
    resultat['R_tot_K_m_W'] = r_total
    resultat['tracage_requis_W_m'] = q_requis
    resultat['tracage_installe_W_m'] = q_installe
    resultat['puissance_tracage_kW'] = puissance_tracee_w / 1000.0
    resultat['T_sortie_C'] = t_sortie
    # Profil stationnaire monotone : minimum à une des deux extrémités.
    resultat['T_min_conduite_C'] = np.minimum(t_sortie, t_entree)
    resultat['conduite_protegee'] = resultat['T_min_conduite_C'] >= (T_SECURITE_C - 1e-7)
    resultat['capacite_suffisante'] = q_requis <= (PUISSANCE_CABLE_MAX_W_M + 1e-7)
    resultat['erreur_bilan_W'] = erreur_bilan_w
    return resultat


def resume_et_exporter(resultat, est_demo):
    # Les entrées sont horaires : somme(kW * 1 h) = kWh.
    energie_kwh = resultat['puissance_tracage_kW'].sum()
    puissance_max_kw = resultat['puissance_tracage_kW'].max()
    q_peak = resultat['tracage_requis_W_m'].max()
    diesel_equiv_l = energie_kwh / (RENDEMENT_GENERATRICE * PCI_DIESEL_KWH_L)
    n_defaillances = (~resultat['conduite_protegee']).sum()
    n_capacite = (~resultat['capacite_suffisante']).sum()

    print('\n--- Conduite HORS SOL avec TRAÇAGE THERMIQUE ---')
    print(f'Source météo : {"SYNTHÉTIQUE - TEST" if est_demo else "CSV fourni"}')
    print(f'Période : {resultat.date_heure.iloc[0]} à {resultat.date_heure.iloc[-1]}')
    # Dimensionnement séparé de la météo annuelle : conditions extrêmes choisies.
    situation_extreme = pd.DataFrame({
        'date_heure': [pd.Timestamp('2025-01-01')],
        'temperature_C': [T_AIR_DIMENSIONNEMENT_C],
        'vent_m_s': [VENT_DIMENSIONNEMENT_M_S],
    })
    puissance_dimensionnement = simuler(situation_extreme)['tracage_requis_W_m'].iloc[0] * LONGUEUR_M / 1000.0
    print(f'Puissance maximale appelée (météo fournie) : {puissance_max_kw:,.1f} kW')
    print(f'Puissance de DIMENSIONNEMENT (hypothèses extrêmes) : {puissance_dimensionnement:,.1f} kW')
    print(f'Besoin maximal linéique : {q_peak:,.2f} W/m')
    print(f'Électricité pour traçage : {energie_kwh:,.0f} kWh')
    print(f'Diesel équivalent en centrale : {diesel_equiv_l:,.0f} L (hypothèses)')
    print(f'Heures de dépassement de capacité : {n_capacite}')
    print(f'Heures sous la température de sécurité : {n_defaillances}')
    print(f'Température minimale en sortie : {resultat.T_sortie_C.min():.2f} °C')
    print('Note : le chauffage du bâtiment et de l’eau en amont est exclu.')
    if est_demo:
        print('NE PAS UTILISER CES RÉSULTATS NUMÉRIQUES DANS LE RAPPORT FINAL.')

    fichier = DOSSIER_SORTIE / 'resultats_hors_sol_tracage.csv'
    resultat.to_csv(fichier, index=False)
    print(f'Résultats sauvegardés : {fichier}')

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(resultat['date_heure'], resultat['temperature_C'], label='Air extérieur', linewidth=0.8)
    axes[0].plot(resultat['date_heure'], resultat['T_sortie_C'], label='Eau à la sortie', linewidth=1)
    axes[0].axhline(T_SECURITE_C, linestyle='--', label='Seuil de sécurité')
    axes[0].set_ylabel('Température (°C)')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(resultat['date_heure'], resultat['puissance_tracage_kW'], linewidth=0.8)
    axes[1].set_ylabel('Traçage (kW)')
    axes[1].set_xlabel('Date')
    axes[1].grid(alpha=0.3)
    titre = 'Simulation horaire — conduite hors sol avec traçage'
    if est_demo:
        titre += ' (MÉTÉO SYNTHÉTIQUE : EXEMPLE)'
    fig.suptitle(titre)
    fig.tight_layout()
    image = DOSSIER_SORTIE / 'profil_hors_sol_tracage.png'
    fig.savefig(image, dpi=160)
    plt.close(fig)
    print(f'Graphique sauvegardé : {image}')


def main():
    chemin = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    donnees = charger_meteo(chemin)
    resultats = simuler(donnees)
    resume_et_exporter(resultats, est_demo=(chemin is None))


if __name__ == '__main__':
    main()
