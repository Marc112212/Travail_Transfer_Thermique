"""Conduite enfouie dans le sol avec traçage thermique (simulation horaire).

Compatible avec l'interface Streamlit de simulation_hors_sol_tracage.
Dépendances : numpy, pandas, matplotlib, proprietes_eau
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
from proprietes_eau import proprietes_eau, COOLPROP_DISPONIBLE

# --------------------- Paramètres géométriques et thermiques ----------------
LONGUEUR_M = 5300.0
DIAMETRE_INTERIEUR_M = 0.075    # D interne de ton script (m)
DEBIT_M3_JOUR = 950.0

EPAISSEUR_PAROI_M = 0.010       # À ajuster selon le tuyau choisi
K_PAROI_W_MK = 0.40             # Conductivité du tuyau (ex: PEHD = 0.40 W/m·K)
EPAISSEUR_ISOLANT_M = 0.0375    # 0.075 / 2 dans ton script (m)
K_ISOLANT_W_MK = 0.035          # Conductivité de l'isolant (W/m·K)

# Paramètres spécifiques à l'enfouissement dans le sol
PROFONDEUR_SOL_M = 1.0          # PROF : profondeur au centre du tuyau (m)
K_SOL_W_MK = 1.0                # K_SOL : conductivité thermique du sol (W/m·K)
T_SOL_DEFAUT_C = -20.0          # T_AMB_SOL : température du sol en hiver (°C)

# Paramètres eau, sécurité et traçage
T_ENTREE_EAU_C = 4.0
T_SECURITE_C = 2.0
PUISSANCE_CABLE_MAX_W_M = 30.0

# Scénario extrême de dimensionnement
T_AIR_DIMENSIONNEMENT_C = -41.4  # Pire température enregistrée à Puvirnituq (°C)
T_SOL_DIMENSIONNEMENT_C = -20.0  # Température du sol pour le pire cas (°C)
VENT_DIMENSIONNEMENT_M_S = 15.0  # Conservé pour compatibilité d'interface

# Propriétés de l'eau et discrétisation
MODE_PROPRIETES_EAU = 'coolprop' if COOLPROP_DISPONIBLE else 'table'
PRESSION_EAU_PA = 101325.0       # 1 atm comme dans ton script (ou 200000.0)
N_SEGMENTS = 80

# Conversion diesel équivalent
RENDEMENT_GENERATRICE = 0.40
PCI_DIESEL_KWH_L = 9.9

DOSSIER_SORTIE = Path(__file__).resolve().parent


def meteo_de_demonstration():
    """Exemple ARTIFICIEL pour tester le code (air + température du sol)."""
    dates = pd.date_range('2025-01-01', periods=8760, freq='h')
    jours = np.arange(len(dates)) / 24.0
    air = -13.0 - 22.0 * np.cos(2.0 * np.pi * jours / 365.0)
    air += 4.0 * np.sin(2.0 * np.pi * jours / 9.0)
    # Le sol varie plus lentement et reste plus amorti que l'air extérieur
    sol = -6.0 - 14.0 * np.cos(2.0 * np.pi * (jours - 25.0) / 365.0)
    vent = 5.0 + 2.0 * np.sin(2.0 * np.pi * jours / 6.0)
    return pd.DataFrame({
        'date_heure': dates,
        'temperature_C': air,
        'temperature_sol_C': sol,
        'vent_m_s': np.maximum(vent, 0.0),
    })


def charger_meteo(chemin):
    """Charge un CSV horaire. Si temperature_sol_C est absente, utilise T_SOL_DEFAUT_C."""
    if chemin is None:
        return meteo_de_demonstration()
    data = pd.read_csv(chemin)
    colonnes = {'date_heure', 'temperature_C', 'vent_m_s'}
    manquantes = colonnes - set(data.columns)
    if manquantes:
        raise ValueError(f'Colonnes manquantes dans le CSV : {sorted(manquantes)}')
    colonnes_lues = ['date_heure', 'temperature_C', 'vent_m_s']
    for opt in ('temperature_eau_entree_C', 'temperature_sol_C'):
        if opt in data.columns:
            colonnes_lues.append(opt)
    data = data[colonnes_lues].copy()
    data['date_heure'] = pd.to_datetime(data['date_heure'])
    data = data.sort_values('date_heure').reset_index(drop=True)
    if data.isna().any().any():
        raise ValueError('Le fichier météo contient des données manquantes.')
    if (data['vent_m_s'] < 0).any():
        raise ValueError('La vitesse du vent doit être positive ou nulle.')
    if not data['date_heure'].diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError('La météo doit avoir des pas horaires continus.')
    return data


def resistance_sol_lineique(diam_ext_iso_m, profondeur_m, k_sol):
    """Résistance thermique linéique du sol (K·m/W) pour un cylindre enfoui."""
    ratio = 2.0 * profondeur_m / diam_ext_iso_m
    if ratio <= 1.0:
        raise ValueError(
            f"La profondeur ({profondeur_m} m) doit être supérieure au rayon extérieur "
            f"de l'isolant ({diam_ext_iso_m / 2:.3f} m)."
        )
    return np.arccosh(ratio) / (2.0 * np.pi * k_sol)


def _integre_profils(t_entree, t_sol, q_cable, conserver_profil=False):
    """Intègre le bilan thermique 1D par segments dans le sol avec traçage."""
    t_entree, t_sol, q_cable = [
        np.atleast_1d(np.asarray(v, dtype=float)) for v in (t_entree, t_sol, q_cable)
    ]
    n = len(t_entree)

    ri = DIAMETRE_INTERIEUR_M / 2.0
    rp = ri + EPAISSEUR_PAROI_M
    ro = rp + EPAISSEUR_ISOLANT_M
    d_ext_iso = 2.0 * ro

    # Résistances linéiques (K·m/W)
    r_paroi = np.log(rp / ri) / (2.0 * np.pi * K_PAROI_W_MK)
    r_isolant = np.log(ro / rp) / (2.0 * np.pi * K_ISOLANT_W_MK)
    r_sol = resistance_sol_lineique(d_ext_iso, PROFONDEUR_SOL_M, K_SOL_W_MK)
    r_vers_sol = r_isolant + r_sol

    rho_e, cp_e, _, _ = proprietes_eau(t_entree, MODE_PROPRIETES_EAU, PRESSION_EAU_PA)
    mdot = rho_e * DEBIT_M3_JOUR / 86400.0
    dx = LONGUEUR_M / N_SEGMENTS

    T = t_entree.copy()
    Tmin = T.copy()
    h_somme = np.zeros(n)
    re_somme = np.zeros(n)
    pr_somme = np.zeros(n)
    nu_somme = np.zeros(n)
    r_somme = np.zeros(n)
    pertes_sol = np.zeros(n)
    chaleur_eau = np.zeros(n)
    positions = [0.0]
    profils = [T.copy()] if conserver_profil else None

    def f(t):
        _, cp, mu, k = proprietes_eau(t, MODE_PROPRIETES_EAU, PRESSION_EAU_PA)
        re = 4.0 * mdot / (np.pi * DIAMETRE_INTERIEUR_M * mu)
        pr = mu * cp / k

        # Corrélation de Gnielinski (issu de ton code) + transition douce sous Re = 4000
        re_turb = np.maximum(re, 4000.0)
        facteur_f = (0.79 * np.log(re_turb) - 1.64) ** (-2)
        nu_t = ((facteur_f / 8.0) * (re_turb - 1000.0) * pr /
                (1.0 + 12.7 * np.sqrt(facteur_f / 8.0) * (pr ** (2.0 / 3.0) - 1.0)))
        poids = np.clip((re - 2300.0) / (4000.0 - 2300.0), 0.0, 1.0)
        nu = (1.0 - poids) * 3.66 + poids * nu_t

        h_i = nu * k / DIAMETRE_INTERIEUR_M
        r_eau = 1.0 / (2.0 * np.pi * ri * h_i) + r_paroi
        r_total = r_eau + r_vers_sol

        # Perte linéique vers le sol avec câble chauffant entre paroi et isolant
        q_sol = (t - t_sol + q_cable * r_eau) / r_total
        deriv = (q_cable - q_sol) / (mdot * cp)
        return deriv, cp, h_i, re, pr, nu, r_total, q_sol

    for i in range(N_SEGMENTS):
        deriv0 = f(T)[0]
        milieu = T + dx * deriv0 / 2.0
        deriv1 = f(milieu)[0]
        milieu = T + dx * deriv1 / 2.0
        deriv, cp, h_i, re, pr, nu, r_total, q_sol = f(milieu)
        T_new = T + dx * deriv

        pertes_sol += q_sol * dx
        chaleur_eau += mdot * cp * (T_new - T)
        h_somme += h_i / N_SEGMENTS
        re_somme += re / N_SEGMENTS
        pr_somme += pr / N_SEGMENTS
        nu_somme += nu / N_SEGMENTS
        r_somme += r_total / N_SEGMENTS
        Tmin = np.minimum(Tmin, T_new)
        T = T_new
        if conserver_profil:
            positions.append((i + 1) * dx)
            profils.append(T.copy())

    puissance_cable = q_cable * LONGUEUR_M
    bilan = puissance_cable - pertes_sol - chaleur_eau
    return dict(
        t_sortie=T,
        t_min=Tmin,
        pertes_sol_W=pertes_sol,
        puissance_cable_W=puissance_cable,
        chaleur_eau_W=chaleur_eau,
        erreur_bilan_W=bilan,
        h_interieur_moy=h_somme,
        Re_moy=re_somme,
        Pr_moy=pr_somme,
        Nu_moy=nu_somme,
        R_tot_moy=r_somme,
        rho_entree=rho_e,
        cp_entree=cp_e,
        positions=np.asarray(positions) if conserver_profil else None,
        profils=np.vstack(profils).T if conserver_profil else None,
    )


def profil_pour_heure(ligne):
    """Retourne (distance en m, température en °C) pour une ligne de résultats."""
    t_sol_val = float(ligne.get('temperature_sol_C', T_SOL_DEFAUT_C))
    d = _integre_profils(
        [float(ligne['temperature_eau_entree_C'])],
        [t_sol_val],
        [float(ligne['tracage_installe_W_m'])],
        conserver_profil=True,
    )
    return d['positions'], d['profils'][0]


def simuler(data, epaisseur_isolant_m=None):
    """Calcul horaire du traçage nécessaire pour une conduite enfouie."""
    global EPAISSEUR_ISOLANT_M
    if epaisseur_isolant_m is not None:
        EPAISSEUR_ISOLANT_M = float(epaisseur_isolant_m)
    if EPAISSEUR_ISOLANT_M <= 0 or DEBIT_M3_JOUR <= 0 or N_SEGMENTS < 2:
        raise ValueError('Épaisseur, débit et nombre de segments doivent être positifs.')

    t_entree = (
        data['temperature_eau_entree_C'].to_numpy(float)
        if 'temperature_eau_entree_C' in data.columns
        else np.full(len(data), T_ENTREE_EAU_C)
    )
    if np.any(t_entree < 0):
        raise ValueError("La température d'entrée doit être >= 0 °C (eau liquide).")
    if np.any(t_entree < T_SECURITE_C):
        raise ValueError("T_entrée < T_sécurité : le préchauffage à la station n'est pas modélisé.")

    # Si la colonne temperature_sol_C est absente du CSV, on prend T_SOL_DEFAUT_C
    t_sol = (
        data['temperature_sol_C'].to_numpy(float)
        if 'temperature_sol_C' in data.columns
        else np.full(len(data), T_SOL_DEFAUT_C)
    )

    n = len(t_entree)
    sans = _integre_profils(t_entree, t_sol, np.zeros(n))
    besoins = np.zeros(n)
    indices = np.flatnonzero(sans['t_sortie'] < T_SECURITE_C)

    if len(indices):
        te, ts = t_entree[indices], t_sol[indices]
        bas = np.zeros(len(indices))
        haut = np.full(len(indices), 40.0)
        valeurs_haut = _integre_profils(te, ts, haut)['t_sortie']
        for _ in range(10):
            manque = valeurs_haut < T_SECURITE_C
            if not np.any(manque):
                break
            haut[manque] *= 2.0
            valeurs_haut = _integre_profils(te, ts, haut)['t_sortie']
        if np.any(valeurs_haut < T_SECURITE_C):
            raise ValueError('Impossible de borner la puissance de traçage requise.')

        for _ in range(15):
            milieu = (bas + haut) / 2.0
            sorties_mid = _integre_profils(te, ts, milieu)['t_sortie']
            besoin_plus = sorties_mid < T_SECURITE_C
            bas = np.where(besoin_plus, milieu, bas)
            haut = np.where(besoin_plus, haut, milieu)
        besoins[indices] = haut

    q_cable = np.minimum(besoins, PUISSANCE_CABLE_MAX_W_M)
    calc = _integre_profils(t_entree, t_sol, q_cable)
    if np.max(np.abs(calc['erreur_bilan_W'])) > 1e-5:
        raise RuntimeError("Le bilan énergétique ne se ferme pas (erreur numérique).")

    resultat = data.copy()
    resultat['temperature_eau_entree_C'] = t_entree
    resultat['temperature_sol_C'] = t_sol
    resultat['h_interieur_moy_W_m2K'] = calc['h_interieur_moy']
    resultat['Re_moy'] = calc['Re_moy']
    resultat['Pr_moy'] = calc['Pr_moy']
    resultat['Nu_moy'] = calc['Nu_moy']
    resultat['rho_eau_entree_kg_m3'] = calc['rho_entree']
    resultat['cp_eau_entree_J_kgK'] = calc['cp_entree']
    resultat['R_tot_K_m_W'] = calc['R_tot_moy']
    resultat['tracage_requis_W_m'] = besoins
    resultat['tracage_installe_W_m'] = q_cable
    resultat['puissance_tracage_kW'] = calc['puissance_cable_W'] / 1000.0
    resultat['T_sortie_C'] = calc['t_sortie']
    resultat['T_min_conduite_C'] = calc['t_min']
    resultat['gel_possible'] = resultat['T_min_conduite_C'] <= 0.0
    resultat['conduite_protegee'] = resultat['T_min_conduite_C'] >= T_SECURITE_C - 0.002
    resultat['capacite_suffisante'] = besoins <= PUISSANCE_CABLE_MAX_W_M + 0.0013
    resultat['erreur_bilan_W'] = calc['erreur_bilan_W']
    return resultat

import sys


def resume_et_exporter(resultat, est_demo):
    # Les entrées sont horaires : somme(kW * 1 h) = kWh.
    energie_kwh = float(resultat['prechauffage_installe_kW'].sum())
    puissance_max_kw = float(resultat['prechauffage_installe_kW'].max())
    puissance_requise_max_kw = float(resultat['prechauffage_requis_kW'].max())
    diesel_equiv_l = energie_kwh / (RENDEMENT_GENERATRICE * PCI_DIESEL_KWH_L)
    n_defaillances = int((~resultat['conduite_protegee']).sum())
    n_capacite = int((~resultat['capacite_suffisante']).sum())

    print('\n--- Conduite ENFOUIE dans le SOL avec PRÉCHAUFFAGE À L\'ENTRÉE ---')
    print(f'Source météo : {"SYNTHÉTIQUE - TEST" if est_demo else "CSV fourni"}')
    print(f'Période : {resultat.date_heure.iloc[0]} à {resultat.date_heure.iloc[-1]}')

    # Scénario extrême séparé de la météo annuelle
    situation_extreme = pd.DataFrame({
        'date_heure': [pd.Timestamp('2025-01-01')],
        'temperature_C': [T_AIR_DIMENSIONNEMENT_C],
        'temperature_sol_C': [T_SOL_DIMENSIONNEMENT_C],
        'vent_m_s': [VENT_DIMENSIONNEMENT_M_S],
    })
    puissance_dimensionnement = float(
        simuler(situation_extreme)['prechauffage_requis_kW'].iloc[0]
    )

    print(f'Puissance max. appelée (météo fournie) : {puissance_max_kw:,.1f} kW')
    print(f'Puissance requise max. (météo fournie) : {puissance_requise_max_kw:,.1f} kW')
    print(f'Puissance de DIMENSIONNEMENT (scénario extrême) : {puissance_dimensionnement:,.1f} kW')
    print(f'Énergie totale de préchauffage : {energie_kwh:,.0f} kWh')
    print(f'Diesel équivalent en centrale : {diesel_equiv_l:,.0f} L (hypothèses)')
    print(f'Heures de capacité insuffisante : {n_capacite}')
    print(f'Heures sous la température de sécurité : {n_defaillances}')
    print(f'Température préchauffée max. à l\'entrée : {resultat.T_entree_prechauffee_C.max():.2f} °C')
    print(f'Température minimale en sortie : {resultat.T_sortie_C.min():.2f} °C')
    if est_demo:
        print('NE PAS UTILISER CES RÉSULTATS NUMÉRIQUES DANS LE RAPPORT FINAL.')

    fichier = DOSSIER_SORTIE / 'resultats_sol_prechauffage.csv'
    resultat.to_csv(fichier, index=False)
    print(f'Résultats sauvegardés : {fichier}')

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(resultat['date_heure'], resultat['temperature_sol_C'],
                 label='Sol', linewidth=0.8)
    axes[0].plot(resultat['date_heure'], resultat['T_entree_prechauffee_C'],
                 label='Eau préchauffée (entrée)', linewidth=0.8)
    axes[0].plot(resultat['date_heure'], resultat['T_sortie_C'],
                 label='Eau à la sortie', linewidth=1.0)
    axes[0].axhline(T_SECURITE_C, linestyle='--', color='tab:red',
                    label='Seuil de sécurité')
    axes[0].set_ylabel('Température (°C)')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(resultat['date_heure'], resultat['prechauffage_installe_kW'],
                 linewidth=0.8)
    axes[1].set_ylabel('Préchauffage (kW)')
    axes[1].set_xlabel('Date')
    axes[1].grid(alpha=0.3)

    titre = 'Simulation horaire — conduite enfouie avec préchauffage à l\'entrée'
    if est_demo:
        titre += ' (MÉTÉO SYNTHÉTIQUE : EXEMPLE)'
    fig.suptitle(titre)
    fig.tight_layout()
    image = DOSSIER_SORTIE / 'profil_sol_prechauffage.png'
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