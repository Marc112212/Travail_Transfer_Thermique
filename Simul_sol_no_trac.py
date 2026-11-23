"""Conduite enfouie dans le sol avec préchauffage à l'entrée uniquement.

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
DIAMETRE_INTERIEUR_M = 0.075
DEBIT_M3_JOUR = 950.0

EPAISSEUR_PAROI_M = 0.010
K_PAROI_W_MK = 0.40
EPAISSEUR_ISOLANT_M = 0.0375
K_ISOLANT_W_MK = 0.035

# Paramètres spécifiques à l'enfouissement dans le sol
PROFONDEUR_SOL_M = 1.0
K_SOL_W_MK = 1.0
T_SOL_DEFAUT_C = -20.0

# Paramètres eau, sécurité et préchauffage à l'entrée
T_ENTREE_EAU_C = 4.0
T_SECURITE_C = 2.0
PUISSANCE_PRECHAUFFAGE_MAX_KW = 500.0  # Capacité max du préchauffeur à l'entrée (kW)
T_PRECHAUFFAGE_MAX_C = 85.0           # Plafond de sécurité pour l'eau préchauffée (°C)

# Scénario extrême de dimensionnement
T_AIR_DIMENSIONNEMENT_C = -41.4
T_SOL_DIMENSIONNEMENT_C = -20.0
VENT_DIMENSIONNEMENT_M_S = 15.0

# Propriétés de l'eau et discrétisation
MODE_PROPRIETES_EAU = 'coolprop' if COOLPROP_DISPONIBLE else 'table'
PRESSION_EAU_PA = 101325.0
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


def puissance_prechauffage_kw(t_entree_brut, t_prechauffee):
    """Puissance thermique (kW) fournie à l'entrée pour passer de t_entree_brut à t_prechauffee."""
    t_entree_brut = np.asarray(t_entree_brut, dtype=float)
    t_prechauffee = np.maximum(np.asarray(t_prechauffee, dtype=float), t_entree_brut)
    t_moy = 0.5 * (t_entree_brut + t_prechauffee)
    rho_m, cp_m, _, _ = proprietes_eau(t_moy, MODE_PROPRIETES_EAU, PRESSION_EAU_PA)
    mdot_m = rho_m * DEBIT_M3_JOUR / 86400.0
    return mdot_m * cp_m * (t_prechauffee - t_entree_brut) / 1000.0


def _integre_profils(t_depart_conduite, t_sol, conserver_profil=False):
    """Intègre le refroidissement le long de la conduite SANS traçage réparti."""
    t_depart_conduite, t_sol = [
        np.atleast_1d(np.asarray(v, dtype=float)) for v in (t_depart_conduite, t_sol)
    ]
    n = len(t_depart_conduite)

    ri = DIAMETRE_INTERIEUR_M / 2.0
    rp = ri + EPAISSEUR_PAROI_M
    ro = rp + EPAISSEUR_ISOLANT_M
    d_ext_iso = 2.0 * ro

    r_paroi = np.log(rp / ri) / (2.0 * np.pi * K_PAROI_W_MK)
    r_isolant = np.log(ro / rp) / (2.0 * np.pi * K_ISOLANT_W_MK)
    r_sol = resistance_sol_lineique(d_ext_iso, PROFONDEUR_SOL_M, K_SOL_W_MK)
    r_vers_sol = r_isolant + r_sol

    rho_e, cp_e, _, _ = proprietes_eau(t_depart_conduite, MODE_PROPRIETES_EAU, PRESSION_EAU_PA)
    mdot = rho_e * DEBIT_M3_JOUR / 86400.0
    dx = LONGUEUR_M / N_SEGMENTS

    T = t_depart_conduite.copy()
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

        re_turb = np.maximum(re, 4000.0)
        facteur_f = (0.79 * np.log(re_turb) - 1.64) ** (-2)
        nu_t = ((facteur_f / 8.0) * (re_turb - 1000.0) * pr /
                (1.0 + 12.7 * np.sqrt(facteur_f / 8.0) * (pr ** (2.0 / 3.0) - 1.0)))
        poids = np.clip((re - 2300.0) / (4000.0 - 2300.0), 0.0, 1.0)
        nu = (1.0 - poids) * 3.66 + poids * nu_t

        h_i = nu * k / DIAMETRE_INTERIEUR_M
        r_total = 1.0 / (2.0 * np.pi * ri * h_i) + r_paroi + r_vers_sol

        # Aucun câble chauffant le long de la conduite : perte directe vers le sol
        q_sol = (t - t_sol) / r_total
        deriv = -q_sol / (mdot * cp)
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

    # Sur la conduite seule (sans le préchauffeur à l'entrée), chaleur_eau == -pertes_sol
    bilan = -pertes_sol - chaleur_eau
    return dict(
        t_sortie=T,
        t_min=Tmin,
        pertes_sol_W=pertes_sol,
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
    """Retourne (distance en m, température en °C) après préchauffage à l'entrée."""
    t_sol_val = float(ligne.get('temperature_sol_C', T_SOL_DEFAUT_C))
    t_depart = float(ligne.get('T_entree_prechauffee_C', ligne['temperature_eau_entree_C']))
    d = _integre_profils([t_depart], [t_sol_val], conserver_profil=True)
    return d['positions'], d['profils'][0]


def simuler(data, epaisseur_isolant_m=None):
    """Calcul horaire avec chauffage uniquement à l'entrée de la conduite."""
    global EPAISSEUR_ISOLANT_M
    if epaisseur_isolant_m is not None:
        EPAISSEUR_ISOLANT_M = float(epaisseur_isolant_m)
    if EPAISSEUR_ISOLANT_M <= 0 or DEBIT_M3_JOUR <= 0 or N_SEGMENTS < 2:
        raise ValueError('Épaisseur, débit et nombre de segments doivent être positifs.')

    t_entree_brut = (
        data['temperature_eau_entree_C'].to_numpy(float)
        if 'temperature_eau_entree_C' in data.columns
        else np.full(len(data), T_ENTREE_EAU_C)
    )
    if np.any(t_entree_brut < 0):
        raise ValueError("La température d'entrée doit être >= 0 °C (eau liquide).")

    t_sol = (
        data['temperature_sol_C'].to_numpy(float)
        if 'temperature_sol_C' in data.columns
        else np.full(len(data), T_SOL_DEFAUT_C)
    )

    n = len(t_entree_brut)
    # 1) Simulation sans préchauffage (eau entrant à t_entree_brut)
    sans = _integre_profils(t_entree_brut, t_sol)

    # Température d'entrée requise pour atteindre T_SECURITE_C en sortie
    t_depart_requis = t_entree_brut.copy()
    indices = np.flatnonzero(sans['t_sortie'] < T_SECURITE_C)

    if len(indices):
        te, ts = t_entree_brut[indices], t_sol[indices]
        bas = te.copy()
        haut = np.maximum(te + 5.0, T_SECURITE_C + 5.0)
        haut = np.minimum(haut, T_PRECHAUFFAGE_MAX_C)
        valeurs_haut = _integre_profils(haut, ts)['t_sortie']

        for _ in range(12):
            manque = valeurs_haut < T_SECURITE_C
            if not np.any(manque):
                break
            if np.any(haut[manque] >= T_PRECHAUFFAGE_MAX_C - 1e-6):
                raise ValueError(
                    f"Impossible d'atteindre {T_SECURITE_C} °C en sortie avant "
                    f"T_PRECHAUFFAGE_MAX_C ({T_PRECHAUFFAGE_MAX_C} °C)."
                )
            haut[manque] = np.minimum(
                bas[manque] + 2.0 * (haut[manque] - bas[manque]),
                T_PRECHAUFFAGE_MAX_C,
            )
            valeurs_haut = _integre_profils(haut, ts)['t_sortie']

        for _ in range(20):
            milieu = 0.5 * (bas + haut)
            sorties_mid = _integre_profils(milieu, ts)['t_sortie']
            besoin_plus = sorties_mid < T_SECURITE_C
            bas = np.where(besoin_plus, milieu, bas)
            haut = np.where(besoin_plus, haut, milieu)
        t_depart_requis[indices] = haut

    p_requise_kw = puissance_prechauffage_kw(t_entree_brut, t_depart_requis)

    # 2) Application de la limite de puissance du préchauffeur à l'entrée
    p_installee_kw = np.minimum(p_requise_kw, PUISSANCE_PRECHAUFFAGE_MAX_KW)
    t_depart_reel = t_depart_requis.copy()
    depasse = p_requise_kw > PUISSANCE_PRECHAUFFAGE_MAX_KW
    if np.any(depasse):
        idx_d = np.flatnonzero(depasse)
        te_d = t_entree_brut[idx_d]
        lo = te_d.copy()
        hi = t_depart_requis[idx_d].copy()
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            p_mid = puissance_prechauffage_kw(te_d, mid)
            trop_chaud = p_mid > PUISSANCE_PRECHAUFFAGE_MAX_KW
            hi = np.where(trop_chaud, mid, hi)
            lo = np.where(trop_chaud, lo, mid)
        t_depart_reel[idx_d] = lo
        p_installee_kw[idx_d] = puissance_prechauffage_kw(te_d, lo)

    # 3) Simulation finale le long de la conduite avec la température préchauffée réelle
    calc = _integre_profils(t_depart_reel, t_sol)
    if np.max(np.abs(calc['erreur_bilan_W'])) > 1e-5:
        raise RuntimeError("Le bilan énergétique ne se ferme pas (erreur numérique).")

    # Équivalent linéique (W/m) conservé pour compatibilité avec l'interface Streamlit
    tracage_requis_eq_w_m = p_requise_kw * 1000.0 / LONGUEUR_M
    tracage_installe_eq_w_m = p_installee_kw * 1000.0 / LONGUEUR_M

    resultat = data.copy()
    resultat['temperature_eau_entree_C'] = t_entree_brut
    resultat['T_entree_prechauffee_C'] = t_depart_reel
    resultat['temperature_sol_C'] = t_sol
    resultat['h_interieur_moy_W_m2K'] = calc['h_interieur_moy']
    resultat['Re_moy'] = calc['Re_moy']
    resultat['Pr_moy'] = calc['Pr_moy']
    resultat['Nu_moy'] = calc['Nu_moy']
    resultat['rho_eau_entree_kg_m3'] = calc['rho_entree']
    resultat['cp_eau_entree_J_kgK'] = calc['cp_entree']
    resultat['R_tot_K_m_W'] = calc['R_tot_moy']
    resultat['prechauffage_requis_kW'] = p_requise_kw
    resultat['prechauffage_installe_kW'] = p_installee_kw
    resultat['tracage_requis_W_m'] = tracage_requis_eq_w_m
    resultat['tracage_installe_W_m'] = tracage_installe_eq_w_m
    resultat['puissance_tracage_kW'] = p_installee_kw
    resultat['T_sortie_C'] = calc['t_sortie']
    resultat['T_min_conduite_C'] = calc['t_min']
    resultat['gel_possible'] = resultat['T_min_conduite_C'] <= 0.0
    resultat['conduite_protegee'] = resultat['T_min_conduite_C'] >= T_SECURITE_C - 0.002
    resultat['capacite_suffisante'] = p_requise_kw <= PUISSANCE_PRECHAUFFAGE_MAX_KW + 1e-3
    resultat['erreur_bilan_W'] = calc['erreur_bilan_W']
    return resultat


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