"""Conduite hors sol avec traçage thermique (simulation horaire).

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
DIAMETRE_INTERIEUR_M = 0.150   # ATTENTION : le TP ne précise pas intérieur/ext.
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

# non utilisées par le nouveau solveur
RHO_EAU_KG_M3 = 1000.0
CP_EAU_J_KGK = 4200.0
H_INTERIEUR_W_M2K = 1200.0    # valeur estimée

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


from proprietes_eau import proprietes_eau, COOLPROP_DISPONIBLE

# Modes : 'table' ou 'coolprop' (plus précis).
MODE_PROPRIETES_EAU = 'table'
PRESSION_EAU_PA = 200000.0  # Pression absolue pour CoolProp, hypothèse à justifier
N_SEGMENTS = 80             # Pas spatial = LONGUEUR_M/N_SEGMENTS


def _integre_profils(t_entree, t_air, vent, q_cable, conserver_profil=False):
    """Intègre le bilan 1D par segments, propriétés locales à T(x).
    """
    t_entree, t_air, vent, q_cable = [np.atleast_1d(np.asarray(v, dtype=float))
                                     for v in (t_entree,t_air,vent,q_cable)]
    n = len(t_entree)
    ri = DIAMETRE_INTERIEUR_M/2
    rp = ri+EPAISSEUR_PAROI_M
    ro = rp+EPAISSEUR_ISOLANT_M
    r_paroi = np.log(rp/ri)/(2*np.pi*K_PAROI_W_MK)
    r_isolant = np.log(ro/rp)/(2*np.pi*K_ISOLANT_W_MK)
    h_ext = coefficient_convection_externe(vent, t_air, 2*ro)
    r_vers_air = r_isolant+1/(2*np.pi*ro*h_ext)
    rho_e, cp_e, _, _ = proprietes_eau(t_entree, MODE_PROPRIETES_EAU, PRESSION_EAU_PA)
    mdot = rho_e*DEBIT_M3_JOUR/86400.0
    dx = LONGUEUR_M/N_SEGMENTS
    T = t_entree.copy()
    Tmin = T.copy()
    h_somme = np.zeros(n)
    re_somme = np.zeros(n)
    pr_somme = np.zeros(n)
    nu_somme = np.zeros(n)
    r_somme = np.zeros(n)
    pertes_air = np.zeros(n)
    chaleur_eau = np.zeros(n)
    positions = [0.]
    profils = [T.copy()] if conserver_profil else None

    def f(t):
        _, cp, mu, k = proprietes_eau(t, MODE_PROPRIETES_EAU, PRESSION_EAU_PA)
        re = 4*mdot/(np.pi*DIAMETRE_INTERIEUR_M*mu)
        pr = mu*cp/k
        # Dittus-Boelter en turbulent, comme dans le calcul initial du TP.
        # n=0.3 lorsque l'eau perd de la chaleur, n=0.4 quand elle en reçoit.
        # Le signe du transfert est obtenu de T_eq = T_air + q' R_vers_air.
        facteur_f = (0.79 * np.log(re) - 1.64) ** (-2)
        n_db = np.where(t_air + q_cable*r_vers_air > t, 0.4, 0.3)
        nu_t = ((facteur_f / 8.0) * (re - 1000.0) * pr /
            (1.0 + 12.7 * np.sqrt(facteur_f / 8.0) * (pr ** (2.0 / 3.0) - 1.0)))
        # Sous Re = 4000, interpolation illustrative vers Nu=3.66 laminaire,
        # mais les hypothèses d'écoulement développée et paroi isotherme
        # peuvent ne pas être justifiées : avertissement dans l'interface.
        poids = np.clip((re-2300.)/(4000.-2300.),0.,1.)
        nu = (1-poids)*3.66+poids*nu_t
        h_i = nu*k/DIAMETRE_INTERIEUR_M
        r_eau = 1/(2*np.pi*ri*h_i)+r_paroi
        r_total = r_eau+r_vers_air
        q_air = (t-t_air+q_cable*r_eau)/r_total
        deriv = (q_cable-q_air)/(mdot*cp)
        return deriv, cp, h_i, re, pr, nu, r_total, q_air

    for i in range(N_SEGMENTS):
        deriv0 = f(T)[0]
        milieu = T+dx*deriv0/2
        deriv1 = f(milieu)[0]
        milieu = T+dx*deriv1/2
        deriv, cp, h_i, re, pr, nu, r_total, q_air = f(milieu)
        T_new = T + dx*deriv
        # Cette définition en cp au point milieu assure une fermeture du bilan
        # au niveau de la discrétisation (la vraie enthalpie reste une approximation).
        pertes_air += q_air*dx
        chaleur_eau += mdot*cp*(T_new-T)
        h_somme += h_i/N_SEGMENTS
        re_somme += re/N_SEGMENTS
        pr_somme += pr/N_SEGMENTS
        nu_somme += nu/N_SEGMENTS
        r_somme += r_total/N_SEGMENTS
        Tmin = np.minimum(Tmin,T_new)
        T = T_new
        if conserver_profil:
            positions.append((i+1)*dx)
            profils.append(T.copy())
    puissance_cable = q_cable*LONGUEUR_M
    bilan = puissance_cable-pertes_air-chaleur_eau
    return dict(t_sortie=T, t_min=Tmin, pertes_air_W=pertes_air,
                puissance_cable_W=puissance_cable, chaleur_eau_W=chaleur_eau,
                erreur_bilan_W=bilan, h_interieur_moy=h_somme,
                Re_moy=re_somme, Pr_moy=pr_somme, Nu_moy=nu_somme,
                R_tot_moy=r_somme, rho_entree=rho_e, cp_entree=cp_e,
                positions=np.asarray(positions) if conserver_profil else None,
                profils=np.vstack(profils).T if conserver_profil else None)


def profil_pour_heure(ligne):
    """Retourne (distance en m, température en °C) pour une ligne de résultats."""
    d = _integre_profils([float(ligne['temperature_eau_entree_C'])],
                        [float(ligne['temperature_C'])],
                        [float(ligne['vent_m_s'])],
                        [float(ligne['tracage_installe_W_m'])],
                        conserver_profil=True)
    return d['positions'], d['profils'][0]


def simuler(data, epaisseur_isolant_m=None):
    """Calcul horaire du traçage nécessaire, eau aux propriétés variables."""
    global EPAISSEUR_ISOLANT_M
    if epaisseur_isolant_m is not None:
        EPAISSEUR_ISOLANT_M = float(epaisseur_isolant_m)
    if EPAISSEUR_ISOLANT_M <= 0 or DEBIT_M3_JOUR <= 0 or N_SEGMENTS < 2:
        raise ValueError('Épaisseur, débit et nombre de segments doivent être positifs.')
    t_entree = (data['temperature_eau_entree_C'].to_numpy(float)
                if 'temperature_eau_entree_C' in data.columns
                else np.full(len(data), T_ENTREE_EAU_C))
    if np.any(t_entree < 0):
        raise ValueError("La température d'entrée doit être >= 0 °C (eau liquide).")
    if np.any(t_entree < T_SECURITE_C):
        raise ValueError("T_entrée < T_sécurité : le préchauffage à la station n'est pas modélisé.")
    t_air = data['temperature_C'].to_numpy(float)
    vent = data['vent_m_s'].to_numpy(float)
    n = len(t_entree)
    q_zeros = np.zeros(n)
    sans = _integre_profils(t_entree, t_air, vent, q_zeros)
    besoins = np.zeros(n)
    indices = np.flatnonzero(sans['t_sortie'] < T_SECURITE_C)
    if len(indices):
        te, ta, ve = t_entree[indices], t_air[indices], vent[indices]
        bas = np.zeros(len(indices))
        haut = np.full(len(indices), 40.)  # W/m, borne initiale automatique
        valeurs_haut = _integre_profils(te, ta, ve, haut)['t_sortie']
        for _ in range(10):
            manque = valeurs_haut < T_SECURITE_C
            if not np.any(manque):
                break
            haut[manque] *= 2
            valeurs_haut = _integre_profils(te, ta, ve, haut)['t_sortie']
        if np.any(valeurs_haut < T_SECURITE_C):
            raise ValueError('Impossible de borner la puissance de traçage requise.')
        # Dichotomie stable : ne suppose pas que les propriétés restent constantes.
        for _ in range(15):
            milieu = (bas+haut)/2
            sorties_mid = _integre_profils(te, ta, ve, milieu)['t_sortie']
            besoin_plus = sorties_mid < T_SECURITE_C
            bas = np.where(besoin_plus, milieu, bas)
            haut = np.where(besoin_plus, haut, milieu)
        besoins[indices] = haut
    q_cable = np.minimum(besoins, PUISSANCE_CABLE_MAX_W_M)
    calc = _integre_profils(t_entree, t_air, vent, q_cable)
    if np.max(np.abs(calc['erreur_bilan_W'])) > 1e-5:
        raise RuntimeError("Le bilan énergétique ne se ferme pas (erreur numérique).")
    resultat = data.copy()
    resultat['temperature_eau_entree_C'] = t_entree
    resultat['h_interieur_moy_W_m2K'] = calc['h_interieur_moy']
    resultat['Re_moy'] = calc['Re_moy']
    resultat['Pr_moy'] = calc['Pr_moy']
    resultat['Nu_moy'] = calc['Nu_moy']
    resultat['rho_eau_entree_kg_m3'] = calc['rho_entree']
    resultat['cp_eau_entree_J_kgK'] = calc['cp_entree']
    resultat['R_tot_K_m_W'] = calc['R_tot_moy']
    resultat['tracage_requis_W_m'] = besoins
    resultat['tracage_installe_W_m'] = q_cable
    resultat['puissance_tracage_kW'] = calc['puissance_cable_W']/1000.
    resultat['T_sortie_C'] = calc['t_sortie']
    resultat['T_min_conduite_C'] = calc['t_min']
    resultat['gel_possible'] = resultat['T_min_conduite_C'] <= 0.
    resultat['conduite_protegee'] = resultat['T_min_conduite_C'] >= T_SECURITE_C-0.002
    resultat['capacite_suffisante'] = besoins <= PUISSANCE_CABLE_MAX_W_M+0.0013
    resultat['erreur_bilan_W'] = calc['erreur_bilan_W']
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
