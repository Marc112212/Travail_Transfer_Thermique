"""Propriétés de l'eau liquide selon T, en SI.

La fonction retourne rho kg/m3, cp J/kg/K, mu Pa.s et k W/m/K.
Le domaine physique simulé est l'eau liquide (T >= 0 °C). Les calculs sous 0 °C
sont affichés à titre de signal d'alarme uniquement, jamais comme un modèle de gel.
"""
from functools import lru_cache
import numpy as np

try:
    from CoolProp.CoolProp import PropsSI
    COOLPROP_DISPONIBLE = True
except ImportError:
    PropsSI = None
    COOLPROP_DISPONIBLE = False

# Référence : tableau ci-dessus, près de 1 atm, valeurs arrondies.
# Temperature °C, masse volumique kg/m3, cp J/(kg K), mu Pa s, k W/(m K)
TAB_TEMP = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90], dtype=float)
TAB_RHO = np.array([999.8,999.7,998.2,995.7,992.2,988.0,983.2,977.8,971.8,965.3])
TAB_CP = np.array([4217,4193,4182,4179,4179,4181,4185,4190,4197,4205], dtype=float)
TAB_MU = np.array([1.792,1.307,1.002,0.797,0.653,0.547,0.467,0.404,0.355,0.315])*1e-3
TAB_K = np.array([0.561,0.580,0.598,0.615,0.631,0.643,0.654,0.663,0.670,0.675])


@lru_cache(maxsize=12)
def _grille_cp(pression_pa):
    if not COOLPROP_DISPONIBLE:
        raise RuntimeError("CoolProp n'est pas installé. Installer via 'py -m pip install CoolProp'.")
    # Pré-calculs
    t = np.linspace(0.05, 90., 361)
    K = t+273.15
    valeurs = {}
    for nom, cle in [('rho','Dmass'), ('cp','Cpmass'), ('mu','V'), ('k','L')]:
        valeurs[nom] = np.array([PropsSI(cle, 'T', float(tk), 'P', pression_pa, 'Water') for tk in K])
    return t, valeurs


def proprietes_eau(t_c, mode='table', pression_pa=200000.):
    """Accepte nombres ou tableaux numpy; limité aux propriétés entre 0 et 90 °C.

    Pour T<0 °C, valeurs à 0 °C utilisées UNIQUEMENT pour continuer le calcul
    et signaler l'absence de protection (gel non modélisé).
    """
    t_c = np.asarray(t_c, dtype=float)
    t = np.clip(t_c, 0.05 if mode == 'coolprop' else 0, 90.)
    if mode == 'coolprop':
        abscisses, courbes = _grille_cp(float(pression_pa))
        return tuple(np.interp(t, abscisses, courbes[nom]) for nom in ('rho','cp','mu','k'))
    if mode != 'table':
        raise ValueError('Mode de propriétés inconnu.')
    return tuple(np.interp(t, TAB_TEMP, tab) for tab in (TAB_RHO,TAB_CP,TAB_MU,TAB_K))
