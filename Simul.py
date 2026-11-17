#Fichier pour le calcul de la section 2.1
import numpy as np
from CoolProp.CoolProp import PropsSI # *** Installez le ***


### Dimension Physique du tuyau et Débit ###

D = 0.075 # Diamètre interne en (m)
D_TOT = 0.150 # Diamètre total (m)
L = 5300 # Longueur du tuyau (m)
M = 950 # Débit d'eau (m^3/Jour)
E_ISO = 0.075 # Épaisseur de l'isolant 

### Conditions Initiales ###
T_AMB_AIR = -41.4 # Pire température enregistrée à Puvirnituq (°C)
T_AMB_SOL = -20.0 # Température du sol en hiver " " (°C)

PROF = 1 # Profondeur du tuyau enfoui (m)


### Conversion Utile ###
C_J_S = 24*60*60 # Conversion Jour en seconde (s)

def calcul_h_interne(T):

    T_K = T + 273.15

    ### Propriété de l'eau en fonction de Temp ###
    rho = PropsSI('D', 'T', T_K, 'P', 101325, 'Water') # kg/m3
    mu = PropsSI('V', 'T', T_K, 'P', 101325, 'Water')  # Pa.s
    Cp = PropsSI('C', 'T', T_K, 'P', 101325, 'Water')  # J/kg.K
    k = PropsSI('L', 'T', T_K, 'P', 101325, 'Water')   # W/m.K
       
    Qv = M / C_J_S # Débit volumique (m^3/s)
    v = Qv/(np.pi * (D**2)/4) # Vitesse de l'écoulement (m/s)

    Re = v * rho * D / mu # Come on vous savez c quoi 
    Pr =  mu * Cp / k 

    # Nusselt
    if Re < 2300:
        NU = 3.66
    elif Re >= 10000:
        f = (0.79 * np.log(Re) - 1.64)**-2

        NU = (
            (f/8) * (Re - 1000) * Pr
            /
            (1 + 12.7 * np.sqrt(f/8) *
             (Pr**(2/3) - 1))
        )
    else:
        raise ValueError('Régime Transitoire Laminaire -> Turbulent')
    
    H = NU * k / D
    return H

### Création du tuyau ###
def simul_condui_cas01(T_entrée, N):
    ### Modélisation du tuyau ###

    # Nombre de segments de tuyau N

    
    X = np.linspace(0, L, N+1) # Position de chaque segement
    DX = L / N # Longeur de chaque segment
    H_INT = np.zeros(N)   # H interne pour chaque segment
    Q_PER = np.zeros(N)   # Perte de chaleur " "

    T_INI = np.zeros(N) # Temp eau à l'entrée des segments
    T_SORT = np.zeros(N) # " " Sortie des segments

    for i in range(N):
        H_INT = calcul_h_interne(T_INI[i])
        ### Faire les calcs de res Thermique ###
        ### Faire Calcs Perte ###
        ### Trouver T_FIN ###
        if i < N-1:
            T_INI[i+1] = T_SORT[i]

    return X, T_INI, T_SORT, Q_PER
 
        
