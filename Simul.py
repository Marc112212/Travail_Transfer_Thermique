#Fichier pour le calcul de la section 2.1
import numpy as np



### Dimension Physique du tuyau et Débit ###

D = 0.15 # Diamètre interne en (m)
L = 5300 # Longueur du tuyau (m)
M = 950/24 # Débit d'eau (m^3/h)

e_iso = 0.075 # Épaisseur de l'isolant 

### Conditions Initiales ###
T_amb_air = -41.4 # Pire température enregistrée à Puvirnituq (°C)
T_amb_sol = -20.0 # Température du sol en hiver " " (°C)

Prof = 1 # Profondeur du tuyau enfoui (m)



