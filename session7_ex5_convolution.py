import numpy as np

def convolution(image, kernel):
    # Determiner les dimensions de sortie a partir de la taille de l'image et du filtre
    H, L = image.shape
    Kh, Kl = kernel.shape
    out_h, out_l = H - Kh + 1, L - Kl + 1
    # Creer une matrice de resultat (de la bonne taille, remplie de zeros)
    resultat = np.zeros((out_h, out_l))
    # Parcourir les positions du filtre sur l'image (stride de 1, sans padding)
    for i in range(out_h):
        for j in range(out_l):
            # A chaque position : multiplier les valeurs terme a terme puis sommer
            resultat[i, j] = np.sum(image[i:i + Kh, j:j + Kl] * kernel)
    return resultat
