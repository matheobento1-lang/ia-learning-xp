import numpy as np

def max_pooling(image, pool_size=2):
    # Determiner les dimensions de sortie (ignorer les regions incompletes sur les bords)
    H, L = image.shape
    out_h, out_l = H // pool_size, L // pool_size
    # Creer une matrice de resultat
    resultat = np.zeros((out_h, out_l), dtype=image.dtype)
    # Parcourir les regions de taille pool_size x pool_size avec un stride egal a pool_size
    for i in range(out_h):
        for j in range(out_l):
            region = image[i * pool_size:(i + 1) * pool_size, j * pool_size:(j + 1) * pool_size]
            # Conserver la valeur maximale de chaque region
            resultat[i, j] = region.max()
    return resultat
