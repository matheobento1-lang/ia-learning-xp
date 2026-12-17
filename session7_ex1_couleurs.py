import numpy as np
import matplotlib.pyplot as plt

# L'image de test est deja disponible dans la variable `image`
# (tableau numpy de forme (hauteur, largeur, 3), format RGB, chargee depuis image.jpg)

def dimensions(image):
    # Retourner un tuple (hauteur, largeur, canaux)
    h, l, c = image.shape
    return (h, l, c)

def extraire_canaux(image):
    # Retourner un tuple (rouge, vert, bleu), chacun un tableau 2D
    return (image[:, :, 0], image[:, :, 1], image[:, :, 2])

def sans_rouge(image):
    # Retourner une copie de l'image avec le canal rouge mis a zero
    copie = image.copy()
    copie[:, :, 0] = 0
    return copie

def vers_gris(image):
    # Retourner l'image convertie en niveaux de gris (moyenne des 3 canaux)
    return image.astype(np.float64).mean(axis=2)

def inverser_couleurs(image):
    # Retourner l'image avec les couleurs inversees (255 - p)
    return 255 - image
