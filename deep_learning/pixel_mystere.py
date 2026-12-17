import numpy as np
import matplotlib.pyplot as plt

image = np.array([
    [0, 255, 255, 255, 0],
    [0, 0, 0, 255, 0],
    [0, 0, 255, 0, 0],
    [0, 255, 0, 0, 0],
    [0, 255, 0, 0, 0]
])

# 1. Le chiffre représenté est un 7

# 2. Dimensions de l'image
dimensions_image = image.shape
print(dimensions_image)

# 3. Affichage de l'image
plt.imshow(image, cmap="gray")
plt.show()

# 4. Normalisation entre 0 et 1
image_normalisee = image / 255
print(image_normalisee)

# 5. Transformation en vecteur 1D
image_vecteur = image.flatten()
print(image_vecteur)

# 6. Dimensions du vecteur
dimensions_vecteur = image_vecteur.shape
print(dimensions_vecteur)

# 7. Votre propre chiffre (un 1)
mon_image = np.array([
    [0, 0, 255, 0, 0],
    [0, 255, 255, 0, 0],
    [0, 0, 255, 0, 0],
    [0, 0, 255, 0, 0],
    [0, 255, 255, 255, 0]
])
plt.imshow(mon_image, cmap="gray")
plt.show()

# Bonus : inverser les couleurs sans boucle
image_inversee = 255 - image
print(image_inversee)
