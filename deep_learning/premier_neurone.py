import math

def relu(z):
    return max(0, z)

def neurone(entrees, poids, biais):
    if len(entrees) != len(poids):
        raise ValueError("Il faut autant de poids que d'entrées")
    # Calculer la somme pondérée
    z = sum(x * w for x, w in zip(entrees, poids))
    # Ajouter le biais
    z = z + biais
    # Appliquer ReLU
    return relu(z)

# Bonus
def sigmoid(z):
    return 1 / (1 + math.exp(-z))

print(neurone([3, 4], [2, -1], 1))   # 3
print(neurone([3, 4], [2, -1], -2))  # 0
print(sigmoid(0))                    # 0.5
