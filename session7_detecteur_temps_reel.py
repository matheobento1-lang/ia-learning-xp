"""Détecteur d'objets en temps réel avec YOLO11n (niveaux 1, 2 et 3).

Utilisation :
    python detecteur_temps_reel.py                         # webcam, toutes les classes
    python detecteur_temps_reel.py --classes "cell phone" bottle laptop
    python detecteur_temps_reel.py --source video.mp4      # vidéo au lieu de la webcam
Touche Q pour quitter.
"""
import argparse
import time

import cv2
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--source", default="0", help="0 = webcam, ou chemin d'une vidéo")
parser.add_argument("--classes", nargs="*", default=None,
                    help="catégories à garder (ex. person 'cell phone' bottle laptop)")
parser.add_argument("--conf", type=float, default=0.4, help="seuil de confiance")
args = parser.parse_args()

model = YOLO("yolo11n.pt")

# Niveau 3 : traduire les noms de catégories en identifiants YOLO
ids_classes = None
if args.classes:
    ids_classes = [i for i, nom in model.names.items() if nom in args.classes]
    inconnues = set(args.classes) - {model.names[i] for i in ids_classes}
    if inconnues:
        print("Catégories inconnues ignorées :", inconnues)

source = int(args.source) if args.source.isdigit() else args.source
cap = cv2.VideoCapture(source)
t_prec = time.time()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Niveau 1 : prédiction YOLO puis image annotée (boîtes, classes, scores)
    result = model(frame, conf=args.conf, classes=ids_classes, verbose=False)[0]
    annotee = result.plot()

    # Niveau 2 : informations en haut de la fenêtre
    noms = [result.names[int(c)] for c in result.boxes.cls]
    maintenant = time.time()
    fps = 1.0 / max(maintenant - t_prec, 1e-6)
    t_prec = maintenant
    texte = f"Objets : {len(noms)} | Personnes : {noms.count('person')} | FPS : {fps:.1f}"
    cv2.rectangle(annotee, (0, 0), (annotee.shape[1], 32), (0, 0, 0), -1)
    cv2.putText(annotee, texte, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Detecteur YOLO temps reel (Q pour quitter)", annotee)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
