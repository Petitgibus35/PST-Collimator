# PSTCollimator

PSTCollimator est un outil d'aide a la collimation d'un telescope Newton. A partir d'une photo prise dans l'axe optique, il detecte la geometrie du miroir et de l'araignee, estime les decalages du miroir primaire et du miroir secondaire, puis indique le sens de rotation des vis de reglage.

Le projet comprend egalement :

- une interface web qui affiche le score de collimation et les corrections conseillees ;
- un script de capture pour Raspberry Pi et camera compatible avec Picamera2 ;
- des profils de calibration de la geometrie des vis ;
- des modeles 3D imprimables pour le montage de la camera.

## Fonctionnement

Le traitement suit ce flux :

1. chargement ou capture d'une image ;
2. detection du miroir exterieur, de l'obstruction centrale et des branches de l'araignee ;
3. calcul des decalages du primaire et du secondaire ;
4. conversion des corrections en sens de rotation des vis grace au profil de calibration ;
5. generation d'images annotees et d'un rapport JSON ;
6. affichage du rapport dans le tableau de bord web.

> [!WARNING]
> Les indications sont une aide au reglage. Effectuez les rotations par petites etapes et controlez le resultat apres chaque ajustement.

## Prerequis

- Python 3.9 ou une version plus recente ;
- [NumPy](https://numpy.org/) ;
- [OpenCV](https://opencv.org/) (`opencv-python`) ;
- pour la capture directe uniquement : un Raspberry Pi avec une camera prise en charge par [Picamera2](https://github.com/raspberrypi/picamera2).

## Installation

Clonez le depot, placez-vous dans son dossier, puis creez un environnement virtuel :

```bash
python -m venv .venv
```

Activez-le sous Linux ou macOS :

```bash
source .venv/bin/activate
```

Ou sous Windows PowerShell :

```powershell
.venv\Scripts\Activate.ps1
```

Installez les dependances d'analyse :

```bash
python -m pip install numpy opencv-python
```

Sur Raspberry Pi OS, installez Picamera2 avec les paquets recommandes par Raspberry Pi. Il est generalement fourni par `apt` et non par l'environnement virtuel Python.

## Analyser une image

Lancez le script principal en lui donnant le chemin d'une image :

```bash
python newton_collimation.py "assets/5.jpg"
```

Le programme cree le dossier `outputs/` et y enregistre :

- les etapes intermediaires de detection (`*_step_*.png`) ;
- l'image annotee (`*_geometry_annotated.png`) ;
- le rapport detaille (`*_report.json`) ;
- le rapport courant lu par l'interface (`collimation.json`).

Le profil utilise pour convertir le decalage mesure en mouvement des vis se trouve dans `profiles/geometry_calibration.json`. Il est adapte au montage et a l'orientation de camera du projet ; recalibrez-le si cette geometrie change.

## Utiliser la camera Raspberry Pi

Le script `capture_image.py` capture une image avec Picamera2, l'enregistre dans `capture/image.jpg`, puis lance automatiquement l'analyse :

```bash
python capture_image.py
```

Les valeurs d'exposition et de gain peuvent etre ajustees dans l'appel a `capture_image`. Le script `tests_captures.py` parcourt plusieurs combinaisons pour aider a choisir ces parametres ; il effectue de nombreuses captures et doit donc etre lance uniquement sur le Raspberry Pi equipe de la camera.

## Ouvrir l'interface web

Comme l'interface charge un fichier JSON avec `fetch`, elle doit etre servie par un serveur HTTP local :

```bash
python -m http.server 8000
```

Ouvrez ensuite [http://localhost:8000/collimation.html](http://localhost:8000/collimation.html). La page relit automatiquement `outputs/collimation.json` et affiche les vis a tourner dans le sens horaire ou anti-horaire.

## Modeles 3D

Le dossier `3D Models/Imprimable/` contient les fichiers STL et 3MF prets a etre prepares pour l'impression. Les sources Fusion 360 correspondantes sont conservees dans `3D Models/Source/`. Des variantes sont disponibles pour la camera Raspberry Pi et la camera SC0872.

## Organisation du projet

```text
PSTCollimator-main/
|-- 3D Models/              # Sources CAO et modeles imprimables
|-- assets/                 # Images d'exemple et de mise au point
|-- profiles/               # Calibration de la geometrie des vis
|-- capture_image.py        # Capture Picamera2 et analyse
|-- newton_collimation.py   # Detection, calcul et generation du rapport
|-- collimation.html        # Tableau de bord web
|-- collimation.css
|-- collimation.js
`-- tests_captures.py       # Balayage des reglages de la camera
```

## Contributeurs

- Gabin Chauvat
- Angelo Batard-Mander
- Meven Saunier--Mendes
- Bobille Raphaël

