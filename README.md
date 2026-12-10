# Simulation interactive d’une sphère virtuelle en réalité augmentée

Application de réalité augmentée (RA) en temps réel, développée en Python et combinant la vision par ordinateur (**OpenCV**) au rendu graphique 3D (**PyVTK**).

## Caméra du navigateur

La caméra est activée depuis le navigateur avec le bouton « Activer la caméra ». Le navigateur demande l’autorisation à l’utilisateur, puis transmet des images au serveur pour le traitement OpenCV et le rendu. L’accès à la caméra exige une connexion HTTPS; L’application utilise un état partagé et est conçue pour un seul flux de caméra actif à la fois.

## Étapes de l’expérience

1. **Préparer et calibrer la caméra** : activer la caméra et terminer le calibrage pour que l’application puisse interpréter la scène.
2. **Détecter et inspecter les objets** : choisir un objet visible et examiner les informations affichées.
3. **Sélectionner un objet** : cliquer sur l’objet à utiliser comme repère pour l’expérience.
4. **Lancer la simulation** : choisir une vue 2D ou 3D, puis démarrer la balle à l’endroit souhaité.
5. **Observer et recommencer** : suivre le mouvement de la balle, ajuster les paramètres au besoin et relancer la simulation depuis le dernier point choisi.

