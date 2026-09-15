# Crash & Learn — Merguez Tuning Show

Projet Epitech de Reinforcement Learning : apprendre à une voiture F1TENTH à boucler
un circuit seule, constater qu'elle ne sait pas partager la piste, puis entraîner un
champion qui double les autres. Simulateur fourni par l'école (`simulation/`, fork de
f110_gym), tout le reste est à nous.

![course à quatre, caméra sur le champion](docs/media/race_follow.gif)

## Où on en est

| | résultat | où le vérifier |
|---|---|---|
| 4 pilotes solo | 3 sur 4 bouclent 3 tours sur la carte d'exemple en 17,6–18,7 s | `runs/part2/summary_solo.json` |
| généralisation | `driver1` boucle Budapest et Sochi, deux circuits jamais vus, à 9 m/s | `runs/eval_stage3_best.json` |
| à quatre (Partie 2) | taux d'arrivée 0,75 → 0,33, premier contact au step 39 | `docs/PART2-DIAGNOSIS.md` |
| champion | bat les 4 solos (classement moyen 1,25, arrivée 95 %), 5 circuits sur 6 seul | `runs/league_r2_45M/summary.json` |
| contrat tournoi | charge via `agent_loader`, 0,03 ms par `predict`, audit indépendant PASS | `tools/verify_submission.py` |

Ce qui n'est pas atteint : les contacts véhicule ne sont pas divisés par deux (4,6 par
tour contre 4,0 entre solos), et Zandvoort reste non bouclé en solo. Le détail, les
échecs et ce qu'on en a tiré sont dans `docs/REPORT.md`.

## Voir une course

```bash
source .venv/bin/activate
python tools/live_race.py --follow 0 --lidar        # simulation en direct, menu de choix du circuit
python tools/live_race.py --map Spa --num-cars 4    # ou directement un circuit
```

Espace pause, `F` bascule le suivi, `0`–`3` suit une voiture, `+`/`-` vitesse, `Q` quitte.

![visualiseur en direct](docs/media/live_viewer.png)

Pour rejouer un enregistrement du recorder officiel :

```bash
cd simulation && python viz_replay.py --npz ../runs/demo_race.npz
```

![replay officiel](docs/media/viz_replay.png)

![course complète](docs/media/race_full.gif)

La même course vue d'en haut une fois terminée, une trace par voiture et une croix là
où chacune s'est arrêtée : driver3 meurt dans la longue diagonale, driver1 à l'épingle,
le champion et driver2 finissent leurs trois tours.

![trajectoires de la course de démonstration](docs/media/demo_trajectories.png)

## Comment c'est construit

```
features.py        prétraitement pur numpy — LA frontière entraînement / tournoi
reward.py          fonction de récompense (v1 → v4, chaque version a une raison)
env.py             wrapper Gymnasium : épisodes, randomisation, multi-voitures
opponents.py       pool d'adversaires (solos ONNX, pure pursuit, aléatoire, self-play)
train.py           PPO, 10 workers, curriculum en 4 étapes
export_onnx.py     checkpoint → agent.py + model.onnx + model.onnx.data, test de parité
tools/             vérification du rendu, évaluation, courses, league, visualisation
submission/        driver1..4 + champion, exactement ce que le tournoi charge
docs/              MDP.md, PART2-DIAGNOSIS.md, REPORT.md, SIM-FACTS.md
simulation/        fourni par l'école, jamais modifié
```

Le vecteur d'observation fait 48 dimensions : 24 secteurs LiDAR min-poolés, vitesse,
braquage réel, action précédente, et 4 slots d'adversaires. Il n'a pas changé depuis
le premier jour, ce qui a permis d'enchaîner les checkpoints d'une étape à l'autre.
`agent.py` n'importe que `os`, `numpy` et `onnxruntime` : `features.py` y est inliné
avec son sha256, et l'export rejoue 1 000 observations dans les deux chemins pour
vérifier que c'est bit-identique.

## L'entraînement en trois images

![courbes d'entraînement](docs/media/training_curves.png)

- **Étape 1** : une carte, 3 runs. Les deux premiers ont échoué de façon instructive
  (voiture collée au mur sans jamais reculer, puis critique incapable de suivre avec
  `gamma = 0,995`). Le troisième converge à 3 M steps.
- **Étape 3** : 19 circuits, friction, bruit LiDAR, rayons morts, latence, départs
  aléatoires. 20 M steps, 64 min. Deux circuits jamais vus bouclés.
- **Étape 4** : 1 à 4 voitures, adversaires tirés parmi les solos, un pure pursuit, un
  conducteur bruité et des copies figées du champion lui-même. Le score oscille, c'est
  normal en self-play ; seule la league contre des adversaires figés tranche.

## Ce que la Partie 2 montre

![points de contact sur 20 courses](docs/media/part2_contacts.png)

Les quatre solos ensemble : 496 steps de contact sur 20 courses, dont 274 dans les 60
premiers steps, au premier freinage. Le test discriminant est plus parlant encore : un
solo contre trois voitures lentes percute son voisin de grille au step 7, puis s'arrête
à une épingle qu'il passe à 9 m/s quand il est seul, simplement parce que les
adversaires, même à 30 m, activent des entrées du réseau qui n'ont jamais reçu de
gradient. Le LiDAR ne voit pas les voitures, et le MDP d'entraînement n'en contenait
pas.

## Refaire tourner

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install "numpy>=2" "numba>=0.65" scipy pillow pyyaml matplotlib tensorboard \
    "torch>=2" "onnx>=1.16,<2" onnxscript "onnxruntime>=1.19,<2" "gymnasium>=0.29" "stable-baselines3>=2.3"

python tools/smoke_env.py                                   # le simulateur tourne
python tools/verify_submission.py submission                # le rendu charge
python train.py --stage 1 --steps 3e6 --name essai          # ~6 min sur un M3 Pro
python export_onnx.py --ckpt runs/essai/best.zip --out submission/driver1
python tools/evaluate.py --submission submission/driver1 --maps example Budapest
python tools/part2_races.py --races 20                      # protocole Partie 2
python tools/league.py --races 20                           # champion contre les solos
```

Toujours avec `PYTHONDONTWRITEBYTECODE=1` quand on touche à `submission/`, sinon un
`__pycache__` s'y glisse. Sur une machine à 18 Go avec Chrome ouvert, 8 workers plutôt
que 10.

## Pièges rencontrés, pour ne pas les retrouver

- `simulation/gym/` est ramassé comme package `gym` vide et SB3 lit `gym.__version__`
  en sauvegardant : `env.py` bloque l'import.
- `set_map()` reconstruit le champ de distance LiDAR (200 ms) : changer de circuit à
  chaque `reset()` divise le débit par 8. On garde un circuit 8 épisodes par worker.
- Le schéma des adversaires du dry-run de `agent_loader` (`rel_x`, `active`) n'est pas
  celui du simulateur (`x_rel`, `status`). `features.py` lit les deux.
- IMS : progression qui alterne 1,0 / 0,0 après un tour, DNF garanti. Exclu.
- `--follow` de `viz_replay.py` plante avec plusieurs voitures (bug de l'outil fourni).
# CRASH-LEARN
# -CRASH-LEARN
# -CRASH-LEARN
# CRASH-LEARN
# CRASH-LEARN
# CRASH-LEARN
