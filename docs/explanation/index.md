---
covers: []
---

# Explanation

How each part of the game and of the training code works, and why it is built that way.
Each page is written against the code and names the files it covers at the top. For the
exact signature of a function, follow its link into the [reference](../reference/index.md);
for what was tried and dropped, see [Lessons learned](../lessons/index.md).

| Page | What it explains |
|---|---|
| [Architecture](architecture.md) | the packages, what imports what, and the data that passes between them |
| [The game: state and tick](game-tick.md) | the packed state, the order of one tick, the bullet ring, shields, the zone and how a match ends |
| [Flight, guns and sight](flight-guns-sight.md) | the ship card, the flight model, the fields, hits and collisions, fog |
| [Observations and actions](observations-and-actions.md) | what an agent can do and what one team sees |
| [The scripted opponent](scripted-opponent.md) | the look-ahead agent that is the yardstick, the teacher and a league member |
| [The model](model.md) | tokens, position, attention across ships, memory along time, the heads |
| [Learning](learning.md) | behaviour cloning, then PPO: the rollout, rewards, returns, the loss, checkpoints |
| [The league](league.md) | the opponents of reinforcement learning, how they are sampled and how they are held |
| [Evaluation](evaluation.md) | the store of games, the versions that tie games together, the runner, the rating model and the planner |
| [Experiments and run codes](experiments-and-run-codes.md) | how a run is named by its settings, and how a matrix of arms and seeds is run and analysed |
| [The viewer](viewer.md) | the match and its frames, the game process, branching, replays, overlays, tuning |
