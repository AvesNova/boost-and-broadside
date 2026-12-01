# Literature check: opponent-conditioned critic and an opponent-embedding auxiliary head

[V] verified by web search, [R] recalled and not verified (2026-12-02 check).

Idea: (1) the critic reads a learned embedding of the current opponent (league member, scripted
persona, self-play); (2) an auxiliary head on the shared trunk predicts that embedding under
stop-gradient, so the embedding is trained only by the critic and the trunk learns to recognise
the opponent from behaviour.

## Findings
- Opponent-conditioned critics exist: AlphaStar's value function reads privileged opponent
  information late, next to the LSTM output (Vinyals et al. 2019, Nature) [V; the late-fusion
  detail from secondary sources]; NeuPL conditions one network on the opponent mixture, transfer
  improving as the population grows (Liu et al., ICLR 2022, arXiv 2202.07415) [V]; BRExIt
  (arXiv 2206.00113) [V]. Baisero & Amato (AAMAS 2022, arXiv 2105.11674) [V]: a state-only critic is
  biased under partial observability; history plus extra information is unbiased. No paper found
  with a per-member embedding given only to the critic in PPO league training.
- Opponent modelling as an auxiliary task helps: DRON (He et al., ICML 2016) [R]; SOM (Raileanu et
  al., ICML 2018) [R]; Grover et al. (ICML 2018, arXiv 1806.06464) [V] policy embeddings from
  behaviour; Hernandez-Leal, Kartal & Taylor (AIIDE 2019, arXiv 1907.09597) [V] auxiliary
  opponent-action head stabilised A3C; LIAM (Papoudakis et al., NeurIPS 2021, arXiv 2006.09447) [V].
  No work found with a critic-trained embedding as a stop-gradient auxiliary target. Collapse:
  the target is defined by the critic's loss, so the usual BYOL/SPR collapse does not apply
  (Tang et al., ICML 2023, arXiv 2212.03319) [V].
- Privileged critics: separate full-state critic networks (Pinto et al. 2018 [R]; MAPPO, Yu et
  al. 2022 [R], critic inputs mattered a lot); PPG (Cobbe et al., ICML 2021 [R]): shared-trunk
  value training interferes, split value into its own phase. No direct early- vs late-fusion
  comparison found.
- Failure modes: the critic leans on identity (per-opponent mean return); moving targets for
  self-play; cold-start embeddings for new members; growing identity space; auxiliary loss
  scale drift dominating the trunk.

## Design advice
1. Embedding into the value head only; replace it with an "unknown" vector 20-30% of the time.
2. Normalised target (cosine loss or LayerNorm), small weight; a plain identity classifier as
   the control arm.
3. New snapshots start from their parent's embedding; scripted personas from their parameter
   vector.
4. Measure critic explained variance with and without, advantage variance, a linear probe of the
   trunk for identity, and transfer across team sizes.

Novelty: each half has precedents; the coupling (critic-trained embedding as the trunk's
stop-gradient target) was not found; a small new variant.
