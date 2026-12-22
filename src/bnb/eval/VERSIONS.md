# Evaluator versions

Numbers in `src/bnb/eval/versions.py`; change them only with `python -m bnb.eval versions`.
`inference`: how a network agent acts (src/bnb/model, src/bnb/eval/runner.py). `game`: what decides a
game (src/bnb/game, src/bnb/scripted, src/bnb/contract.py). Lines of "no behaviour change" keep the number
and record the new source hash.

| kind | version | commit | reason |
| --- | --- | --- | --- |
| inference | 1 | bbdb02f7 | the merged tree of origin/core defines version 1 |
| game | 1 | bbdb02f7 | the merged tree of origin/core defines version 1 |
| inference | 1 | 23d3a65c | inference hashes 4325a5960d35 and 4f63cd103068 (the hash-derived ids before version numbers) are acknowledged equivalent to version 1; `migrate --alias` merges their agents into the version-1 ids and keeps every game. Evidence: the same checkpoints under different identities scored consistently within sampling noise (82/78/26/18 comparisons at 1v1/4v4/16v16/64v64; 2/4/2/4 beyond 2 sigma; rms z 0.8-1.4) |
| inference | 1 | f2eb613e | no behaviour change: Optional explicit capacity, tick cutoff and streaming completion reports for evaluation batches |
| inference | 1 | 50f68630 | no behaviour change: game_token and globals_in_ships settings; at their defaults the model is unchanged (bitwise equal outputs against core on a fixed input and on a rated checkpoint) |
| inference | 1 | 84719819 | no behaviour change: no behaviour change: temporal setting; at its default the model is unchanged (bitwise equal outputs against core on a fixed input, rotary and body frame; the same state-dict keys) |
| inference | 1 | d7e31892 | no behaviour change: packed games (off by default) and the cross-token default; unpacked games and every checkpoint's outputs bitwise equal at f6e63ed7 vs HEAD on fixed inputs |
| game | 1 | d7e31892 | no behaviour change: packed games (off by default) and the cross-token default; unpacked games and every checkpoint's outputs bitwise equal at f6e63ed7 vs HEAD on fixed inputs |
| inference | 1 | a5c648f8 | no behaviour change: optional heads (enemy action, fate, hits and shield over a horizon, angle column), all off by default; at the defaults the weights, state-dict keys and sequence and step outputs are bitwise equal at d6f2c8f vs HEAD on a fixed input, with and without longer horizons |
| inference | 1 | 83f9a797 | no behaviour change: angle column derived from the switch (ModelConfig.motion_columns), the next_state_columns field unchanged; at the defaults the weights, state-dict keys, sequence and step outputs and the loss, its measures, parts and gradients are bitwise equal at d6f2c8f vs HEAD on fixed inputs, with and without longer horizons |
| inference | 1 | 085d6d9f | no behaviour change: Rating startup (085d6d9f): dynamic compiles fold Python floats into the graph (specialize_float) and a one-row scripted table is padded to two rows that are never read; same games and actions up to float rounding |
| game | 1 | 085d6d9f | no behaviour change: Rating startup (085d6d9f): dynamic compiles fold Python floats into the graph (specialize_float) and a one-row scripted table is padded to two rows that are never read; same games and actions up to float rounding |
| inference | 1 | 143e8368 | no behaviour change: Nearest-ship attention option (ModelConfig.ship_attention_nearest, off by default; nearest=A,E agent spec): with it off the outputs are bitwise those of before |
| inference | 1 | eefff2b8 | no behaviour change: Five reward levels: contract level names split (damage -> damage_dealt/damage_taken, kill_death -> kill/death); policy docstring. No game or inference behaviour change. |
| game | 1 | eefff2b8 | no behaviour change: Five reward levels: contract level names split (damage -> damage_dealt/damage_taken, kill_death -> kill/death); policy docstring. No game or inference behaviour change. |
| inference | 1 | f23315a0 | no behaviour change: Aggression dial input (ModelConfig.aggression_input, off by default; aggression=A agent spec): with it off the outputs are bitwise those of before; contract adds the gain and payment level names |
| game | 1 | f23315a0 | no behaviour change: Aggression dial input (ModelConfig.aggression_input, off by default; aggression=A agent spec): with it off the outputs are bitwise those of before; contract adds the gain and payment level names |
| game | 1 | 4633ea8b | no behaviour change: the package renamed lean to bnb (names, comments and paths only; equal rollouts) |
| inference | 1 | dab5d560 | no behaviour change: aggression levels as an input of the policy (91bd9e01): off by default; default and dial networks give identical rollouts before and after |
| inference | 1 | deafa9d5 | no behaviour change: Settings that no recorded run changed, unused names and comments removed. 45 short training runs (one per recorded configuration: every checkpoint tensor bit-for-bit equal before and after). |
| game | 1 | deafa9d5 | no behaviour change: Settings that no recorded run changed, unused names and comments removed. 45 short training runs (one per recorded configuration: every checkpoint tensor bit-for-bit equal before and after). |
| inference | 1 | d8759efa | no behaviour change: Comments only. |
| inference | 1 | 3fef749e | no behaviour change: Two copies of the scripted ship's look at team-mates in its line of fire joined into one function; comments. The scripted tests and 45 short training runs give the same results bit for bit. |
| game | 1 | 3fef749e | no behaviour change: Two copies of the scripted ship's look at team-mates in its line of fire joined into one function; comments. The scripted tests and 45 short training runs give the same results bit for bit. |
