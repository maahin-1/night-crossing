# Decision rules and experiment design

The simulator uses ten synthetic profiles. Their trait averages and action weights live in `configs/policy.yaml`. Agents observe local threat, ambiguity, crew guidance, crowding, known kin separation, nearby need, perceived access, and stress. The engine masks infeasible choices, samples the local policy, and resolves the resulting actions together. An agent?s independent decision stream does not remove interactions through the shared world.

The live countdown increases perceived threat and uncertainty. Stress tolerance moderates the stress update. The recorded Jev mock gives one passenger up to six decisions using injected mock transport. The 100-world experiment uses the local policy. The simulator does not infer personalities for historical passengers.
