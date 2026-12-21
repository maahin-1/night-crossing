# Night Crossing

![Looping Night Crossing walkthrough showing the redesigned pixel deck interface, passenger name tags, action markers, and manifest inspector](docs/media/night-crossing-interface-walkthrough.gif)

The demo shows a live evacuation on the redesigned pixel deck with passenger name tags, action markers, and the manifest inspector, then switches to a no-confrontation scenario. [Open the full resolution MP4](https://github.com/maahin-1/night-crossing/raw/refs/heads/main/docs/media/night-crossing-interface-walkthrough.mp4).

Night Crossing is a Titanic inspired pixel art evacuation simulator. Ten fictional personality types compete for scarce lifeboat seats. You choose the passenger roster and evacuation rules, watch decisions unfold in the browser, then rewind to see who boarded and why.

## Experiment summary

We ran **100 simulated evacuations** with **1,080 passenger outcomes**, using **20 matched seeds per condition** and the local decision policy. Each baseline world contained one passenger from each of the ten personality types. Passenger placement rotated between seeds. Each agent had a separate decision stream and interacted with the others through the same ship, queues, and lifeboats.

1. **Baseline.** Ten passengers, five seats, and a sinking deadline of 40 ticks. **100 of 200** reached safety.
2. **Fewer seats.** Three seats instead of five. **60 of 200** reached safety.
3. **Larger crowd.** Fourteen passengers and five seats. **100 of 280** reached safety.
4. **Shorter deadline.** The ship sank at tick 25. **100 of 200** reached safety, with a different survivor mix in **2 of 20** matched worlds.
5. **Delayed boarding.** The boats opened at tick 14. **100 of 200** reached safety, with a different survivor mix in **19 of 20** matched worlds.

Every seat filled in these runs. Timing changes were much more visible in **who survived** than in the total count.

## How the personality tests worked

The profiles vary in self preservation, attachment to family, willingness to help, responsiveness to crew, conformity, stress tolerance, and decisiveness. Three optional profiles also model rule disregard, imposing costs on others, or escalation under threat.

To test those traits, the simulator changes available seats, crowd size, and time pressure, then records choices such as moving, helping, following, waiting, or boarding. The browser shows current cues and choices. The experiment files report peak stress, actions, and final outcomes for each passenger.

In the baseline, the **ruthless self preserver** reached safety in **17 of 20** runs, the **authority follower** in **14 of 20**, and the **crowd follower** in **3 of 20**. The **opportunistic rule breaker** led with fewer seats at **11 of 20**. The **self preserver** led in the larger crowd at **16 of 28**. These are descriptive results for fictional agents under the specified rules. They do not establish how real Titanic passengers behaved or diagnose human personalities.

See the [full experiment report](docs/results/report.md), [personality breakdown](docs/results/by_personality.csv), and [decision rules](docs/model.md).

## Run the live dashboard

Use Python 3.11. From the project folder:

```sh
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Then run:

```sh
python -m pip install -e ".[dev]"
python -m src.game_server
```

Open [the local dashboard](http://127.0.0.1:8780/). Choose **Live simulation**, set the passenger count, seat capacity, and sinking deadline, and expand **Passenger personalities** to assign the roster. Click **New run**, then **Play**. Select a passenger to see their stress, perceived threat and uncertainty, action probabilities, and the result of their latest action. Pause, step, or scrub the timeline to compare decisions.

## Verify the results

```sh
python -m pytest -q
python -m src.run_pixel_experiments --output-dir outputs/reproduction
```

Compare the regenerated `worlds.csv`, `passengers.csv`, `by_personality.csv`, and `outcomes.csv` with the copies in [the recorded results folder](docs/results/). The [protocol](docs/results/protocol.json) records the seeds, roster order, scenario settings, and policy.

## Questions

**Can I run it offline?** Yes. The dashboard and experiments use the local decision policy and work without credentials. The recorded replay mode also offers an offline Jev mock.

**Can I reproduce an evacuation?** Use the same seed, roster, seat count, deadline, and scenario. The experiment runner records those settings with the outcomes.

**What does a higher survival count mean?** It means that profile reached safety more often under those simulator settings. It is a hypothesis to retest across other seeds, rosters, and scenarios.

See [contribution notes](CONTRIBUTING.md) and the [security policy](SECURITY.md).
