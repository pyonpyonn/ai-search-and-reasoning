# AI Search and Reasoning

[Read the report](SearchReport.pdf) · [Open the notebook](SearchLab.ipynb) · [Watch the demo](SearchDemo.mp4) · [Download the project ZIP](SearchProject.zip)

How much work can a search algorithm avoid while still finding the shortest route? This project compares four search strategies on 100 mazes, finds the minimum number of colours for a South American map, and examines how NASA’s Perseverance rover chose routes through the Snowdrift Peak boulder field.

The [1 min 55 sec demo](SearchDemo.mp4) uses the Mike Mills – Natural Conversations voice from ElevenLabs (Eleven v4). Captions are visible throughout. The [demo guide](DemoGuide.txt) includes timestamps, a transcript and prompts for presenting the project live.

## Run in Google Colab

1. Open [SearchLab.ipynb](SearchLab.ipynb) and download the raw file while signed in to GitHub.
2. Go to [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook** and select the downloaded file.
3. Use a fresh Python runtime and choose **Runtime → Run all**. A CPU is sufficient. The notebook includes the map data and generates its own mazes.
4. Look for **All checks passed** and three figures. Open **Files → results** to save any outputs before the session ends.

The final cell uses seed 72. Change it to 9 to inspect the report’s example. This cell leaves the saved experiment files intact. The notebook includes saved outputs from the local reference run.

## Run locally

Use Python 3.12 and Git. Clone the private repository with an account that has access. Alternatively, use **Code → Download ZIP**, extract it, and open the extracted folder. If you downloaded a ZIP, skip the two Git setup commands below.

```sh
git clone https://github.com/pyonpyonn/ai-search-and-reasoning.git
cd ai-search-and-reasoning
```

The program writes to a folder called `results` under the current working directory. These commands run it inside `local-run` so that the reference files in this repository stay unchanged.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path local-run | Out-Null
Push-Location local-run
..\.venv\Scripts\python.exe ..\search_lab.py
Pop-Location
```

### macOS or Linux

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p local-run
(cd local-run && ../.venv/bin/python ../search_lab.py)
```

Open `local-run/results/paths.png` and `local-run/results/map4.png` after the checks pass. Rerunning the same commands replaces the generated files in `local-run/results`. The reference run used Python 3.12.14, NumPy 2.3.5 and Pillow 13.0.0 on Windows 11. Leave Python assertions enabled for validation.

## What to expect

### Maze search

Each 10 × 12 maze contains 12 walls. The start and goal are fixed. The generator varies the wall positions using seeds 0–99. Each algorithm sees the same grids.

| Search method | Shortest routes | Median steps | Median cells expanded |
| --- | ---: | ---: | ---: |
| Breadth first search | 100 / 100 | 16 | 103 |
| Depth first search | 0 / 100 | 50 | 70 |
| A* with lower remaining distance first | 100 / 100 | 16 | 17 |
| A* with first-in, first-out ties | 100 / 100 | 16 | 66 |

Both A* variants use Manhattan distance. Changing how they order equal priorities changed the work required to find a shortest route. On seed 9, BFS and A* found a route in 18 moves. DFS took 62.

![Routes on the same maze for BFS, DFS and two A-star tie rules](results/paths.png)

### Map colouring

The solver assigns colours to 13 regions linked by 25 land borders. It compares fixed order, minimum remaining values (MRV), degree tie breaking and forward checking. With three colours, MRV reduced the failed search from 225 trials to 15. Four colours suffice because the solver finds a valid assignment. Argentina, Bolivia, Brazil and Paraguay all border one another, so no solution can use fewer than four.

![Four-colour solution for mainland South America with a numbered key](results/map4.png)

The five-colour run produced the same map because the solver found a complete assignment before it needed the fifth colour. The outlines are simplified for this experiment. The [report](SearchReport.pdf) cites the UN map and the sources for the rover case study.

## Verify the results

[search_lab.py](search_lab.py) checks paths against an independent distance calculation, isolates the goal in a separate negative control and validates every successful map colouring. Compare path lengths and expansion counts across machines. Timings in microseconds depend on the environment.

For an additional independent check, run [verify_extra.py](verify_extra.py) from the repository root. It reads the **committed** results, checks all 400 maze routes with NetworkX, inspects the map graph and exercises another 1,000 maze seeds. These extra seeds are excluded from the tables in the report.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m pip install networkx
.\.venv\Scripts\python.exe verify_extra.py
```

**macOS or Linux**

```sh
.venv/bin/python -m pip install networkx
.venv/bin/python verify_extra.py
```

The last line should read `1000 additional seeds passed, excluded from reported results`.

## Files and data

| Contents | Files |
| --- | --- |
| Python implementation and dependencies | [Program](search_lab.py) · [Requirements](requirements.txt) · [Extra checks](verify_extra.py) |
| Notebook and written work | [Notebook](SearchLab.ipynb) · [PDF with code appendix](SearchReport.pdf) · [Editable Word report](SearchReport.docx) |
| Demonstration | [Video with ElevenLabs narration](SearchDemo.mp4) · [Timed captions](SearchDemo.srt) · [Transcript and live demo prompts](DemoGuide.txt) |
| Example maze | [NumPy array](results/saved_maze.npy) · [Text grid](results/saved_maze.txt) |
| Search results | [400 runs](results/mazes.csv) · [Route comparison](results/paths.png) · [Expansion distribution](results/expansions.png) |
| Colouring results | [12 configurations](results/colouring.csv) · [Eight assignments](results/assignments.csv) · [Borders](results/borders.csv) |
| Geographic figures | [Four colours available](results/map4.png) · [Five colours available](results/map5.png) |
| Project archive | [SearchProject.zip](SearchProject.zip) includes the program, notebook, reference results, report, demo, captions and instructions. |

The grid uses `0` for open space, `1` for walls, `2` for the start and `3` for the goal. The maze CSV counts moves and excludes the goal from expansions. In the colouring CSV, a trial assigns a legal value, an undo retracts it, and a cut means forward checking stopped a branch immediately. A failed run records zero colours used.

