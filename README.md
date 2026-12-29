# Aero design copilot

![Tests](https://github.com/MichaelForsyth2000/aero-design-copilot/actions/workflows/tests.yml/badge.svg)

An AI that predicts the air pushing on a car or a wing, says how sure it is, and searches for shapes with less drag.

**[Try it in your browser](https://michaelforsyth2000.github.io/aero-design-copilot/)**, with nothing to install. The models run on your own computer.

![The dashboard with a car, its predicted pressure and drag, and the simulated cars it learnt from](figures/dashboard_car.png)

A proper airflow simulation can take hours, so engineering companies train AI on past simulations to get an answer straight away. I wanted to know when that answer can be trusted. The hard case is the one a designer cares about most: when you ask the AI to find the lowest drag, it also goes looking for its own mistakes. So I hid the best designs from it, simulated the wings it chose, and wrote down where it went wrong.

## What I found

1. **The model looks better on random tests than it is.** On random cars its drag was typically off by 0.0095. On the 100 lowest-drag cars, with none like them in training, that rose to 0.0163, and it guessed too high for 95 of them.
2. **The simple model beat the neural network where it mattered.** A 3D transformer matched it on random cars, but couldn't put the hidden low-drag cars in order at all. I use the simple model for drag, and the network for the pressure on the surface.
3. **A 90% range isn't always 90%.** Mine held the simulated drag for 94% of random cars but only 43% of the highest-drag ones. The dashboard says so next to the number.
4. **The redesigned wing has about half the drag**, with the same lift, and I simulated it to check: 159.6 counts down to 77.2. Friction is left out, so the saving on total drag would be smaller.
5. **An older method is still better value for one wing.** The adjoint method reached the same drag as the AI search in about half the computing time, and did it from every start.
6. **The AI pays off when you ask it a lot of questions.** A prediction takes under a millisecond. But the cars it learnt from would cost roughly $264,000 to simulate at list prices, by my estimate.

The methods, the reasons behind my decisions, a model card and the references are in the [full report](docs/report.md).

![Three searches with each method. The adjoint method gets below 80 counts sooner](figures/adjoint.png)

## What it does

- **Cars:** six sliders change the shape. You get drag, lift, a range for both, and the pressure on the surface. One button searches for a car with less drag and the same space inside.
- **Your own shape:** open an STL or STEP file and see its pressure and drag. It warns you if the shape is unlike the cars it learnt from.
- **Wings:** compare the plain wing with the redesigned ones, slice through them, and replay the search.
- **Chat:** ask for a car in plain English. Claude has to call my models for every number, and a check looks up each number it writes. It got 31 of 32 test questions right with no made-up numbers.
- **Your own simulations:** give it a table of results and it tells you whether a model trained on them is good enough to trust.

The browser version leaves out the chat, which needs a private key, and STEP files.

![Smoke flowing over the lowest-drag and highest-drag simulated cars](figures/airflow.gif)

## Run it with Docker

You need Docker and about 7 GB of disk space.

```bash
git clone https://github.com/MichaelForsyth2000/aero-design-copilot.git
cd aero-design-copilot
cp .env.example .env      # then open .env and choose a password
docker compose up --build
```

Open http://localhost:8001 and log in as `aero`. The [deployment guide](docs/deployment.md) covers sharing it with a team and running the simulations on another machine.

## Run it with Python

You need Python 3.12 or newer. This works straight away, because the wing results are in the repository:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[app,dev,ml]"
python3 scripts/train_on_your_data.py --example wings
```

To repeat the car results, download the simulations first. That's 40 GB, though only a small sample of each car is kept:

```bash
python3 scripts/download_cars.py
python3 scripts/run_simple_models.py
python3 scripts/train_network.py
```

To run your own wing simulations you also need Docker for SU2, the flow solver:

```bash
docker build -t aero-su2 -f docker/su2.Dockerfile docker
python3 scripts/check_su2.py
python3 scripts/smart_search.py
```

To work on the dashboard, run these in two terminals:

```bash
uvicorn --factory aero_copilot.api:make_app
cd dashboard && npm install && npm run dev
```

## Train it on your own simulations

Make a CSV with one row per design: the numbers that describe it, and the result. You need at least 30 designs.

```bash
python3 scripts/train_on_your_data.py my_runs.csv --inputs length width angle --predict drag
```

It hides designs in four ways, including the best and the worst ones, and answers YES, PARTLY or NOT YET. On my own wings it says PARTLY, because it's unreliable on high-drag and unusual wings.

## What each file does

<details>
<summary>Show the files</summary>

**The package, `src/aero_copilot/`**

| File | What it does |
|---|---|
| `cars.py`, `surface.py` | Load the car simulations, and work out drag and lift from a surface |
| `shape.py` | Builds a 3D car from six sizes |
| `simple_models.py` | The models that only see the sizes, including the one I use for drag |
| `network.py`, `training.py` | The 3D neural network that predicts pressure, and how it's trained |
| `trust.py` | Puts a range around each prediction and warns about unusual shapes |
| `optimise.py` | Searches for a lower-drag car |
| `car_model.py` | Brings the car models together for the dashboard and the chat |
| `airflow.py` | The moving air on a slice around a simulated car |
| `upload.py`, `export.py` | Read STL and STEP files, and save them |
| `su2.py` | Runs flow simulations and reads the results |
| `wing.py` | Builds the wing and the mesh around it |
| `wing_search.py` | Chooses which wing to simulate next |
| `adjoint.py` | Works out how each design number changes the drag |
| `copilot.py` | The chat, and the check on every number it writes |
| `own_data.py`, `cost.py` | Test a model on someone else's data, and compare its cost with simulating |
| `api.py`, `login.py` | The server behind the dashboard, and its password |
| `simulator.py`, `remote.py` | Run simulations on another computer |
| `plotting.py` | One look for every graph |

**Scripts, `scripts/`**

| File | What it does |
|---|---|
| `download_cars.py`, `check_cars.py`, `check_shapes.py` | Get the cars and check them |
| `run_simple_models.py`, `train_network.py`, `compare_models.py` | Train and compare the models |
| `check_ranges.py` | Counts how often the ranges are right |
| `optimise_car.py` | Tests the car search on cars that were simulated |
| `check_su2.py`, `check_mesh.py` | Compare SU2 with a wind tunnel, and test the mesh |
| `optimise_wing.py`, `smart_search.py`, `compare_adjoint.py` | Three ways to improve the wing |
| `check_copilot.py` | Asks the chat 32 questions with known answers |
| `train_on_your_data.py`, `compare_cost.py` | Your own data, and what the AI costs |
| `animate_airflow.py` | Makes the smoke animation |
| `export_car_model.py`, `export_wings.py` | Save the models and wings for the browser version |
| `check_docker.py` | Checks the containers, with one real simulation |

**Everything else**

| Folder | What's in it |
|---|---|
| `dashboard/` | The page, in React and TypeScript. `src/browser/` runs the models without a server |
| `docker/`, `compose.yaml` | The containers for the dashboard, the simulations and HTTPS |
| `tests/` | The Python tests. The TypeScript tests sit beside the code they check |
| `results/`, `figures/`, `designs/` | Every result as a CSV, the graphs, and the new shapes as STL and STEP files |
| `docs/` | The report and the deployment guide |

</details>

## Tests

Every push runs the Python tests on two versions of Python, the TypeScript tests, and both builds of the page. It also starts the containers, sends a real wing simulation through them and checks the drag. To run the tests yourself:

```bash
pytest
cd dashboard && npm test
```

## What it can't do

- The cars are Ahmed bodies: simple blocks with a sloped back, and no wheels or mirrors. It can't predict a real road car. If you open one, you get a warning and a number not to rely on.
- The new low-drag car hasn't been simulated. Simulations like the ones it learnt from are too heavy for my computer.
- The wing simulations leave out friction, and there's only a wing, not a whole aircraft. Its structure isn't designed.

## Data and licences

My code is under the [MIT licence](LICENSE).

The car simulations are [AhmedML](https://huggingface.co/datasets/neashton/ahmedml) by Ashton, Maddix, Gundry and Shabestari, under CC BY-SA 4.0. Files here that are made from them are shared under the same licence: the models in `models/` and `dashboard/public/model/`, the car results, and the pictures of the cars.

The wind tunnel test uses a mesh from the [SU2 tutorials](https://github.com/su2code/Tutorials) (LGPL 2.1) and measurements from a public copy of [NASA's Turbulence Modeling Resource](https://github.com/crumsey/turbmodels). The scripts download both, and neither is stored here.
