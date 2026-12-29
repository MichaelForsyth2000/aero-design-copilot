# Running it privately

This guide covers running the dashboard on one computer, sharing it with a team, and giving the simulations a machine of their own. Everything stays on computers you control, except the two things listed under [What leaves the computer](#what-leaves-the-computer).

There are two servers, and each has its own Docker image:

| Server | What it does | What it needs |
|---|---|---|
| `dashboard` | Shows the page and runs the AI models | 2 cores and 2 GB of memory |
| `simulator` | Runs SU2, one simulation after another if there aren't enough cores | As many cores as you can give it |

## On one computer

You need Docker and a copy of this repository.

```
cp .env.example .env
```

Open `.env` and choose a password of at least 12 characters. Add a Claude API key as well if you want the chat. Then start everything:

```
docker compose up --build
```

The first build downloads about 1.5 GB and needs about 7 GB of disk space, so it takes a few minutes. When it's ready, open http://localhost:8001 and log in with the name `aero` and your password. Press Ctrl+C to stop it. To keep it running in the background, add `-d`, and use `docker compose down` to stop it.

At this point only your own computer can open either server.

## A separate machine for simulations

Simulations use every core for as long as they run, so it helps to move them off the computer people are working on. On the simulation machine, copy the repository, use the same password in `.env`, and start only that server:

```
docker compose up --build -d simulator
```

It only listens to its own machine. Rather than opening it to the network, connect to it over SSH from the computer where you run the scripts:

```
ssh -N -L 9002:localhost:8002 you@simulation-machine
```

Leave that open. In another terminal, tell the scripts where to send their simulations:

```
export AERO_SIMULATOR=http://localhost:9002
read -s AERO_PASSWORD && export AERO_PASSWORD
python3 scripts/smart_search.py --cores 32
```

`read -s` waits for you to type the password without showing it or saving it in your terminal's history. Every wing script works this way without any changes. The meshes go over, SU2 runs there, and the results come back to the usual folders. Run `unset AERO_SIMULATOR` to go back to simulating on your own computer.

If several people send simulations at once, they wait in a queue until enough cores are free. `AERO_CORES` in `.env` limits how many cores the server uses.

## Sharing the dashboard with a team

The login sends the password with every request, so other computers must only reach it over HTTPS. A third server, Caddy, adds that. Put the machine's name in `.env`:

```
AERO_SITE=aero.example.internal
```

Then start it with the `shared` profile, and open `https://aero.example.internal`:

```
docker compose --profile shared up --build -d
```

By default Caddy makes its own certificate, and browsers will warn about it because they don't know who signed it. Most companies have their own certificates. Put the two files in a folder called `certificates`, and add this line to `.env`:

```
AERO_CERTIFICATE=/certificates/site.pem /certificates/site.key
```

Everyone shares one password here, which suits a small team. A company would normally put the dashboard behind its own single sign-on instead, so that people can be added and removed one at a time and there is a record of who logged in. This project doesn't do that.

## Using your own simulations

The AI in the dashboard only knows the simulated cars and wings in this project. To train a model on your own table of results and see whether it's good enough to trust:

```
docker compose run --rm --no-deps -v "$PWD/mine:/mine" -w /mine dashboard \
    python /app/scripts/train_on_your_data.py runs.csv --inputs length width angle --predict drag
```

Put `runs.csv` in a folder called `mine` first. The report and the graph are saved in the same folder.

## What leaves the computer

- **Chat messages go to Anthropic**, along with the sizes and predicted drag of the design on the screen. Leave out `ANTHROPIC_API_KEY` to turn the chat off.
- **Airflow slices come from Hugging Face** the first time someone plays the airflow for a car. The request says which car, and nothing else.

Predictions, searches, uploaded files and simulations all stay on your own machines. Uploaded files are read, used and then forgotten. They aren't saved.

## How it's protected

- Every page and every request needs the password, apart from a health check that only says the server is running.
- Neither server starts under Docker without a password of at least 12 characters.
- Both run as an ordinary user with no special permissions, and can't change their own program files.
- The simulation server only accepts SU2's own kinds of file, and only runs SU2.
- `.env` is ignored by Git and is never copied into an image.

Nobody has tested this for security professionally. Before putting it on a company network, ask the people who look after that network to check it, and don't put it on the open internet.

## If something goes wrong

| What you see | What to do |
|---|---|
| `Choose a password of 12 characters or more` | `.env` is missing, or `AERO_PASSWORD` is empty |
| `port is already allocated` | Something else uses 8001 or 8002. Set `AERO_PORT` or `AERO_SIMULATOR_PORT` in `.env` to another number |
| `The simulation computer refused the password` | `AERO_PASSWORD` in your terminal is different from the one on that machine |
| `Cannot reach the simulation computer` | Check that the SSH window is still open and that `docker compose ps` says `simulator` is healthy |
| The chat says it needs an API key | Add `ANTHROPIC_API_KEY` to `.env`, then run `docker compose up -d` again |
