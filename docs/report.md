# Aero design copilot: full report

This is the long version of the [README](../README.md). It covers how each part works, what I found, why I made the choices I did, and what I'd warn someone about before they used it.

**Contents:** [The question](#the-question) · [Cars](#cars) · [Wings](#wings) · [The dashboard](#the-dashboard) · [The chat](#the-chat) · [Your own simulations](#your-own-simulations) · [What it costs](#what-it-costs) · [Design decisions](#design-decisions) · [What I learnt](#what-i-learnt) · [Limits](#limits) · [Model card](#model-card) · [References](#references)

## The question

Simulating the air around a car or a wing is slow. Companies now train AI on the simulations they already have, so that a new shape gets an answer in under a second instead of hours. An engineer can then try thousands of shapes, or let a search do it.

That search is where it gets risky. A search for low drag picks the shape with the lowest *predicted* drag, and the prediction can be low because the shape is good or because the model is wrong. The harder you search, the more often you land on a mistake. This is a known problem. ShapeBench [1], a recent benchmark for this kind of search, reports it too.

So my question was: **when a search hunts for low drag, is the AI still right?** To find out, I tested every model on designs unlike the ones it had learnt from, as well as on random ones. For the wing, I also simulated the designs it chose.

Drag and lift here are coefficients, which take out the effect of size and speed. Wing drag is small, so it's given in counts, where one count is 0.0001. "Typical error" always means the average size of the error.

## Cars

### The data

AhmedML [2] is a public set of 500 car simulations by Ashton and others. The cars are Ahmed bodies [3], a simple car-shaped block that researchers have used since 1984. Six sizes set the shape: length, height, width, how rounded the nose is, and the length and drop of the slope at the back. The authors didn't publish the sizes of car 500, so I use 499.

Each surface file is about 80 MB. My script downloads them a few at a time, works out the drag and lift again to check against the published values, keeps 32,768 points from each car, and deletes the original.

![A low, a middle and a high drag car from the data](../figures/example_cars.png)

### The four tests

I used the four ways of splitting the data that come with AhmedML. Each has its own hidden cars:

| Test | Hidden cars | Why it matters |
|---|---|---|
| Random cars | 50 | What most people report |
| Unusual shapes | 100 | A designer trying something new |
| Highest-drag cars | 100 | Results the model has never seen |
| Lowest-drag cars | 100 | What a search for low drag is after |

The last one matters most to me. The model has never seen a car that good, so it's like asking for a design better than anything you have.

### Simple models

These only see the measurements, not the 3D surface. "Smooth curve" is a Gaussian process [4], which draws a smooth surface through the simulated cars and is less sure further away from them.

| Typical error in drag | Random | Unusual | Highest drag | Lowest drag |
|---|---|---|---|---|
| Always guess the average | 0.0428 | 0.0605 | 0.1110 | 0.0947 |
| Straight line | 0.0182 | 0.0260 | 0.0559 | 0.0271 |
| Trees | 0.0150 | 0.0200 | 0.0669 | 0.0437 |
| **Smooth curve** | **0.0095** | **0.0165** | **0.0407** | **0.0163** |

The smooth curve won all four. On the lowest-drag cars it guessed too high for 95 out of 100, because it had only seen worse cars and leaned towards them. That's a fairly safe way to be wrong, since it doesn't promise a saving that isn't there. It also put the hidden cars in roughly the right order, with a ranking score of 0.70 where 1 is perfect. A search only needs the order.

![The smooth curve guesses too high for almost all of the hidden low-drag cars](../figures/simple_model_drag.png)

### The 3D neural network

The simple models can only describe cars with those six sizes. The network reads points on the surface instead, so it can take other shapes, and it predicts the pressure and friction at each one as well as the total drag and lift.

It follows Transolver [5]. Comparing every surface point with every other would be far too slow, so the points are sorted into a small number of learned groups, the groups swap information, and each point reads the result back. I also mirrored cars left to right during training, which gives twice as many for free. Each test trained on 350 or 400 cars, with 20,000 steps.

| Network | Random | Unusual | Highest drag | Lowest drag |
|---|---|---|---|---|
| Typical error in drag | 0.0102 | 0.0159 | 0.0615 | 0.0265 |
| Ranking score for drag | 0.94 | 0.94 | -0.36 | 0.00 |
| Error in surface pressure | 4.9% | 5.3% | 11.8% | 6.1% |

On random cars and unusual shapes it's about as good as the smooth curve on drag. On the hidden low-drag cars its ranking score is zero, so a search using it might as well pick at random. Its pressure map is still good there, off by about 6%.

I expected the network to win, because it sees so much more. With 499 cars and six sizes there isn't enough variety for that to help. So the smooth curve gives the drag and lift, and the network gives the pressure.

![The network matches the simple model on random cars and falls behind on extreme ones](../figures/network_vs_simple.png)

### How sure is it?

Each prediction comes with a range that aims to hold the simulated value 90% of the time. I take the curve's own uncertainty and stretch it until it would have covered 90% of the training cars, with each car left out in turn. Setting ranges from past misses like this is called conformal prediction [6].

| Share inside the 90% range | Random | Unusual | Highest drag | Lowest drag |
|---|---|---|---|---|
| Drag | 94% | 82% | **43%** | 96% |
| Lift | 92% | 81% | **56%** | 99% |

The promise only holds for cars like the training ones, and the highest-drag cars aren't. There's also a warning for shapes far from any simulated car. It helps with unusual shapes, but it didn't pick out the misses on high-drag cars. Their sizes look ordinary, and it's the airflow that's different.

![The ranges hold for random cars but not for the highest-drag cars](../figures/error_ranges.png)

### Searching for a better car

Without a rule, a search for low drag mostly shrinks the car. So the new car has to have at least as much space inside as the one you started with. The search also goes by the top of the range, not the middle, so a wild guess isn't rewarded.

To test it, I gave a model that had never seen the 100 best cars nine different amounts of space, and asked it to pick the best simulated car for each. In all nine, the right answer was one of the hidden cars.

- It picked the best one in 4 of the 9.
- It was within 0.01 of the best in 7 of the 9.
- The simulated drag was inside its range in all 9.

In the other two, its pick had 0.05 more drag than the best car. When it can design any car it likes, it takes the middle car from 0.322 to a predicted 0.196, with a range of 0.167 to 0.224. **Nobody has simulated that car.** The original simulations each needed the equivalent of a 96-core computer for 184 hours, so I couldn't.

![The model picks one of the best cars at most sizes](../figures/optimised_cars.png)

## Wings

I couldn't check a new car, so I added something I could check. A wing without friction takes about 20 seconds to simulate on my Mac, so every wing the AI suggests can be simulated.

### Checking the flow solver first

SU2 [7] is an open-source flow solver from Stanford. Before trusting it with my own wing, I simulated the ONERA M6, a wing that was measured in a wind tunnel in the 1970s [8].

| ONERA M6 | My simulation | NASA's, with friction |
|---|---|---|
| Lift | 0.2869 | 0.2695 |
| Drag from pressure | 0.0121 | 0.0117 |

The pressures were typically within 0.02 to 0.03 of the wind tunnel on the lower side and 0.04 to 0.09 on the upper side. The shock wave sits slightly too far back near the root, because I leave out friction.

![Simulated pressures against the wind tunnel at four places along the wing](../figures/onera_m6.png)

### My own wing and its mesh

The wing has roughly the proportions of a short-haul airliner's. It's 34 m from tip to tip, flying at 0.78 times the speed of sound. Every version makes the same lift. The mesh, which splits the air into small cells, is made by formula instead of by a meshing program, so a small change to the wing only moves the points slightly. That matters when you're comparing two nearly identical designs.

A finer mesh should give a better answer, until it stops changing. I simulated a plain wing and a twisted one on four meshes with two ways of solving the flow:

| Mesh points | Plain wing, JST | Plain wing, Roe | Saving from twist, JST | Saving from twist, Roe |
|---|---|---|---|---|
| 75,000 | 159.6 | 183.3 | 6.0 | 7.3 |
| 176,000 | 159.6 | 170.4 | 5.9 | 6.0 |
| 339,000 | 160.4 | 166.8 | 5.9 | 5.8 |
| 581,000 | 161.4 | 165.8 | 6.0 | 5.9 |

The two methods still disagree by about 4 counts on the drag itself, but from 176,000 points upwards they agree on the *saving* to within about 0.1. So I trust differences between wings much more than any single value. JST also gives the same saving on the smallest mesh, so I searched with that one.

![The two methods close in on each other as the mesh gets finer](../figures/mesh_check.png)

### Three ways to improve it

Six numbers may change: the twist at three places, the curve of the section, extra curve near the back, and how far back the thickness sits. The outline, the thickness and the lift stay fixed, because reducing any of them is an easy way to cut drag that makes a worse wing. The lift also can't act further out than on the plain wing, because that would bend the wing more where it joins the body.

**1. Learn from 40 wings, then pick one.** The model predicted 74.1 counts for its pick, with a range of 68.9 to 79.2. The simulation gave 78.9. That's a real improvement on 159.6, but the model was too hopeful by nearly 5 counts, and the answer only just fell inside the range. This is the problem I described at the start, on a real design.

**2. Let the model choose each wing.** It starts with 8 wings, then picks each new one by how much it expects it to beat the best so far. This is called expected improvement [9]. After 25 wings, three separate searches reached 78.5, 80.3 and 78.7. Two of them matched the first method after 16 and 13 wings, where it had needed 41. The third never did.

**3. Work out the slope.** The adjoint method [10] works backwards through a simulation to find how drag changes with every design number at once. A standard optimiser [11] then walks downhill. I checked its slopes by changing each number slightly and simulating again, and they agreed to within 0.05%.

| | Adjoint method | AI search |
|---|---|---|
| Drag from three starts | 78.9, 78.3, 78.5 | 78.5, 80.3, 78.7 |
| Computing time, in core-minutes | 27, 28, 36 | 58 each |
| Core-minutes to get below 80 | 19, 17, 23 | 37, never, 23 |
| Best wing on the 176,000-point mesh | 77.4 | 77.2 |
| The same wing, solved with Roe | 84.9 | 85.8 |

On drag they're level. On time the adjoint wins, and it got there from every start. If I had one wing to improve, I'd use the adjoint method. The AI search is easier to set up, because it works with any solver and doesn't need slopes. It also leaves you with a model you can use again.

![The adjoint method gets below 80 counts sooner](../figures/adjoint.png)

### The result

| Best AI search wing | Plain wing | New wing | Saving |
|---|---|---|---|
| 75,000 points | 159.6 | 78.6 | 51% |
| 176,000 points | 159.6 | 77.2 | 52% |
| 176,000 points, Roe | 170.4 | 85.8 | 50% |

Most of the saving comes from losing the shock wave on the upper surface. Two things make it look better than it would be in real life: friction is left out, and the plain wing was a basic shape with a lot of room to improve.

![The plain wing has a strong shock wave, and the new wing doesn't](../figures/optimised_wing.png)

## The dashboard

The page is in React and TypeScript, with the 3D view in three.js. A Python server (FastAPI) runs the models behind it.

![The wing page](../figures/dashboard_wing.png)

You can open your own STL or STEP file. If it matches a car body to within 5 mm, the program finds its six sizes and gives the drag with a range. Otherwise it uses the 3D network, and says the number isn't reliable.

There's also a [public version](https://michaelforsyth2000.github.io/aero-design-copilot/) with no server at all. I wrote both models again in TypeScript so that they run in the visitor's browser. The tests compare them with Python's answers: drag and lift agree to 9 decimal places.

The private version runs in Docker, with a password. Simulations can run on a second machine. The [deployment guide](deployment.md) explains how, and lists what leaves your computer.

## The chat

You can ask for things like "make it 10% shorter and cut the drag". Claude Opus 5.6 decides which of my functions to call and explains the result. It's told never to work out a number itself. After each answer, a check looks up every number in what the functions returned, and asks for one rewrite if any don't match.

I tested it on 32 questions with answers I could work out without Claude:

- It got 31 right, with no made-up numbers. The whole run cost $0.25.
- The one marked wrong asked for a car up to 820 mm long with the same height and width. No such car had the original space inside, so it used less and said so. I think that's sensible, but I left the score alone.
- To test the check itself, I swapped 247 correct numbers for wrong ones. It caught 241.

Reading the answers found something the check couldn't. In an earlier run, every number was right, but Claude compared pairs of wing searches that had started from different wings. I fixed what the function returned and added a question about it.

## Your own simulations

`train_on_your_data.py` takes any table of designs and results, and runs the same kind of tests: random designs, the lowest fifth, the highest fifth, and the most unusual fifth. To pass one, the typical error has to be within 5% of a typical result. At most 20% of the designs may be surprises, meaning outside their range and further off than that 5%.

Near-copies of a design are always hidden together. Searches leave lots of almost identical designs, and without this the model would be tested on designs it had practically seen.

| Typical error | Limit | Random | Lowest | Highest | Unusual | Answer |
|---|---|---|---|---|---|---|
| Wings (140) | 4.76 | 1.87 | 0.65 | 7.54 | 5.57 | PARTLY |
| Cars (499) | 0.0148 | 0.0130 | 0.0188 | 0.0405 | 0.0142 | PARTLY |

It doesn't give either of my own models a clean pass. The low-drag wings look easy partly because the searches left many similar ones.

![The four tests on the wing data](../figures/own_data_wings.png)

## What it costs

Comparisons of AI with simulation often leave out the simulations the AI was trained on. I counted them.

| | Wings | Cars |
|---|---|---|
| One simulation | 0.035 core-hours | 17,664 core-hours |
| Simulations it learnt from | 140 | 499 |
| One prediction | 0.35 ms | 0.39 ms |
| Level with simulating after | 141 designs | 500 designs |
| Smallest training set I tried that met the 5% limit | 80 | 200 |

A prediction takes almost no time, so the AI pays off as soon as you check more designs than you trained it on.

Each car simulation used 184 hours of a 96-core computer, spread over four of them [2]. At the list price of a suitable Amazon computer, $2.88 an hour, that's about $530 a car, or roughly $264,000 for all 499. It's an estimate from list prices, not what anyone paid.

I also had the model guess the drag of 8 brand new wings before I simulated them. It was off by 1.8 counts on average, and 7 of the 8 were inside its range.

![Cost of simulating every design against using the AI](../figures/cost.png)

## Design decisions

**Hide the best designs, not only random ones.** A random test asks whether the model can fill in gaps. A designer wants something better than they already have. The error on low-drag cars was 1.7 times the error on random ones, and I wouldn't have known from a random test.

**Use the simple model for drag, even though the network is more impressive.** It was as good or better where it mattered, it takes a second to train, and it knows how unsure it is.

**Search by the top of the range.** Going by the middle rewards the model's luckiest mistakes.

**Fix what would make cheating easy.** Space inside the car, and lift, thickness and outline for the wing. Without those rules, the best design is just a smaller one.

**Choose a wing without friction.** Friction would need a much finer mesh and far more time for each wing. Leaving it out meant I could simulate every wing the AI chose, which mattered more to this question than exact drag. The cost is that my savings only cover part of the total drag.

**Compare with the method engineers already use.** It would have been easy to compare the AI with random guessing. Against the adjoint method it came out about level on drag and slower, which is more useful to know.

**Check the chat's numbers with code, not with another AI.** Looking a number up is exact, free and easy to test.

**Run the public version in the browser.** It costs nothing to host, there's no server to attack, and nobody can use up my API key.

## What I learnt

- **Trust the difference more than the number.** Two flow methods were 11 counts apart on the plain wing and within 2 percentage points on the saving.
- **Simulate the winner.** The first search was too hopeful by nearly 5 counts, and only a simulation could show it.
- **A warning can miss the cars that need it.** Mine looks for unusual shapes, but the worst misses had ordinary shapes with unusual airflow.
- **A check only catches what it looks for.** The chat's wrong comparison got through a check on every number. I found it by reading.
- **Small mesh details can fake a result.** When the first layer of cells was too thick, a wing section that should have had no drag at all seemed to be pushed forwards.
- **The same code can give different answers on different computers.** One matrix function returned wrong values on my Mac and right ones on Linux. SU2 also gave wrong slopes when I split the adjoint across several cores. Both only showed up because I compared with a second method.

## Limits

- The cars are simple blocks with no wheels, mirrors or details, and no underbody. A real car is outside what the model knows.
- The car it designed hasn't been simulated.
- The drag ranges fail on high-drag cars: 43% held the answer instead of 90%.
- The wing simulations leave out friction, so the saving in total drag would be smaller than half.
- It's a wing on its own, at one speed and one lift. A real wing has to work across a flight, carry fuel and be strong enough.
- Three searches per method is a small number. "More dependable" means 3 out of 3 against 2 out of 3.
- Nobody has checked the deployment for security professionally.

## Model card

Laid out in the way Mitchell and others suggest [12].

| | |
|---|---|
| **Models** | *Smooth curve:* one Gaussian process each for car drag and car lift, from eight measurements. *3D network:* a Transolver-style network that predicts surface pressure, friction, drag and lift. *Wing models:* Gaussian processes for drag and for where the lift acts, trained again during each search |
| **Made by** | Michael Forsyth, December 2026 |
| **Meant for** | Learning, showing how these methods work, and early comparisons between simple car bodies like the ones in AhmedML |
| **Not meant for** | Real road cars, safety decisions, certification, or replacing the final simulation or wind tunnel test |
| **Trained on** | AhmedML cars. In the dashboard, 499 for the smooth curves and 400 for the 3D network. In the tests, 350 or 400. My own SU2 simulations for the wings |
| **Tested on** | Random, unusual, highest-drag and lowest-drag cars the model hadn't seen |
| **Typical drag error** | 0.0095 random, 0.0165 unusual, 0.0407 highest, 0.0163 lowest |
| **Typical lift error** | 0.0343 random, 0.0538 unusual, 0.1275 highest, 0.0222 lowest |
| **Pressure error (network)** | 4.9% random, 5.3% unusual, 11.8% highest, 6.1% lowest |
| **Known weaknesses** | Guesses too low for high-drag cars and too high for low-drag ones. The ranges are too narrow for high-drag cars. The warning for unusual shapes doesn't catch this |
| **Before you rely on it** | Simulate the design you choose |
| **Personal data** | None in training. Chat messages go to Anthropic if you turn the chat on |
| **Licence** | MIT for the code. CC BY-SA 4.0 for the car models, because they're made from AhmedML |

## References

1. Fazliani, S., Chawla, K., Guo, J., Shen, Y., Ihme, M. and Udell, M. (2026). *ShapeBench: A scalable benchmark and diagnostic suite for standardized evaluation in aerodynamic shape optimization.* [arXiv:2605.20763](https://arxiv.org/abs/2605.20763)
2. Ashton, N., Maddix, D. C., Gundry, S. and Shabestari, P. M. (2024). *AhmedML: High-fidelity computational fluid dynamics dataset for incompressible, low-speed bluff body aerodynamics.* [arXiv:2407.20801](https://arxiv.org/abs/2407.20801)
3. Ahmed, S. R., Ramm, G. and Faltin, G. (1984). *Some salient features of the time-averaged ground vehicle wake.* SAE Technical Paper 840300. [doi:10.4271/840300](https://doi.org/10.4271/840300)
4. Rasmussen, C. E. and Williams, C. K. I. (2006). [*Gaussian processes for machine learning.*](https://gaussianprocess.org/gpml/) MIT Press. Section 5.4.2 has the leave-one-out formula I use.
5. Wu, H., Luo, H., Wang, H., Wang, J. and Long, M. (2024). *Transolver: A fast transformer solver for PDEs on general geometries.* ICML 2024. [arXiv:2402.02366](https://arxiv.org/abs/2402.02366)
6. Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J. and Wasserman, L. (2018). *Distribution-free predictive inference for regression.* Journal of the American Statistical Association, 113(523), 1094–1111. [arXiv:1604.04173](https://arxiv.org/abs/1604.04173)
7. Economon, T. D., Palacios, F., Copeland, S. R., Lukaczyk, T. W. and Alonso, J. J. (2016). *SU2: An open-source suite for multiphysics simulation and design.* AIAA Journal, 54(3), 828–846. [doi:10.2514/1.J053813](https://doi.org/10.2514/1.J053813)
8. Schmitt, V. and Charpin, F. (1979). *Pressure distributions on the ONERA-M6-wing at transonic Mach numbers.* AGARD AR-138. I used the copy in [NASA's Turbulence Modeling Resource](https://github.com/crumsey/turbmodels).
9. Jones, D. R., Schonlau, M. and Welch, W. J. (1998). *Efficient global optimization of expensive black-box functions.* Journal of Global Optimization, 13, 455–492. [doi:10.1023/A:1008306431147](https://doi.org/10.1023/A:1008306431147)
10. Albring, T., Sagebaum, M. and Gauger, N. R. (2016). *Efficient aerodynamic design using the discrete adjoint method in SU2.* AIAA paper 2016-3518. [doi:10.2514/6.2016-3518](https://doi.org/10.2514/6.2016-3518)
11. Kraft, D. (1988). *A software package for sequential quadratic programming.* DFVLR-FB 88-28. This is the SLSQP method in SciPy.
12. Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D. and Gebru, T. (2019). *Model cards for model reporting.* FAT* 2019, 220–229. [arXiv:1810.03993](https://arxiv.org/abs/1810.03993)
