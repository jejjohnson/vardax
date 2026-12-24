---
title: Correct the forecast
subtitle: "Data assimilation with vardax and filterax: 63 notebooks in nine parts"
short_title: Contents of the series
description: "The contents of the data assimilation tutorials for vardax and filterax: 63 notebooks in 26 chapters and nine parts, with what each chapter is, its essence, its objectives, its key equations, one way it breaks, and what has been written."
---

+++ {"part": "abstract"}

A model drifts and an instrument sees only part of the picture.
Data assimilation puts the two together: it corrects a forecast with the data that arrive.
There are two great families of methods, the ensemble filters in [filterax](https://jejjohnson.github.io/filterax/) and the variational methods in vardax, and they are usually taught apart.
This series teaches them together, on oceans, eddies, plankton and methane.
This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the key equations, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea.
Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.**
The 20 notebooks with a ★ are the core path, which goes from one measurement to a fair comparison of every method.
It can be read alone and in order.
For the rest, [Part I](#da-part-1) comes first, then [Part II](#da-part-2) or [Part III](#da-part-3), and after those any part can be read on its own.

**Where the proofs are.**
The notebooks use an equation, show it working and then break it.
The derivations stay in the mathematical references of the two libraries, and each chapter links the pages it rests on.
Those pages still use the Lorenz systems for their own examples.

**Where it breaks.**
Each chapter names one measured failure.
The numbers come from small trial runs made while planning the series, so the notebooks will measure them again.
Where no trial has been made, the page says so.

The marks say where a notebook stands:
- **rework**: a notebook here or in a sister library teaches the idea on a Lorenz system or a toy, and has to move to a natural one;
- **new**: it is still to be written, on the names in the row.

A ⚒ marks a notebook that needs code no library of ours has yet, listed [at the end](#da-build-list).

Throughout, $\vect{x}$ is the state with $D_x$ numbers, $\vect{y}$ holds the $D_y$ observations, $f$ is the model that carries the state forward and $h$ is the instrument.
The forecast has mean $\gvect{\mu}_x$ and covariance $\gmat{\Sigma}_x$, the instrument has error covariance $\gmat{\Sigma}_\varepsilon$ and the model has $\gmat{\Sigma}_\eta$.
Papers call these $\vect{x}_b$, $\mat{B}$, $\mat{R}$ and $\mat{Q}$, and the [notation page](../notation.md) translates the rest.

(da-levels-roles)=
## Levels and roles

The whole series is one sentence: **take a forecast and some data, both of them wrong, weigh each by how much you trust it, and check that the answer knows how wrong it still is.**
Every chapter opens one word of that sentence, and every notebook opens one word of its chapter.
So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.**
Level 1 runs all of it on one problem, which is what the three applications of Part IX do.
Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [1](#da-ch1) to [3](#da-ch3), [18](#da-ch18) to [21](#da-ch21) | what the instrument sees, a prior covariance, a learned model |
| adjective | what is it like, and what does that allow? | [16](#da-ch16) | biased, full of outliers |
| verb | what is done? | [4](#da-ch4), [5](#da-ch5), [8](#da-ch8), [9](#da-ch9), [11](#da-ch11), [12](#da-ch12), [14](#da-ch14), [15](#da-ch15) | correct, look back, choose, check |
| adverb | how, and what could you swap? | [6](#da-ch6), [7](#da-ch7), [10](#da-ch10), [13](#da-ch13), [22](#da-ch22), [23](#da-ch23) | with an ensemble, without an adjoint, in one pass |
| noun phrase | what holds the answer? | [17](#da-ch17) | a cloud of weighted particles |
| sentence | what does the whole thing do? | [24](#da-ch24) to [26](#da-ch26) | sea-level maps from satellite tracks |

The adverbs are where the methods live.
[Chapter 4](#da-ch4) asks one question of a map of eddies and answers it by solving, by minimising and by sampling, and most later chapters swap in one more way of doing the same.
Part VIII replaces one word at a time with something learned: the model and the prior are nouns, whereas the solver is an adverb.

**What you call is the main object you import, and its rung on the same ladder.**
The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used.
[9.3](#da-ch9) is a noun (model error, one more unknown), but what you call is `WeakFourDVar`, a method with its settings inside.
The filters and the particle methods come from filterax, and a name with a dot belongs to the library in front of it.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | what the calls act on, such as an observation operator | noun |
| primitive | one call on it | verb |
| strategy | settings that say how to compute | adverb |
| model | an object that holds meaning and state | noun phrase |
| algorithm | a method over models, as one function | sentence |
| setup | builds a structure or a model's state once, beside the ladder | none |

A dash means that the notebook needs new code (⚒), is a comparison, or names no object yet.
Where a row names several objects, the column gives the one that carries the notebook's idea.

(da-contents-tree)=
## The contents

The system that each notebook runs on is in square brackets.

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists, ○ it is still to be written.

```text
L1    sentence                Correct the forecast (63)        ★ = core path, ⚒ = needs new code
                              ├── I · One moment (13): how do you mix a guess with a measurement?
L2    noun                    │   ├── 1  The question
L3  ○ noun phrase             │   │   ├── ★ 1.1  A forecast, some data, one best guess  [El Niño]
L3  ○ adjective               │   │   ├──   1.2  Small errors grow: chaos, and the simplest fix, nudging  [eddies]
L3  ○ verb                    │   │   └── ★ 1.3  A fair test: twin experiments and the inverse crime  [eddies]
L2    noun                    │   ├── 2  What the instrument sees
L3  ◐ noun         structure  │   │   ├── ★ 2.1  Where it looks: gaps, points, tracks and footprints  [shallow water]
L3  ○ noun         structure  │   │   ├──   2.2  Which colours it adds up: spectral bands, after the physics  [methane spectrum]
L3  ◐ noun         structure  │   │   └──   2.3  What someone already did to it: averaging kernels, mixing instruments  [methane column]
L2    noun                    │   ├── 3  What you believed before
L3  ○ noun                    │   │   ├── ★ 3.1  One observation, spread out: in space, and to what you can't see  [shallow water]
L3  ◐ verb         primitive  │   │   ├──   3.2  How wrong is each? Both errors from forecast-minus-data  [QG]
L3  ○ adjective               │   │   └──   3.3  Errors that come in groups: correlation, scale and thinning  [QG]
L2    verb                    │   └── 4  One answer, three routes, and their limit
L3  ○ adverb       model      │       ├── ★ 4.1  Solve for it: optimal interpolation  [QG]
L3  ○ adverb       model      │       ├── ★ 4.2  Minimise for it: 3DVar, and instruments that aren't linear  [QG]
L3  ○ adverb       strategy   │       ├── ★ 4.3  Carry it in members: the ensemble update  [QG]
L3  ○ adjective               │       └──   4.4  When a Gaussian is the wrong shape: two answers, and limits  [boxes, plankton]
                              ├── II · Step by step: the filter (7): what if data keep arriving?
L2    verb                    │   ├── 5  The cycle
L3  ◐ verb         strategy   │   │   └── ★ 5.1  Forecast, correct, repeat, checked against the exact Kalman filter  [El Niño]
L2    adverb                  │   ├── 6  Move the members
L3  ○ adverb       strategy   │   │   ├── ★ 6.1  Perturb the data or take a square root: EnKF, ETKF, ESTKF  [eddies]
L3  ○ adverb       strategy   │   │   └──   6.2  One observation at a time: the serial EnSRF  [eddies]
L2    adverb                  │   ├── 7  Keep it alive
L3  ○ adverb       strategy   │   │   ├── ★ 7.1  Too sure of itself: inflation and model error  ⚒  [eddies]
L3  ○ adverb       primitive  │   │   ├── ★ 7.2  Links that aren't there: localisation, and the balance it breaks  [QG, shallow water]
L3  ○ adverb       strategy   │   │   └── ★ 7.3  A small problem at every grid point: LETKF  [QG]
L2    verb                    │   └── 8  Look back
L3  ○ verb         strategy   │       └──   8.1  Yesterday, given today: ensemble smoothers, and how far back to go  [eddies]
                              ├── III · All at once: the window (8): what if you fit the whole trajectory?
L2    verb                    │   ├── 9  One trajectory
L3  ◐ verb         model      │   │   ├── ★ 9.1  Fit the start: strong-constraint 4DVar, from many starting points  [eddies]
L3  ◐ adverb       strategy   │   │   ├── ★ 9.2  The gradient through time: adjoints, memory, and how to test one  [eddies, QG]
L3  ◐ noun         model      │   │   └── ★ 9.3  The model is wrong too: weak-constraint 4DVar  [QG]
L2    adverb                  │   ├── 10 Make it affordable
L3  ○ adverb       model      │   │   ├──   10.1 Easier coordinates: the control-variable transform  [QG]
L3  ○ adverb       model      │   │   ├── ★ 10.2 Linearise, solve, repeat: incremental 4DVar  [QG]
L3  ○ noun         model      │   │   ├──   10.3 Fewer unknowns: reduced bases  [QG]
L3  ○ noun         structure  │   │   └──   10.4 A field with no grid: neural-field 4DVar  [QG]
L2    verb                    │   └── 11 Window after window
L3  ◐ verb         setup      │       └──   11.1 Cycle it: forwards for a forecast, backwards for a record  [QG, shallow water]
                              ├── IV · Where they meet (6): which one, or both?
L2    verb                    │   ├── 12 Filter or window
L3  ○ verb                    │   │   └── ★ 12.1 The same window, two ways: when they agree, and what each costs  [El Niño, eddies]
L2    adverb                  │   ├── 13 Hybrids: take the best of both
L3  ○ noun         model      │   │   ├── ★ 13.1 Mix the covariances: the ensemble's and the fixed one  [QG]
L3  ○ adverb       model      │   │   ├──   13.2 A window without an adjoint: 4DEnVar  [QG]
L3  ○ adverb       model      │   │   ├──   13.3 Hybrid 4DVar, and who supplies the ensemble  ⚒  [QG]
L3  ○ adverb       strategy   │   │   └──   13.4 Gauss–Newton without an adjoint: the iterative ensemble smoother  [eddies]
L2    verb                    │   └── 14 Choose
L3  ○ verb                    │       └── ★ 14.1 Every method on one problem  [QG]
                              ├── V · Can you trust it? (6): are the error bars honest?
L2    verb                    │   ├── 15 How sure are you?
L3  ◐ noun phrase  model      │   │   ├──   15.1 Error bars from a minimum: Laplace, Gauss–Newton, ensembles  [eddies]
L3  ○ verb         primitive  │   │   ├──   15.2 When you know the truth: spread, rank histograms, CRPS  [QG]
L3  ○ verb         primitive  │   │   ├── ★ 15.3 When you don't: innovations, and how likely the data were  [QG]
L3  ○ verb         primitive  │   │   └──   15.4 Which observations helped?  [QG]
L2    adjective               │   └── 16 Bad data
L3  ○ adjective    structure  │       ├──   16.1 Outliers and quality control  [QG]
L3  ○ adjective               │       └──   16.2 An instrument with a bias  ⚒  [QG]
                              ├── VI · Not Gaussian (6): what if there are two likely answers?
L2    noun phrase             │   └── 17 Particles
L3  ○ verb         algorithm  │       ├──   17.1 Weight, then resample  [boxes]
L3  ○ adverb       setup      │       ├──   17.2 Look before you move: guided and auxiliary filters  [boxes]
L3  ◐ adverb       algorithm  │       ├──   17.3 Too many dimensions: the local particle filter  [QG]
L3  ○ adverb                  │       ├──   17.4 Move the particles: transport  ⚒  [boxes]
L3  ○ verb         primitive  │       ├──   17.5 Look back: particle smoothers  [boxes]
L3  ○ verb         algorithm  │       └──   17.6 Fit the model too: particle MCMC  [boxes]
                              ├── VII · The model has unknowns (6): what if the state isn't all you're missing?
L2    noun                    │   ├── 18 Parameters
L3  ◐ adjective               │   │   ├──   18.1 Can the data tell? Joint estimation and identifiability  [plankton]
L3  ○ adverb       strategy   │   │   ├──   18.2 No gradient: ensemble Kalman inversion, and when to stop  [plankton]
L3  ○ adverb       strategy   │   │   ├──   18.3 The family, and ES-MDA: which get the error bars right?  [plankton]
L3  ◐ adverb       strategy   │   │   └──   18.4 Sample, don't collapse: EKS and tempered SMC  [plankton]
L2    noun                    │   └── 19 Settings
L3  ◐ verb         strategy   │       ├──   19.1 Learn the weights in the cost: bilevel  [QG]
L3  ○ verb         algorithm  │       └──   19.2 Train through a filter  [eddies]
                              ├── VIII · Learn the parts (8): which piece should a network replace?
L2    noun                    │   ├── 20 The model
L3  ◐ noun                    │   │   ├──   20.1 Missing physics: neural closures  [QG]
L3  ○ noun         model      │   │   └──   20.2 A fast stand-in: for the model, or for the instrument  [QG, methane plume]
L2    noun                    │   ├── 21 The prior
L3  ◐ noun         strategy   │   │   ├──   21.1 States that look right: autoencoders and latent assimilation  [QG]
L3  ○ noun                    │   │   └──   21.2 A generative prior: diffusion and scores  ⚒  [QG]
L2    adverb                  │   ├── 22 The solver
L3  ◐ adverb       model      │   │   ├──   22.1 Unroll it and train it: 4DVarNet  [QG]
L3  ◐ adverb       algorithm  │   │   └──   22.2 Learn only the step: learned descent  [QG]
L2    adverb                  │   └── 23 All of it
L3  ◐ adverb       model      │       ├──   23.1 Skip the solver: amortised posteriors  [plankton]
L3  ○ verb         primitive  │       └──   23.2 Test before you trust: gates for anything learned  [QG]
                              └── IX · Put it to work (3): does it hold up on a real problem?
L1    sentence                    ├── 24 Ocean
L1  ○ sentence                    │   └──   24.1 Sea-level maps from satellite tracks  [QG, finer grid]
L1    sentence                    ├── 25 Atmosphere
L1  ○ sentence                    │   └──   25.1 One leak, several satellites: a methane rate over time  [methane plume]
L1    sentence                    └── 26 Land
L1  ○ sentence                        └──   26.1 Soil moisture between the rains  [soil bucket]
```

(da-systems)=
## The systems

Every example is something you could go outside and see.
The small systems have a handful of numbers, so a filter can be checked against the exact answer.
The gyre and the shallow water have maps, and their models come from [sesmax](https://jejjohnson.github.io/sesmax/).

| System | What you would see | Why it is here |
| --- | --- | --- |
| El Niño | warm water sloshing across the Pacific, as a recharge oscillator | two numbers, linear, so the Kalman filter is exact |
| Eddies | five ocean eddies circling each other | chaotic: a small error doubles in 6.5 days |
| Boxes | Stommel's two-box ocean, with its overturning on or off | two steady states, so two likely answers |
| Plankton | nutrient, plankton and grazers over the seasons | amounts that stay positive, rates nobody knows |
| QG | a quasi-geostrophic double gyre, 64 × 64 over 4000 km | a chaotic map: an error doubles in about 11 days |
| Shallow water | sea level and currents on a small grid | balance, gravity waves and satellite tracks |

The methane examples appear where the subject is the instrument, and the last chapter uses a bucket of soil water.

(da-course)=
## The series

**What it is.**
Everything here answers one question: given a forecast and some data, what should you believe now?
Part I answers it for a single moment, by a formula, by a minimisation and with an ensemble, and shows that the three agree.
Time then splits them.
The filter corrects and moves on, and the window fits the whole trajectory at once.
Part IV brings them back together, and the second half of the series asks harder things: whether to trust the result, what to do when a Gaussian is wrong, how to learn what the model lacks, and which piece a network should replace.

**The essence.** A forecast and a measurement are both wrong, and together they are less wrong.

**Objectives.** By the end of the series you can:
- write down the problem: what you believed, what the instrument saw, and how wrong each one is;
- run an ensemble filter and a variational window on the same problem, and say why they differ;
- keep a filter alive with a small ensemble;
- check the error bars, with the truth and without it;
- estimate parameters along with the state, and tell when the data can't;
- put a learned part into either method, and test it first.

(da-part-1)=
## Part I · One moment

*How do you mix a guess with a measurement?*

**What it is.**
This part stops the clock.
There is one forecast and one set of data, and the only question is how to combine them.
It starts with a single number, then looks hard at the two things that go in: what the instrument sees, and what you believed before.
It ends with three routes to the same answer, and with a case that none of them can handle.

**The essence.** Weigh each source by how much you trust it.

**Objectives.** By the end of the part you can:
- combine a forecast and data, with an error bar on the result;
- write an observation operator for points, tracks, spectral bands and retrievals;
- say what a covariance does to one observation;
- solve the same problem three ways, and get the same answer.

(da-ch1)=
### 1 · The question

**Level 2 · noun.** The question: a forecast, some data, and what is true.

**ELI5.**
A lifeboat is adrift at sea.
You know the currents, so you can work out roughly where it should be by now.
Then a plane reports a blurry sighting a few kilometres from that spot.
Neither is exactly right, so you search somewhere between the two, closer to the one you trust more.
Without more sightings your guess gets worse every day, until you may as well search the whole sea.

**What it is.**
The first notebook mixes one forecast of El Niño with one measurement, with nothing hidden.
The second shows why a forecast needs data at all: in a chaotic system a small error grows until the forecast is worthless.
It also tries the simplest cure, a pull towards the data.
The third sets the rules for the rest of the series, because testing a method on data made by the same model is easier than real life.

**The essence.** The answer lies between the two, at a distance set by their error bars.

**Objectives.** By the end of the chapter you can:
- combine two uncertain numbers, and say why the result is more certain than either;
- measure how fast a forecast loses its skill;
- set up a twin experiment, and name the crime it can commit.

**Key equations**
- Bayes: $p(\vect{x} \mid \vect{y}) \propto p(\vect{y} \mid \vect{x}) p(\vect{x})$
- Two numbers: $\mu_{x \mid y} = \mu_x + g (y - \mu_x)$ with $g = \sigma_x^2 / (\sigma_x^2 + \sigma_\varepsilon^2)$
- More certain than either: $1 / \sigma_{x \mid y}^2 = 1 / \sigma_x^2 + 1 / \sigma_\varepsilon^2$
- Errors grow: $\Vert \delta \vect{x}_t \Vert \approx e^{\lambda t} \Vert \delta \vect{x}_0 \Vert$, so they double every $\log 2 / \lambda$
- Nudging: $\dot{\vect{x}} = f(\vect{x}) + \kappa \mat{H}^\top (\vect{y} - \mat{H} \vect{x})$, with a strength $\kappa$ picked by hand

**Derivations.** vardax: [problem setting](../01_problem_setting.md), [dynamical model](../03_dynamical_model.md). filterax: [problem setting](https://jejjohnson.github.io/filterax/math/problem-setting/).

**Where it breaks.** With no data, five eddies whose positions were known to 15 km are 60 km off after a month, which is no better than guessing.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1 ★ | A forecast, some data, one best guess | noun phrase | — | El Niño | Bayes with two numbers, the gain, error bars that shrink | new |
| 1.2 | Small errors grow: chaos, and the simplest fix, nudging | adjective | — | eddies | doubling time, how far ahead you can see, nudging too little and too much | new |
| 1.3 ★ | A fair test: twin experiments and the inverse crime | verb | — | eddies | truth, data and model; the same model twice; making the twin honest | new |

(da-ch2)=
### 2 · What the instrument sees

**Level 2 · noun.** What the instrument sees, as an operator on the model's state.

**ELI5.**
The plane doesn't see the lifeboat itself.
It sees a bright smudge through cloud, in a strip along its route, and the pilot's note has already been tidied up by somebody at the desk.
Before you use the report, you have to ask what the sea would have had to look like for that note to be written.
So you take your guess, imagine the flight, the cloud and the desk, and compare notes with notes.

**What it is.**
An observation operator turns the model's state into what the instrument would report, and this chapter builds one for each thing that can happen on the way.
The first notebook is about place: points, satellite tracks and wide footprints.
The second is about colour.
A sensor adds up light over a band of wavelengths, and it does so after the physics, so the order matters.
The third is about what others did to the data before you got them, and about using several instruments at once.

**The essence.** Take the model to the data, in the order in which nature did it.

**Objectives.** By the end of the chapter you can:
- write operators for a mask, a track and a footprint, and test their gradients;
- average a spectrum after the physics, and show what goes wrong when you do it before;
- use a retrieval with its averaging kernel, and put two instruments in one analysis.

**Key equations**
- The instrument: $\vect{y} = h(\vect{x}) + \gvect{\varepsilon}$ with $\gvect{\varepsilon} \sim \mathcal{N}(\vect{0}, \gmat{\Sigma}_\varepsilon)$
- A band: $y_b = \int w_b(\nu) I(\nu; \vect{x}) \mathrm{d}\nu$, with a response $w_b$ that integrates to one and the radiance $I$ at wavelength $\nu$
- The order matters: $\int w_b e^{-\tau} \mathrm{d}\nu \ne e^{-\int w_b \tau \mathrm{d}\nu}$ for an optical depth $\tau(\nu)$
- A retrieval: $\vect{y} = \gvect{\mu}_\text{ret} + \mat{A} (\vect{x} - \gvect{\mu}_\text{ret}) + \gvect{\varepsilon}$, with its own prior $\gvect{\mu}_\text{ret}$ and averaging kernel $\mat{A}$

**Derivations.** vardax: [observation model](../02_observation_model.md), [observation operators](../11_observation_operators.md). filterax: [observation model](https://jejjohnson.github.io/filterax/math/observation-model/).

**Where it breaks.** In a made-up methane band with 60 lines, averaging the absorption before the physics turns a true enhancement of 20% into 6.8%.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2.1 ★ | Where it looks: gaps, points, tracks and footprints | noun | `InterpObs` (structure) | shallow water | masks, interpolation, footprints, the gradient test | rework, [observation operators](15_observation_operators.ipynb) |
| 2.2 | Which colours it adds up: spectral bands, after the physics | noun | `CallableObs` (structure) | methane spectrum | response functions, saturated lines, averaging too early | new, on `CallableObs`, [radtrax](https://jejjohnson.github.io/radtrax/), [radiomax](https://jejjohnson.github.io/radiomax/) |
| 2.3 | What someone already did to it: averaging kernels, mixing instruments | noun | `AveragingKernel` (structure) | methane column | the retrieval's own prior, what skipping the kernel costs, two sensors at once | rework, [observation operators](15_observation_operators.ipynb), on `AveragingKernel`, `MultiInstrumentFusion` |

(da-ch3)=
### 3 · What you believed before

**Level 2 · noun.** What you believed before, as a covariance.

**ELI5.**
One plane reports that the lifeboat is further north than you thought.
That tells you about more than one boat.
The current must be stronger than you assumed, so the raft from the same ship is probably further north too.
How far that news should travel is something you decide before the report comes in.
If you get it wrong, one good sighting can ruin ten good guesses.

**What it is.**
The covariance of the forecast says how an error in one place goes with an error in another, and between one variable and the next.
The first notebook uses a single observation, so you can see that spread on a map, and follow it from sea level to the currents nobody measured.
The second estimates both error sizes from nothing more than the differences between forecasts and data.
The third deals with observation errors that come in groups, as they do along a satellite track.

**The essence.** The covariance decides where one observation is heard.

**Objectives.** By the end of the chapter you can:
- draw the footprint of one observation in the analysis;
- correct a variable you didn't measure, and keep the two in balance;
- estimate forecast and observation errors from their differences;
- tell when thinning the data beats using all of them.

**Key equations**
- One observation: $\gvect{\mu}_{x \mid y} - \gvect{\mu}_x = \gmat{\Sigma}_x \vect{h} (y - \vect{h}^\top \gvect{\mu}_x) / (\vect{h}^\top \gmat{\Sigma}_x \vect{h} + \sigma_\varepsilon^2)$, which is a column of the covariance
- Balance: $u = -\frac{g}{f_0} \partial_{s_2} \eta$ and $v = \frac{g}{f_0} \partial_{s_1} \eta$, so a correction of sea level $\eta$ carries one of the currents, with gravity $g$ and the Coriolis parameter $f_0$
- Forecast minus data: $\mathbb{E}[\vect{r} \vect{r}^\top] = \mat{H} \gmat{\Sigma}_x \mat{H}^\top + \gmat{\Sigma}_\varepsilon$ for $\vect{r} = \vect{y} - \mat{H} \gvect{\mu}_x$
- Two sources of error: $\gmat{\Sigma}_\varepsilon = \gmat{\Sigma}_\text{instrument} + \gmat{\Sigma}_\text{scale}$, where the second is what the grid can't represent

**Derivations.** vardax: [OI and BLUE](../04_oi_blue.md), [observation model](../02_observation_model.md). filterax: [observation model](https://jejjohnson.github.io/filterax/math/observation-model/), [diagnostics](https://jejjohnson.github.io/filterax/math/diagnostics/).

**Where it breaks.** Correct only the height of an eddy in shallow water and a third of it is gone in four days, carried off by gravity waves.
Correct height and currents together and it loses 3%.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 3.1 ★ | One observation, spread out: in space, and to what you can't see | noun | — | shallow water | length scales, balance, gravity waves from a bad correction | new |
| 3.2 | How wrong is each? Both errors from forecast-minus-data | verb | `desroziers_R_estimate` (primitive) | QG | innovations, Desroziers' estimates, likelihood | rework, [cycled assimilation](16_cycled_assimilation_L63.ipynb), on `desroziers_R_estimate` |
| 3.3 | Errors that come in groups: correlation, scale and thinning | adjective | — | QG | correlated errors, what the grid can't see, thin, inflate or model | new |

**Note on 3.3.** On a line of 60 points whose observation errors were correlated over three grid steps, ignoring the correlation claimed an error of 0.22 where the real one was 0.46.
Using the right covariance gave 0.42, and said so.

(da-ch4)=
### 4 · One answer, three routes, and their limit

**Level 2 · verb.** Find the answer at one moment.

**ELI5.**
Three people have to place the next search area.
One has a formula and works it out in a single go.
One starts at the best guess and keeps shifting the marker until no move helps.
One asks twenty sailors to each make their own guess, shows them all the sighting, and takes the middle.
They end up in the same place, unless there's an island in the way: the boat went left or right of it, and the middle is dry land.

**What it is.**
These are optimal interpolation, 3DVar and the ensemble update, on one map and one set of data.
The first is exact when the instrument is linear.
The second keeps working when it isn't.
The third needs no covariance matrix and no gradient, and gets noisier as the ensemble shrinks.
The last notebook leaves the Gaussian world, with an ocean that has two steady states and plankton that can't be negative.

**The essence.** Solve, minimise or sample: for a Gaussian it's the same answer.

**Objectives.** By the end of the chapter you can:
- compute one analysis three ways, and explain every difference;
- pick a route from the size of the state, the instrument and the model;
- recognise a problem where the best Gaussian answer is a bad one.

**Key equations**
- The formula: $\gvect{\mu}_{x \mid y} = \gvect{\mu}_x + \mat{G} (\vect{y} - \mat{H} \gvect{\mu}_x)$ with $\mat{G} = \gmat{\Sigma}_x \mat{H}^\top (\mat{H} \gmat{\Sigma}_x \mat{H}^\top + \gmat{\Sigma}_\varepsilon)^{-1}$
- The cost: $\mathcal{J}(\vect{x}) = \frac{1}{2} \Vert \vect{x} - \gvect{\mu}_x \Vert^2_{\gmat{\Sigma}_x^{-1}} + \frac{1}{2} \Vert \vect{y} - h(\vect{x}) \Vert^2_{\gmat{\Sigma}_\varepsilon^{-1}}$
- The ensemble: the same gain with $\hat{\gmat{\Sigma}}_{xy} = \tilde{\mat{X}}^\top \tilde{\mat{H}} / (N_\mathcal{E} - 1)$ from $N_\mathcal{E}$ members, where $\tilde{\mat{X}}$ and $\tilde{\mat{H}}$ hold their deviations from the mean
- Positive amounts: work with $\log x$, and remember that the mean doesn't come back through the exponential

**Derivations.** vardax: [OI and BLUE](../04_oi_blue.md), [3DVar](../05_threedvar.md). filterax: [Kalman update](https://jejjohnson.github.io/filterax/math/kalman-update/), [ensemble representation](https://jejjohnson.github.io/filterax/math/ensemble-representation/).

**Where it breaks.** In the two-box ocean, a temperature between the two states leaves 12% of the probability in the gap between them.
The ensemble update puts 40% of its members there, even with 20,000 of them.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 4.1 ★ | Solve for it: optimal interpolation | adverb | `OptimalInterpolation` (model) | QG | the gain, operators instead of matrices, the analysis error | new, on `OptimalInterpolation` |
| 4.2 ★ | Minimise for it: 3DVar, and instruments that aren't linear | adverb | `ThreeDVar` (model) | QG | the cost, its gradient, agreement with 4.1, a nonlinear instrument | new, on `ThreeDVar` |
| 4.3 ★ | Carry it in members: the ensemble update | adverb | `ETKF` (strategy) | QG | anomalies, sampling noise, agreement as the ensemble grows | new, on `ETKF`, `StochasticEnKF` |
| 4.4 | When a Gaussian is the wrong shape: two answers, and limits | adjective | — | boxes, plankton | two peaks, a mean nobody believes, logs and negative plankton | new |

(da-part-2)=
## Part II · Step by step: the filter

*What if data keep arriving?*

**What it is.**
The clock starts.
A filter forecasts, corrects and moves on, and never looks at old data again.
What it carries forward is an ensemble, and an ensemble of twenty has to stand in for a covariance with millions of entries.
Most of this part is about the trouble that causes and the three cures, and it ends by sending today's news back to yesterday.

**The essence.** Forecast, correct, repeat, and don't believe yourself too much.

**Objectives.** By the end of the part you can:
- run a cycle and check it against the exact Kalman filter;
- choose between perturbed observations and a square root;
- diagnose a filter that has stopped listening, and repair it;
- smooth a record with today's data.

(da-ch5)=
### 5 · The cycle

**Level 2 · verb.** Forecast, correct, repeat.

**ELI5.**
The search goes on for days.
Every morning you work out where the lifeboat has drifted overnight, and every noon a plane brings one sighting.
You correct your mark on the chart, and tomorrow you start from there.
You also keep a circle around the mark.
It grows in the night, because currents are never quite what you think, and shrinks at noon.

**What it is.**
One notebook carries the whole chapter, because every filter in the series is a variation of it.
El Niño as a recharge oscillator is linear, so the Kalman filter gives the exact answer, and an ensemble can be held against it.
The notebook also looks at the first health checks, since a filter that has stopped listening shows it early.

**The essence.** The circle grows with time and shrinks with data, and a good filter balances the two.

**Objectives.** By the end of the chapter you can:
- write the cycle and find where it settles;
- check an ensemble filter against the exact answer;
- say what happens when the filter believes the model is perfect.

**Key equations**
- Forecast: $\gvect{\mu}_{t \mid t-1} = \mat{F} \gvect{\mu}_{t-1 \mid t-1}$ and $\gmat{\Sigma}_{t \mid t-1} = \mat{F} \gmat{\Sigma}_{t-1 \mid t-1} \mat{F}^\top + \gmat{\Sigma}_\eta$
- Correct: $\gvect{\mu}_{t \mid t} = \gvect{\mu}_{t \mid t-1} + \mat{G}_t (\vect{y}_t - \mat{H} \gvect{\mu}_{t \mid t-1})$ and $\gmat{\Sigma}_{t \mid t} = (\mat{I} - \mat{G}_t \mat{H}) \gmat{\Sigma}_{t \mid t-1}$
- The error bars don't depend on the data, so in a linear system you know them before the first observation

**Derivations.** vardax: [OI and BLUE](../04_oi_blue.md), on its link to the Kalman filter. filterax: [assimilation cycle](https://jejjohnson.github.io/filterax/math/assimilation-cycle/), [exact references](https://jejjohnson.github.io/filterax/math/exact-references/).

**Where it breaks.** Tell the filter that the model is perfect when it isn't, and after a while it ignores the data.
In the trial its error was 4.1 and it claimed 0.009, while the honest filter had 0.20 and claimed 0.20.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 ★ | Forecast, correct, repeat, checked against the exact Kalman filter | verb | `SquareRootKF` (strategy) | El Niño | the cycle, where the spread settles, ensemble against exact, a filter that stops listening | rework, [ensemble filtering](https://jejjohnson.github.io/sesmax/data-assimilation-etkf/) in sesmax, on `SquareRootKF`, `ETKF` |

(da-ch6)=
### 6 · Move the members

**Level 2 · adverb.** By moving the members, one way or another.

**ELI5.**
You have twenty sailors, and each has a mark on the chart.
When a sighting comes in, all twenty have to move towards it, and they also have to stay spread out by the right amount.
You can tell each sailor a slightly different version of the sighting, so they don't all crowd onto the same spot.
Or you can move the middle of the group and then pull everyone in by one common rule.
With many sailors it makes no difference, and with a few, the first way adds noise you can't afford.

**What it is.**
There are many ensemble filters, and they differ only in how they shrink the members.
The first notebook compares perturbed observations with the square-root filters.
The second takes the observations one at a time, which turns every update into arithmetic on single numbers, and shows when that is allowed.

**The essence.** The mean is easy, and the filters differ in how they shrink the spread.

**Objectives.** By the end of the chapter you can:
- run the same data through each filter, and predict which will be noisier;
- say why a symmetric square root keeps the mean in place;
- process observations serially, and deal with correlated errors first.

**Key equations**
- Perturbed: $\vect{x}^{(e)} \leftarrow \vect{x}^{(e)} + \hat{\mat{G}} (\vect{y} + \gvect{\varepsilon}^{(e)} - h(\vect{x}^{(e)}))$ with $\gvect{\varepsilon}^{(e)} \sim \mathcal{N}(\vect{0}, \gmat{\Sigma}_\varepsilon)$
- Square root: $\tilde{\mat{X}} \leftarrow \mat{W} \tilde{\mat{X}}$ with $\mat{W} = \left[ \mat{I} + \tilde{\mat{H}} \gmat{\Sigma}_\varepsilon^{-1} \tilde{\mat{H}}^\top / (N_\mathcal{E} - 1) \right]^{-1/2}$
- One at a time: the deviations use the gain times $\left( 1 + \sqrt{\sigma_\varepsilon^2 / (\sigma_h^2 + \sigma_\varepsilon^2)} \right)^{-1}$, where $\sigma_h^2$ is the ensemble variance of that observation

**Derivations.** filterax: [stochastic EnKF](https://jejjohnson.github.io/filterax/math/stochastic-enkf/), [ETKF](https://jejjohnson.github.io/filterax/math/etkf/), [EnSRF and ESTKF](https://jejjohnson.github.io/filterax/math/ensrf-estkf/).

**Where it breaks.** With ten members and their centres seen daily, perturbed observations lost the eddies in 16 of 60 runs, and the square root in none.
With six members both lost most of them.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 6.1 ★ | Perturb the data or take a square root: EnKF, ETKF, ESTKF | adverb | `StochasticEnKF` (strategy) | eddies | extra sampling noise, the symmetric root, small ensembles | new, on `StochasticEnKF`, `ETKF`, `ESTKF` |
| 6.2 | One observation at a time: the serial EnSRF | adverb | `EnSRF_Serial` (strategy) | eddies | scalar updates, order, whitening correlated errors | new, on `EnSRF_Serial` |

(da-ch7)=
### 7 · Keep it alive

**Level 2 · adverb.** With a filter that keeps listening.

**ELI5.**
After a week, your twenty sailors all agree, because they've heard the same news and listened to each other.
They are sure of themselves and wrong, and they wave away the next sighting.
They have also started to see patterns that aren't there: a gull in one harbour seems to go with a squall in another, simply because there are only twenty of them.
So you push their marks apart a little every day, and tell each sailor to listen only to news from nearby.

**What it is.**
A small ensemble fails in two ways.
It becomes too sure, and it invents links between places that have nothing to do with each other.
The first notebook treats the first problem with inflation, and with the noise that the model really has.
The second removes far-away links, and shows what that does to the balance from [chapter 3](#da-ch3).
The third turns the idea round and solves a small problem at every grid point, which is how large filters are run.

**The essence.** Doubt yourself a little more, and listen only to your neighbours.

**Objectives.** By the end of the chapter you can:
- tune inflation from the innovations, not from the truth;
- choose a localisation radius, and say what it costs;
- run an LETKF on a map with fewer members than you think you need.

**Key equations**
- Inflation: $\vect{x}^{(e)} \leftarrow \bar{\vect{x}} + \zeta (\vect{x}^{(e)} - \bar{\vect{x}})$ with $\zeta > 1$
- Model error: add $\gvect{\eta}^{(e)} \sim \mathcal{N}(\vect{0}, \gmat{\Sigma}_\eta)$ to each member after the forecast and before the correction
- False links: two unrelated variables show a correlation of about $1 / \sqrt{N_\mathcal{E} - 1}$
- Localisation: $\hat{\gmat{\Sigma}}_x \leftarrow \gmat{\rho} \circ \hat{\gmat{\Sigma}}_x$, with a taper $\gmat{\rho}$ that falls to zero with distance

**Derivations.** filterax: [inflation](https://jejjohnson.github.io/filterax/math/inflation/), [localization](https://jejjohnson.github.io/filterax/math/localization/), [LETKF](https://jejjohnson.github.io/filterax/math/letkf/).

**Where it breaks.** On the gyre, 20 members with no localisation ended up almost four times as wrong as the gyre normally varies, while claiming an error of 4% of it.
With localisation and the same 20 members the error was 19%, and the filter claimed 14%.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 7.1 ★ ⚒ | Too sure of itself: inflation and model error | adverb | `MultiplicativeInflator` (strategy) | eddies | spread against error, multiplicative, relaxation, adaptive, real model noise | new, on `MultiplicativeInflator`, `RTPS`, `inflate_adaptive` |
| 7.2 ★ | Links that aren't there: localisation, and the balance it breaks | adverb | `localize` (primitive) | QG, shallow water | sampling noise on a map, tapers, radius, what to localise | new, on `gaspari_cohn`, `localize` |
| 7.3 ★ | A small problem at every grid point: LETKF | adverb | `LETKF` (strategy) | QG | local analyses, few members, smooth joins | new, on `LETKF` |

(da-ch8)=
### 8 · Look back

**Level 2 · verb.** Look back, and correct yesterday.

**ELI5.**
On the fifth day the lifeboat is found.
Now you know where it ended up, and that tells you something about where it was on the third day.
So you go back through the log and redraw the route.
The news gets weaker the further back you go, and a group of only twenty sailors will start reading things into it that aren't there.

**What it is.**
A filter's record of last Tuesday uses data up to last Tuesday.
A smoother updates it with what came later, at almost no cost, because an ensemble already knows how then and now go together.
The notebook does this for the eddies and finds how far back it pays to go.

**The essence.** Today's data also correct yesterday, and the help fades with distance.

**Objectives.** By the end of the chapter you can:
- turn a filter into a smoother by reusing its weights;
- choose a lag, and show what a lag that is too long does;
- say which one you need, a forecast or a record.

**Key equations**
- Reuse the weights: the transform $\mat{W}$ that corrects the members at time $t$ also corrects the stored members at every earlier time
- Step back: $\gvect{\mu}_{t \mid T} = \gvect{\mu}_{t \mid t} + \mat{C}_t (\gvect{\mu}_{t+1 \mid T} - \gvect{\mu}_{t+1 \mid t})$ with $\mat{C}_t = \gmat{\Sigma}_{t \mid t} \mat{F}^\top \gmat{\Sigma}_{t+1 \mid t}^{-1}$

**Derivations.** filterax: [smoothers](https://jejjohnson.github.io/filterax/math/smoothers/).

**Where it breaks.** With eight members, looking back five days cut the error on the eddies from 12.0 to 11.0 km.
Looking back over the whole record gave 12.1 km, so the smoother undid its own gain.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 8.1 | Yesterday, given today: ensemble smoothers, and how far back to go | verb | `EnKS` (strategy) | eddies | reused weights, lag, false links through time, the exact smoother | new, on `EnKS`, `FixedLagSmoother`, `EnsembleRTS` |

(da-part-3)=
## Part III · All at once: the window

*What if you fit the whole trajectory?*

**What it is.**
This part starts again from the same clock and takes the other road.
It collects the data of a few days and looks for the one trajectory of the model that passes closest to all of them.
That needs a gradient through the model, which JAX gives for free and memory doesn't.
The rest of the part makes the search affordable, then runs one window after another.

**The essence.** Find the start whose whole path fits the data.

**Objectives.** By the end of the part you can:
- set up a window and find its best trajectory, from more than one starting point;
- get a gradient through a long run, and test it;
- let the model be wrong, and say by how much;
- speed up the search with better coordinates or fewer unknowns;
- chain windows into a forecast or a record.

(da-ch9)=
### 9 · One trajectory

**Level 2 · verb.** Fit one trajectory to a whole window.

**ELI5.**
The lifeboat has been found, and the inquiry wants to know where the ship went down.
There were five sightings over a week, all of them rough.
You try a starting point on the chart, let the currents carry it for a week, and see how far it passes from each sighting.
Then you work out which way to move the start, and try again.
In calm water that converges quickly, and in a sea full of eddies two starts a kilometre apart can end up in different countries.

**What it is.**
This is 4DVar, with the state at the start of the window as the only unknown.
The first notebook fits the eddies, and shows that a long window has many wrong answers that look right from close by.
The second opens up the gradient: what it costs in memory, how to trade memory for time, and how to check it.
The third stops pretending that the model is perfect, and lets it be nudged along the way.

**The essence.** One start decides everything, so the whole path has to fit.

**Objectives.** By the end of the chapter you can:
- fit a window, and start from several points when it is long;
- test a gradient against finite differences and against its own transpose;
- choose checkpoints from the memory you have;
- add a model-error term, and tell it apart from an observation bias.

**Key equations**
- Strong constraint: $\mathcal{J}(\vect{x}_0) = \frac{1}{2} \Vert \vect{x}_0 - \gvect{\mu}_x \Vert^2_{\gmat{\Sigma}_x^{-1}} + \frac{1}{2} \sum_{t} \Vert \vect{y}_t - h(\vect{x}_t) \Vert^2_{\gmat{\Sigma}_\varepsilon^{-1}}$ with $\vect{x}_{t+1} = f(\vect{x}_t)$
- The gradient runs backwards: $\gvect{\lambda}_t = \mat{F}_t^\top \gvect{\lambda}_{t+1} + \mat{H}_t^\top \gmat{\Sigma}_\varepsilon^{-1} (h(\vect{x}_t) - \vect{y}_t)$, and $\nabla \mathcal{J} = \gmat{\Sigma}_x^{-1} (\vect{x}_0 - \gvect{\mu}_x) + \gvect{\lambda}_0$
- The transpose test: $\langle \mat{F} \vect{u}, \vect{v} \rangle = \langle \vect{u}, \mat{F}^\top \vect{v} \rangle$ for any $\vect{u}$ and $\vect{v}$
- Weak constraint: $\vect{x}_{t+1} = f(\vect{x}_t) + \gvect{\eta}_t$, with $\frac{1}{2} \sum_t \Vert \gvect{\eta}_t \Vert^2_{\gmat{\Sigma}_\eta^{-1}}$ added to the cost

**Derivations.** vardax: [strong 4DVar](../06_strong_4dvar.md), [adjoint methods](../12_adjoint_methods.md), [weak 4DVar](../07_weak_4dvar.md).

**Where it breaks.** From a first guess that was 30 km out, a single start found the right trajectory in 19 of 40 five-day windows, and in none of the 15-day ones.
Ten starts found 30 and 9.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 9.1 ★ | Fit the start: strong-constraint 4DVar, from many starting points | verb | `StrongFourDVar` (model) | eddies | the cost along a window, wrong minima, many starts, growing the window | rework, [model-based 4DVar](01_model_based_4dvar_L63.ipynb), on `StrongFourDVar` |
| 9.2 ★ | The gradient through time: adjoints, memory, and how to test one | adverb | `RecursiveCheckpointAdjoint` (strategy) | eddies, QG | reverse mode by hand, checkpoints, two tests, how far back a gradient means anything | rework, [gradient horizon](https://jejjohnson.github.io/sesmax/window-horizon-table/) in sesmax, on `RecursiveCheckpointAdjoint` |
| 9.3 ★ | The model is wrong too: weak-constraint 4DVar | noun | `WeakFourDVar` (model) | QG | model error as an unknown, the dial between model and data, bias in the model | rework, [weak-constraint 4DVar](12_weak_constraint_4dvar_L63.ipynb), on `WeakFourDVar` |

(da-ch10)=
### 10 · Make it affordable

**Level 2 · adverb.** With fewer runs of the model.

**ELI5.**
Trying a new start means sailing the whole week again, and you can't afford many tries.
So you get clever.
You redraw the chart so that every direction is equally easy to walk in.
You use a rough, fast calculation for small moves and the full one only now and then.
Or you decide that the start must be one of a few sensible patterns, and only ask how much of each.

**What it is.**
A map of the ocean has thousands of unknowns, and every step of the search runs the model forwards and back.
The first notebook changes the coordinates so that the prior becomes a sphere.
The second solves a series of easy linear problems in place of one hard one, which is how weather centres do it.
The third keeps a handful of patterns, and the fourth replaces the grid by a network that gives the state at any place and time.

**The essence.** Fewer runs of the model, spent where they count.

**Objectives.** By the end of the chapter you can:
- read the condition number of a cost and predict how many steps it needs;
- write the inner and outer loops, and say when to stop each;
- choose a basis, and see what it can't represent;
- fit a field with no grid to scattered data.

**Key equations**
- Easier coordinates: $\vect{x}_0 = \gvect{\mu}_x + \mat{L} \vect{z}$ with $\gmat{\Sigma}_x = \mat{L} \mat{L}^\top$, so the prior term is $\frac{1}{2} \Vert \vect{z} \Vert^2$
- Its curvature: $\mat{I} + \mat{L}^\top \mat{H}^\top \gmat{\Sigma}_\varepsilon^{-1} \mat{H} \mat{L}$, which is never below one
- Incremental: minimise $\frac{1}{2} \Vert \delta \vect{x} - (\gvect{\mu}_x - \vect{x}^{(i)}) \Vert^2_{\gmat{\Sigma}_x^{-1}} + \frac{1}{2} \Vert \vect{r}^{(i)} - \mat{H}^{(i)} \delta \vect{x} \Vert^2_{\gmat{\Sigma}_\varepsilon^{-1}}$, then move to $\vect{x}^{(i+1)} = \vect{x}^{(i)} + \delta \vect{x}$ and linearise again
- Fewer unknowns: $\vect{x}_0 = \gvect{\mu}_x + \gmat{\Phi} \vect{z}$ with $D_z \ll D_x$
- No grid: $\vect{x}(\vect{s}, t) = g(\vect{s}, t; \gvect{\theta})$, with the misfit to the model's equations in the cost

**Derivations.** vardax: [incremental 4DVar](../08_incremental_4dvar.md), [reduced order](../23_reduced_order.md), [neural-field 4DVar](../22_neural_field_4dvar.md).

**Where it breaks.** With a smooth prior on a 48 × 48 map and 200 observations, conjugate gradients had not converged after 20,000 steps in the original coordinates.
After the change of coordinates they needed 106.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 10.1 | Easier coordinates: the control-variable transform | adverb | `IncrementalFourDVar` (model) | QG | whitening the prior, the condition number, steps before and after | new, on `IncrementalFourDVar` |
| 10.2 ★ | Linearise, solve, repeat: incremental 4DVar | adverb | `IncrementalFourDVar` (model) | QG | inner and outer loops, a coarse inner model, when it fails | new, on `IncrementalFourDVar` |
| 10.3 | Fewer unknowns: reduced bases | noun | `ReducedBasisFourDVar` (model) | QG | patterns from a long run, waves, wavelets, what falls outside | new, on `ReducedBasisFourDVar`, `eof_basis` |
| 10.4 | A field with no grid: neural-field 4DVar | noun | `NeuralFieldParameterization` (structure) | QG | coordinates in, state out; the equation as a penalty; point data | new, on `NeuralFieldParameterization`, [#88](https://github.com/jejjohnson/vardax/issues/88) |

(da-ch11)=
### 11 · Window after window

**Level 2 · verb.** Go from one window to the next.

**ELI5.**
One week is solved, and the next one begins.
You start it from where the last one ended, so nothing you learned is thrown away.
For tomorrow's search you only care about the end of the route.
For the inquiry you care about all of it, and you can go back over it with everything you now know.

**What it is.**
One notebook chains the windows of a gyre, and makes both products from them: a forecast, and a record of the past.
It also watches the first hours of each window.
A correction that the model doesn't like sends out waves, and they can be mistaken for weather.

**The essence.** The end of one window is the beginning of the next.

**Objectives.** By the end of the chapter you can:
- cycle 4DVar, and choose the window's length and overlap;
- keep the forecast's error bar honest from one window to the next;
- see a shock at the start of a window, and reduce it.

**Key equations**
- Hand over: $\gvect{\mu}_x^{(k+1)} = f_{1:T}(\vect{x}_0^{\star (k)})$, the end of window $k$'s best path
- A fixed $\gmat{\Sigma}_x$ is the same in every window, and the real error isn't

**Derivations.** vardax: [strong 4DVar](../06_strong_4dvar.md), [posterior covariance](../13_posterior_covariance.md). filterax: [assimilation cycle](https://jejjohnson.github.io/filterax/math/assimilation-cycle/).

**Where it breaks.** Still to be measured.
The suspect is the one from [chapter 3](#da-ch3): a correction out of balance loses a third of itself in waves.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 11.1 | Cycle it: forwards for a forecast, backwards for a record | verb | `VarDACycle` (setup) | QG, shallow water | overlap, the covariance between windows, the shock at the start | rework, [cycled assimilation](16_cycled_assimilation_L63.ipynb), on `VarDACycle`, `VarSmootherCycle` |

(da-part-4)=
## Part IV · Where they meet

*Which one, or both?*

**What it is.**
You can now solve the same problem in two ways.
This part puts them side by side, finds where they give the same answer, and then combines them.
It closes with one problem and every method, under one budget.

**The essence.** The two families are the same idea with different approximations.

**Objectives.** By the end of the part you can:
- prove the two agree on a linear problem, and find where they separate;
- mix a fixed covariance with an ensemble one;
- run a window without an adjoint;
- pick a method for a new problem, and defend the choice.

(da-ch12)=
### 12 · Filter or window

**Level 2 · verb.** Compare the filter with the window.

**ELI5.**
Two teams searched for the same lifeboat.
One corrected its chart at every sighting, and the other waited for all five and then fitted the route.
When the sea was calm, both named the same spot.
When it was full of eddies they didn't, and each could point to something the other had got wrong.

**What it is.**
The notebook gives both methods the same model, data and prior.
On El Niño, which is linear, they agree at the end of the window to rounding error.
On the eddies they part, and the notebook explains each gap by the approximation that causes it.

**The essence.** On a linear problem they agree, and elsewhere the difference tells you what each one assumed.

**Objectives.** By the end of the chapter you can:
- show the agreement to rounding error;
- trace a difference to its cause: a small ensemble, or a wrong minimum;
- count the model runs that each method needs.

**Key equations**
- The same endpoint: $f_{1:T}(\vect{x}_0^\star) = \gvect{\mu}_{T \mid T}$ for a linear, perfect model
- The bill: a filter needs $N_\mathcal{E}$ model runs per window, all at once, and a minimiser needs one run and one adjoint for every iteration, one after the other

**Derivations.** vardax: [strong 4DVar](../06_strong_4dvar.md), [weak 4DVar](../07_weak_4dvar.md), each on its linear check. filterax: [exact references](https://jejjohnson.github.io/filterax/math/exact-references/).

**Where it breaks.** From the same 30 km of doubt, a filter with 20 tuned members kept the eddies in all 60 runs.
A 15-day window from one start found them in none of 40.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 12.1 ★ | The same window, two ways: when they agree, and what each costs | verb | — | El Niño, eddies | one prior and one data set, agreement, two different ways to fail, cost | new |

(da-ch13)=
### 13 · Hybrids: take the best of both

**Level 2 · adverb.** By mixing the two families.

**ELI5.**
The old hand at the coastguard knows how boats usually drift in these waters.
The twenty sailors know what the sea is doing today.
He is never badly wrong and never quite up to date, and they are up to date but easily fooled, because there are only twenty of them.
So you average the two opinions, and it beats either one.

**What it is.**
A fixed covariance is full of old knowledge and knows nothing about today.
An ensemble covariance is about today and full of noise.
The first notebook mixes them.
The second runs the ensemble through the window and uses its members in place of an adjoint.
The third puts the mixture inside 4DVar, and asks where the ensemble comes from.
The fourth gets a Gauss–Newton step from an ensemble alone.

**The essence.** Old knowledge steadies a small ensemble, and the ensemble keeps old knowledge up to date.

**Objectives.** By the end of the chapter you can:
- mix two covariances, and tune the weight;
- build a 4DEnVar window, and say what it gives up without an adjoint;
- keep a hybrid's ensemble from drifting away from its analysis;
- replace a Jacobian by a regression on the members.

**Key equations**
- The mixture: $\gmat{\Sigma}_x = (1 - \beta) \gmat{\Sigma}_\text{fixed} + \beta \gmat{\rho} \circ \hat{\gmat{\Sigma}}_x$ with $0 \le \beta \le 1$
- 4DEnVar: $\vect{x}_t = \bar{\vect{x}}_t + \tilde{\mat{X}}_t^\top \vect{w}$ at every time, so the unknown is one weight per member and the model has already been run
- A Jacobian by regression: $\hat{\mat{H}} = \tilde{\mat{H}}^\top (\tilde{\mat{X}}^\top)^{+}$, with the pseudo-inverse of the members' deviations

**Derivations.** vardax: [OI and BLUE](../04_oi_blue.md), [incremental 4DVar](../08_incremental_4dvar.md). filterax: [localization](https://jejjohnson.github.io/filterax/math/localization/), [smoothers](https://jejjohnson.github.io/filterax/math/smoothers/).
Neither reference has a chapter on hybrids yet, and Bannister (2017), number 18 in the [references](../references.md), reviews them.

**Where it breaks.** On the gyre, five members alone had an error of 60% of its normal variation, far worse than a fixed covariance with a single forecast, at 25%.
Mixed together they reached 19%, as good as 20 members alone, and 20 members in a mixture reached 14%.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 13.1 ★ | Mix the covariances: the ensemble's and the fixed one | noun | `OptimalInterpolation` (model) | QG | old knowledge and today's, the weight, small ensembles | new, on `OptimalInterpolation`, `ThreeDVar` |
| 13.2 | A window without an adjoint: 4DEnVar | adverb | `OptimalInterpolation` (model) | QG | weights on members, localising in time, what is lost | new, on `OptimalInterpolation` |
| 13.3 ⚒ | Hybrid 4DVar, and who supplies the ensemble | adverb | `IncrementalFourDVar` (model) | QG | the mixture inside a window, two systems side by side, recentring | new, on `IncrementalFourDVar`, `LETKF` |
| 13.4 | Gauss–Newton without an adjoint: the iterative ensemble smoother | adverb | `IES` (strategy) | eddies | regression in place of a Jacobian, repeated steps, long windows | new, on `IES` |

(da-ch14)=
### 14 · Choose

**Level 2 · verb.** Choose a method, on one budget.

**ELI5.**
The coastguard has money for one system.
Every supplier brings a demonstration in which its own system wins.
So you give them all the same sea, the same sightings, the same computer and the same hour, and you write the rules down before anyone starts.

**What it is.**
One notebook runs everything so far on one gyre, with the same data and the same budget.
Each method is tuned on one year and judged on another.
The result is a table, and a short guide to which method fits which problem.

**The essence.** The same problem, data and budget for everyone, or the comparison means nothing.

**Objectives.** By the end of the chapter you can:
- run a fair comparison, with separate years for tuning and testing;
- read accuracy, error bars and cost together;
- choose a method from the problem: its size, its gradient, its nonlinearity and its noise.

**Derivations.** vardax: [problem setting](../01_problem_setting.md), on the seven methods. filterax: [diagnostics](https://jejjohnson.github.io/filterax/math/diagnostics/).

**Where it breaks.** Still to be measured, and the notebook's table will be the answer.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 14.1 ★ | Every method on one problem | verb | — | QG | one budget, tuning and test years, error, spread and cost | new |

(da-part-5)=
## Part V · Can you trust it?

*Are the error bars honest?*

**What it is.**
An analysis without an error bar is a picture, and an error bar that is wrong is worse than none.
This part gets error bars out of every method, checks them with the truth and then without it, and asks which observations earned their place.
It ends with data that lie.

**The essence.** A good answer knows how wrong it is.

**Objectives.** By the end of the part you can:
- put an error bar on the result of a minimisation;
- judge an ensemble with and without the truth;
- measure what each group of observations contributed;
- catch a bad report, and estimate a bias.

(da-ch15)=
### 15 · How sure are you?

**Level 2 · verb.** Check the error bars.

**ELI5.**
The forecaster says there is an 80% chance that the boat is inside the circle.
You can't judge that from one search.
Over a hundred searches, the boat should have been inside about eighty times.
If it was inside all hundred, the circles were too big, and if it was inside thirty times, somebody was showing off.
When the boat is never found you can still check something: how often the next sighting landed where you expected it.

**What it is.**
The first notebook takes an error bar from the curvature at the bottom of a cost, and compares it with an ensemble's.
The second scores an ensemble in a twin, where the truth is known.
The third is the one for real life: it uses only forecasts and data, and turns them into a likelihood that can compare whole models.
The fourth asks how much each observation moved the analysis.

**The essence.** Being right and knowing how right are two different scores.

**Objectives.** By the end of the chapter you can:
- compute a Laplace or Gauss–Newton covariance, and say when to distrust it;
- read a rank histogram: too narrow, too wide or biased;
- check a filter with innovations alone;
- rank groups of observations by the information they brought.

**Key equations**
- From the curvature: $\gmat{\Sigma}_{x \mid y} \approx \left( \gmat{\Sigma}_x^{-1} + \mat{H}^\top \gmat{\Sigma}_\varepsilon^{-1} \mat{H} \right)^{-1}$ at the minimum
- Without the truth: $\mathbb{E}[\vect{r}^\top \gmat{\Sigma}_y^{-1} \vect{r}] = D_y$ with $\gmat{\Sigma}_y = \mat{H} \gmat{\Sigma}_x \mat{H}^\top + \gmat{\Sigma}_\varepsilon$, if both covariances are right
- How likely the data were: $\log p(\vect{y}_{1:T}) = -\frac{1}{2} \sum_t \left( \vect{r}_t^\top \gmat{\Sigma}_{y,t}^{-1} \vect{r}_t + \log \lvert 2 \pi \gmat{\Sigma}_{y,t} \rvert \right)$
- What the data added: $\mathrm{tr}(\mat{H} \mat{G})$, the number of things you learned from $D_y$ observations

**Derivations.** vardax: [posterior covariance](../13_posterior_covariance.md), [uncertainty](../20_uncertainty.md). filterax: [diagnostics](https://jejjohnson.github.io/filterax/math/diagnostics/).

**Where it breaks.** A 15-day window from one start landed in a wrong minimum every time.
Its curvature claimed an error of 2 km, and the eddies were 20 km away.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 15.1 | Error bars from a minimum: Laplace, Gauss–Newton, ensembles | noun phrase | `LaplaceCovariance` (model) | eddies | curvature, what it can't see, error bars along the window | rework, [posterior uncertainty](14_posterior_uncertainty_L63.ipynb), on `LaplaceCovariance`, `GaussNewtonHessian` |
| 15.2 | When you know the truth: spread, rank histograms, CRPS | verb | `crps_ensemble` (primitive) | QG | spread against error, ranks, one score for both | new, on `rank_histogram`, `crps_ensemble` |
| 15.3 ★ | When you don't: innovations, and how likely the data were | verb | `innovation_statistics` (primitive) | QG | the innovation test, likelihood, comparing models and settings | new, on `innovation_statistics`, `log_likelihood` |
| 15.4 | Which observations helped? | verb | `dfs_from_gain` (primitive) | QG | information per observation, leaving a group out, where to look next | new, on `dfs_from_gain` |

(da-ch16)=
### 16 · Bad data

**Level 2 · adjective.** Wrong or biased: data that shouldn't be trusted as they are.

**ELI5.**
One report puts the lifeboat on a mountain, and you throw it out.
Another puts it 30 kilometres further than you expected, and that one is harder.
It might be a mistake, and it might be the first sign that you are wrong.
Then there is the plane whose compass is always two degrees off.
No single report of its looks strange, and only all of them together give it away.

**What it is.**
A Gaussian error believes every report, so one bad number can pull a whole map.
The first notebook rejects outliers or gives them less weight, and shows that the check has its own cost.
The second deals with an error that never averages out, and estimates it along with the state.

**The essence.** Doubt the report in proportion to how strange it is, and doubt yourself too.

**Objectives.** By the end of the chapter you can:
- write a background check, and choose its threshold;
- use an error model with heavier tails;
- estimate an instrument's bias, and say what is needed to tell it from the model's.

**Key equations**
- The check: drop $y_i$ when $\lvert r_i \rvert > k \sqrt{[\gmat{\Sigma}_y]_{ii}}$, with $k$ around 3 to 5
- Heavier tails: replace $\frac{1}{2} r^2$ by a penalty that grows more slowly, such as a Student-$t$ log-likelihood
- A bias: $\vect{y} = h(\vect{x}) + \vect{b} + \gvect{\varepsilon}$, with $\vect{b}$ added to the state and given its own prior

**Derivations.** vardax: [observation operators](../11_observation_operators.md), on bias between instruments. filterax: [diagnostics](https://jejjohnson.github.io/filterax/math/diagnostics/).

**Where it breaks.** One report 150 km out pushed the error on the eddies from 2.3 to 7.5 km on that day.
A check at four standard deviations removed the jump.
It also threw away good data whenever the filter was lost, and over clean runs the number of lost filters rose from 3 to 9 out of 60.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 16.1 | Outliers and quality control | adjective | `StudentTObs` (structure) | QG | the background check, robust errors, a check that rejects the truth | new, on `normalized_innovation`, `StudentTObs` |
| 16.2 ⚒ | An instrument with a bias | adjective | — | QG | a bias in the state, anchors, telling it from model error | new |

(da-part-6)=
## Part VI · Not Gaussian

*What if there are two likely answers?*

**What it is.**
Everything so far moves a mean and a spread.
This part drops both, and describes what you know by a cloud of particles that can take any shape.
It works beautifully for a few variables and fails suddenly for many, and the six notebooks are about both halves of that sentence.

**The essence.** Let the cloud take any shape, and watch how many particles still count.

**Objectives.** By the end of the part you can:
- run a particle filter and tell when it has collapsed;
- steer particles towards the next observation;
- use particles on a map, one neighbourhood at a time;
- smooth a record and estimate parameters with particles.

(da-ch17)=
### 17 · Particles

**Level 2 · noun phrase.** An answer of any shape, held by weighted particles.

**ELI5.**
The current splits at an island, and the lifeboat went one way or the other.
An average of the two is a spot on the beach.
So you put a hundred toy boats in the water and let them all drift.
When a sighting comes in, the toys near it count for more and the others for less.
After a few sightings almost all the weight sits on one or two toys, so you copy the good ones and drop the rest, and you hope that you never drop the branch that was right.

**What it is.**
Stommel's two-box ocean is the example, because its overturning is either on or off and the data may not say which.
The first notebook weights and resamples.
The second looks at the next observation before it moves the particles.
The third takes particles to a map, by working locally.
The fourth moves the cloud in place of weighting it.
The last two look back in time and estimate the model's parameters, with nothing assumed Gaussian.

**The essence.** Weight what fits, copy what is left, and count how many remain.

**Objectives.** By the end of the chapter you can:
- follow the effective number of particles, and resample by it;
- show why the number you need explodes with the number of observations;
- choose a better proposal, or a local update;
- sample whole histories, and parameters with them.

**Key equations**
- Weights: $w_t^{(n)} \propto w_{t-1}^{(n)} p(\vect{y}_t \mid \vect{x}_t^{(n)})$
- How many still count: $N_\text{eff} = 1 / \sum_n (w^{(n)})^2$
- Look first: draw from $q(\vect{x}_t \mid \vect{x}_{t-1}, \vect{y}_t)$ and weight by $p(\vect{y}_t \mid \vect{x}_t) p(\vect{x}_t \mid \vect{x}_{t-1}) / q$
- The likelihood comes for free: $\hat{p}(\vect{y}_t \mid \vect{y}_{1:t-1}) = \sum_n w_{t-1}^{(n)} p(\vect{y}_t \mid \vect{x}_t^{(n)})$, which is what particle MCMC needs

**Derivations.** filterax: [Feynman–Kac models](https://jejjohnson.github.io/filterax/math/feynman-kac/), [particle filter](https://jejjohnson.github.io/filterax/math/particle-filter/), [particle smoothers](https://jejjohnson.github.io/filterax/math/particle-smoothers/), [particle MCMC](https://jejjohnson.github.io/filterax/math/particle-mcmc/).

**Where it breaks.** Take 1000 particles and one round of observations.
For one two-box ocean, 530 of them still count.
For five independent ones it is 14, for ten it is 2, and for twenty a single particle holds nearly all the weight.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 17.1 | Weight, then resample | verb | `particle_filter` (algorithm) | boxes | weights, the effective number, when to resample, two peaks kept | new, on `particle_filter`, `bootstrap` |
| 17.2 | Look before you move: guided and auxiliary filters | adverb | `guided` (setup) | boxes | proposals that see the data, an ensemble filter as a proposal | new, on `guided`, `auxiliary`, `EnKFProposal` |
| 17.3 | Too many dimensions: the local particle filter | adverb | `localized_particle_filter` (algorithm) | QG | collapse on a map, local weights, joining the pieces | rework, [localised SMC](https://jejjohnson.github.io/filterax/notebooks/smc-lorenz96-localized/) in filterax, on `localized_particle_filter` |
| 17.4 ⚒ | Move the particles: transport | adverb | — | boxes | optimal transport in place of resampling, what it keeps and what it costs | new |
| 17.5 | Look back: particle smoothers | verb | `backward_sample` (primitive) | boxes | ancestors that run out, backward sampling, when did it switch off? | new, on `genealogy`, `backward_sample` |
| 17.6 | Fit the model too: particle MCMC | verb | `pmmh` (algorithm) | boxes | a noisy likelihood that is still exact, tuning, Gibbs | new, on `pmmh`, `particle_gibbs` |

(da-part-7)=
## Part VII · The model has unknowns

*What if the state isn't all you're missing?*

**What it is.**
Models come with numbers that nobody has measured, such as a growth rate, a drag or a threshold.
This part estimates them from the same data that correct the state.
It starts by asking whether the data can tell at all, goes through the methods that need no gradient, and ends with the settings of the assimilation itself.

**The essence.** An unknown number in the model is one more thing to estimate, if the data can see it.

**Objectives.** By the end of the part you can:
- test whether a parameter can be found from your data;
- fit parameters with an ensemble, with honest error bars;
- tune the weights of an assimilation by gradient;
- train something through a filter, and know how far back to go.

(da-ch18)=
### 18 · Parameters

**Level 2 · noun.** The unknown numbers inside the model.

**ELI5.**
You don't know how much the wind pushes the lifeboat, because you don't know how high it sits in the water.
If it keeps turning up downwind of where you expected, you can work that out.
But suppose you don't know the strength of the current either.
Then a light boat in a weak current and a heavy one in a strong current make the same track, and no number of sightings of that kind will tell them apart.

**What it is.**
A small plankton model has five unknown rates, and a satellite sees only the chlorophyll.
The first notebook finds out which rates the data can fix, before anyone tries to fit them.
The other three fit them with ensembles, which need no gradient of the model.
The plainest method finds the best values and loses the error bars, so the last two notebooks are about getting those back.

**The essence.** First ask whether the data can tell, then ask how sure they are.

**Objectives.** By the end of the chapter you can:
- find the combinations of parameters that the data can't separate;
- run ensemble Kalman inversion, and stop it in time;
- say which methods return the right spread, and why;
- sample a posterior with tempered steps.

**Key equations**
- State and parameters together: $\vect{z} = (\vect{x}, \gvect{\theta})$, with a parameter that moves only when it is corrected
- Can the data tell? Look for small eigenvalues of $\mat{J}^\top \gmat{\Sigma}_\varepsilon^{-1} \mat{J}$, with $\mat{J} = \partial h(\vect{x}_{1:T}) / \partial \gvect{\theta}$
- Ensemble Kalman inversion: $\gvect{\theta}^{(e)} \leftarrow \gvect{\theta}^{(e)} + \hat{\gmat{\Sigma}}_{\theta h} (\hat{\gmat{\Sigma}}_h + \alpha_i \gmat{\Sigma}_\varepsilon)^{-1} (\vect{y} - h(\gvect{\theta}^{(e)}))$, repeated
- ES-MDA: the same step with fresh noise $\sqrt{\alpha_i} \gvect{\varepsilon}$ on the data and $\sum_i 1 / \alpha_i = 1$, so the data are used exactly once

**Derivations.** filterax: [ensemble Kalman processes](https://jejjohnson.github.io/filterax/math/ensemble-kalman-processes/), [inversion example](https://jejjohnson.github.io/filterax/math/inversion-example/), [tempered SMC](https://jejjohnson.github.io/filterax/math/tempered-smc/). vardax: [observation model](../02_observation_model.md), on parameters.

**Where it breaks.** From two years of chlorophyll with 10% errors, the plankton's growth rate came out as uncertain by 89% and its half-saturation by more than 900%.
Measuring the nutrient as well fixed the grazers' loss rate, from 92% to 10%, and hardly helped those two, because raising one hides a rise in the other.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 18.1 | Can the data tell? Joint estimation and identifiability | adjective | — | plankton | sensitivities, combinations that hide, which measurement to add | rework, [parameter estimation](09_param_estimation_L63.ipynb) |
| 18.2 | No gradient: ensemble Kalman inversion, and when to stop | adverb | `EKI` (strategy) | plankton | derivative-free steps, staying in the ensemble's span, fitting the noise | new, on `EKI`, `TEKI`, `DataMisfitController` |
| 18.3 | The family, and ES-MDA: which get the error bars right? | adverb | `UKI` (strategy) | plankton | inversion, sigma points, fresh noise on the data, spread against the exact one | new, on `EKI`, `UKI`, `ETKI` |
| 18.4 | Sample, don't collapse: EKS and tempered SMC | adverb | `EKS` (strategy) | plankton | a sampler with no gradient, tempering, weights that stay alive | rework, [tempered SMC against EKI](https://jejjohnson.github.io/filterax/notebooks/smc-tempered-vs-eki/) in filterax, on `EKS`, `TemperedSMC` |

**Note on 18.3.** On a small linear problem with a known answer, ES-MDA returned the right spread with 1, 4 and 16 steps.
Plain inversion returned between 0.2 and 0.7 of it.

(da-ch19)=
### 19 · Settings

**Level 2 · noun.** The settings of the method itself.

**ELI5.**
How much should you trust the planes, and how much the currents?
So far somebody picked those numbers.
You could take last year's searches, try a setting, see how well it would have done, and turn each knob towards better.
That works, as long as you remember that a search is a long chain of events, and that a tiny change at the start can't be traced forever.

**What it is.**
The weights of a cost, the inflation of a filter and a part of the model are all things you can train.
The first notebook puts one optimisation inside another.
The second takes the gradient through a filter, and finds where it stops meaning anything.

**The essence.** Turn the knobs by gradient, but not through too long a chain.

**Objectives.** By the end of the chapter you can:
- differentiate the answer of a minimisation without storing its steps;
- learn covariances from past data, and test them on other data;
- train through a filter, and choose how far back to go.

**Key equations**
- One problem inside another: $\min_{\gvect{\theta}} \mathcal{L}(\vect{x}^\star(\gvect{\theta}))$ with $\vect{x}^\star(\gvect{\theta}) = \arg\min_{\vect{x}} \mathcal{J}(\vect{x}; \gvect{\theta})$
- Skip the steps: $\frac{\partial \vect{x}^\star}{\partial \gvect{\theta}} = -\left( \nabla^2_{\vect{x}} \mathcal{J} \right)^{-1} \frac{\partial}{\partial \gvect{\theta}} \nabla_{\vect{x}} \mathcal{J}$ at the minimum
- Train a filter on its own forecasts: $\max_{\gvect{\theta}} \sum_t \log p(\vect{y}_t \mid \vect{y}_{1:t-1}; \gvect{\theta})$

**Derivations.** vardax: [adjoint methods](../12_adjoint_methods.md), on inner minimisers. filterax: [differentiable filters](https://jejjohnson.github.io/filterax/math/differentiable/).

**Where it breaks.** A filter that stayed within 3 km of the eddies for 60 days had a gradient of about $10^{11}$ from its first day to its last.
A real push of 100 m at the start moved the end by only 4 km, so the gradient was exact and useless.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 19.1 | Learn the weights in the cost: bilevel | verb | `ImplicitAdjoint` (strategy) | QG | the inner and outer problem, implicit gradients, training and test data | rework, [bilevel optimisation](10_bilevel_opt_L63.ipynb), on `ImplicitAdjoint` |
| 19.2 | Train through a filter | verb | `differentiable_assimilate` (algorithm) | eddies | likelihood as a loss, gradients that explode, cutting them short | new, on `differentiable_assimilate`, `TruncatedAdjoint` |

(da-part-8)=
## Part VIII · Learn the parts

*Which piece should a network replace?*

**What it is.**
A data assimilation system has a model, a prior, an instrument and a solver, and a network can stand in for any of them.
This part replaces one at a time and keeps the others, so that each gain and each loss has a known cause.
It ends with a network that replaces the lot, and with the tests that everything learned has to pass.

**The essence.** Replace one piece, keep the rest, and test it before you trust it.

**Objectives.** By the end of the part you can:
- add a learned term to a model, and train it through the solver;
- use a learned prior, in either method;
- unroll a solver, or learn only its step;
- refuse a learned piece that fails its tests.

(da-ch20)=
### 20 · The model

**Level 2 · noun.** The model, with a learned part.

**ELI5.**
Your chart of the currents leaves out the small eddies, because there was no room to draw them.
They still push the lifeboat.
You can't put them on the chart, but you can learn from old searches which way boats tend to stray.
A cheap copy of the chart is another matter.
It's faster to use, and you'd better check that it bends in the same places as the real one.

**What it is.**
The first notebook adds a small network to a coarse gyre, to stand for the eddies that the grid can't hold.
The second replaces a whole model, or a whole instrument, with something fast, and shows why the right numbers aren't enough.
An assimilation uses the slope of the model as well as its value.

**The essence.** Learn what the model lacks, and check its slope as well as its value.

**Objectives.** By the end of the chapter you can:
- train a closure on tendencies, then through the solver, and compare the two;
- train a fast stand-in on values and slopes;
- say what happens to an analysis when the slope is wrong.

**Key equations**
- A closure: $\dot{\vect{x}} = f(\vect{x}) + g(\vect{x}; \gvect{\theta})$
- The value test: $\Vert g_\text{emu}(\vect{x}) - f(\vect{x}) \Vert / \Vert f(\vect{x}) \Vert$ is small on states it hasn't seen
- The slope test: the same for $\partial g_\text{emu} / \partial \vect{x}$ against $\partial f / \partial \vect{x}$

**Derivations.** vardax: [six-step cycle](../14_six_step_cycle.md), [physical models](../19_physical_models.md).

**Where it breaks.** Still to be measured on the gyre.
The reference's [six-step chapter](../14_six_step_cycle.md) gives a warning: a stand-in with one constant off by 2% has a forward error of only 0.0007, so the value test barely notices it.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 20.1 | Missing physics: neural closures | noun | — | QG | what a coarse grid drops, offline and online training, long-run stability | rework, [neural closures](13_neural_closure_L96.ipynb) |
| 20.2 | A fast stand-in: for the model, or for the instrument | noun | `plumax.lagrangian.FootprintEmulator` (model) | QG, methane plume | values and slopes, states it has never seen, when it pays | new, on `FootprintEmulator` in [plumax](https://jejjohnson.github.io/plumax/) |

(da-ch21)=
### 21 · The prior

**Level 2 · noun.** The prior, learned from past states.

**ELI5.**
An old sailor looks at your chart and says that the sea never looks like that.
He can't give you a formula, but he has seen ten thousand days of it.
You'd like that instinct inside your method, so that it only offers maps that could be real.
The danger is the day that nobody has seen before.

**What it is.**
A Gaussian prior knows how things vary together, and knows nothing about fronts and eddies.
The first notebook learns a small space in which real states live, and does the assimilation there, with 3DVar and with an ensemble.
The second learns a prior from which states can be drawn, and steers the drawing with the data.

**The essence.** Let past states say what is plausible, and the data say what is true.

**Objectives.** By the end of the chapter you can:
- train an autoencoder on a long run, and assimilate in its small space;
- see what the small space can't show;
- sample from a learned prior, guided by observations.

**Key equations**
- The small space: $\vect{x} = g_\text{dec}(\vect{z})$, and minimise $\frac{1}{2} \Vert \vect{z} - \gvect{\mu}_z \Vert^2_{\gmat{\Sigma}_z^{-1}} + \frac{1}{2} \Vert \vect{y} - h(g_\text{dec}(\vect{z})) \Vert^2_{\gmat{\Sigma}_\varepsilon^{-1}}$
- A learned prior steered by data: $\nabla_{\vect{x}} \log p(\vect{x} \mid \vect{y}) = \nabla_{\vect{x}} \log p(\vect{x}) + \nabla_{\vect{x}} \log p(\vect{y} \mid \vect{x})$

**Derivations.** vardax: [latent assimilation](../18_latent_da.md). filterax: [latent assimilation](https://jejjohnson.github.io/filterax/math/latent-da/).

**Where it breaks.** Still to be measured.
The test will be a state from outside the training years.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 21.1 | States that look right: autoencoders and latent assimilation | noun | `LatentETKF` (strategy) | QG | the small space, latent 3DVar and filters, what it can't represent | rework, [prior pre-training](07_prior_pretraining_L63.ipynb), on `LatentETKF` |
| 21.2 ⚒ | A generative prior: diffusion and scores | noun | — | QG | learning a score, guidance by data, samples in place of one map | new |

The [maps series](https://jejjohnson.github.io/gauss_flows/maps-tutorials/) does the same with invertible maps, for a small set of patterns.

(da-ch22)=
### 22 · The solver

**Level 2 · adverb.** By a solver that has learned how to walk.

**ELI5.**
The search team has done this a thousand times.
They no longer try every direction.
They glance at the chart, the sightings and the last move, and they know roughly where to go next.
Ten good moves take them where a careful beginner needs two hundred.
You want to copy that habit, and still end up at an answer that fits the sightings.

**What it is.**
A minimiser takes many small steps, and every one costs a gradient.
The first notebook writes a fixed number of steps as a network and trains the prior and the steps together, which is 4DVarNet.
The second keeps the cost you wrote by hand and learns only how to walk down it.

**The essence.** Learn how to walk, and decide separately whether to learn where the bottom is.

**Objectives.** By the end of the chapter you can:
- train an unrolled solver end to end, on maps with gaps;
- compare it with a tuned classical method at the same cost;
- learn a descent rule for a fixed cost, and check that it still reaches the minimum.

**Key equations**
- The cost: $\mathcal{J}(\vect{x}) = \Vert \vect{m} \circ (\vect{y} - \vect{x}) \Vert^2 + \beta_p \Vert \vect{x} - g_\text{ae}(\vect{x}; \gvect{\theta}) \Vert^2$, with a mask $\vect{m}$ and a learned prior $g_\text{ae}$
- The learned step: $\vect{x}^{(i+1)} = \vect{x}^{(i)} - g_\text{mod}(\nabla \mathcal{J}(\vect{x}^{(i)}), \vect{c}^{(i)})$, with a memory $\vect{c}$
- Training: $\min_{\gvect{\theta}} \Vert \vect{x}^{(N_\text{iter})} - \vect{x}_\text{true} \Vert^2$ over many examples

**Derivations.** vardax: [4DVarNet](../09_4dvarnet.md), [learned descent](../24_learned_descent.md), [adjoint methods](../12_adjoint_methods.md).

**Where it breaks.** Still to be measured.
The tests will be more steps than it was trained with, and gaps of a new shape.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 22.1 | Unroll it and train it: 4DVarNet | adverb | `FourDVarNet2D` (model) | QG | steps as layers, gradients through the solver, a fair baseline | rework, notebooks [02](02_unrolling_vs_fixedpoint_L63.ipynb) to [06](06_end_to_end_L96.ipynb) and [08](08_classical_4dvar_vs_4dvarnet_L63.ipynb), on `FourDVarNet2D` |
| 22.2 | Learn only the step: learned descent | adverb | `learned_descent` (algorithm) | QG | your cost, a learned walk, speed against a guarantee | rework, [learning the gradient update](11_gradient_learning_L63.ipynb), on `learned_descent` |

(da-ch23)=
### 23 · All of it

**Level 2 · adverb.** In one pass, with no solver at all.

**ELI5.**
After enough searches, a new recruit can look at the sightings and point at the chart at once.
It's impressive, and often right.
You still wouldn't send a ship on that alone, until you had tried the recruit on searches where you know the answer.
You'd also want to know how often the recruit's 80% really is 80%.

**What it is.**
The first notebook trains a network on simulated pairs of states and data, so that it returns a whole posterior in one pass.
The second collects the tests from the series into gates, for anything learned: values, slopes, agreement with a trusted solver, and calibration.

**The essence.** Pay once for training and answer at once, after passing the tests.

**Objectives.** By the end of the chapter you can:
- train an amortised posterior, and compare it with a slow and careful one;
- run simulation-based calibration;
- write a gate that stops a bad network from being used.

**Key equations**
- Training: $\min_{\gvect{\nu}} -\mathbb{E}_{p(\vect{x}) p(\vect{y} \mid \vect{x})} \left[ \log q(\vect{x} \mid \vect{y}; \gvect{\nu}) \right]$
- Calibration: over many simulated pairs, the rank of the true value among draws from $q$ is uniform

**Derivations.** vardax: [amortized inference](../10_amortized_inference.md), [six-step cycle](../14_six_step_cycle.md).

**Where it breaks.** Still to be measured.
The test will be data that the simulator could never have made.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 23.1 | Skip the solver: amortised posteriors | adverb | `AmortizedPosterior` (model) | plankton | simulated pairs, one pass, what happens off the training data | rework, [amortized posterior](17_amortized_posterior_L63.ipynb), on `AmortizedPosterior` |
| 23.2 | Test before you trust: gates for anything learned | verb | `simulation_based_calibration` (primitive) | QG | values, slopes, agreement, calibration, in that order | new, on `assert_adjoint_calibrated`, `assert_posterior_agreement`, `simulation_based_calibration` |

(da-part-9)=
## Part IX · Put it to work

*Does it hold up on a real problem?*

**What it is.**
Three capstones, one each for the sea, the air and the land.
Each takes one problem from the raw data to a number with an error bar, and uses whatever earlier parts it needs.
They stand alone and can be read in any order.

(da-ch24)=
### 24 · Ocean

**Level 1 · sentence.** Sea-level maps from satellite tracks.

**ELI5.**
A satellite measures the height of the sea along a thin line, and comes back to the same line ten days later.
In between, the eddies have moved.
You want a map of the whole sea for every day.
Drawing smooth curves between the lines gives you something, and knowing how eddies move gives you more.

**What it is.**
The notebook maps sea level from satellite tracks, starting with the smooth curves that are used in practice.
It adds a QG model in a window and then a learned solver, and scores them all on tracks that were held back.
It needs a finer grid than the rest of the series.

**The essence.** Between the tracks, the physics fills the gap.

**Objectives.** By the end of the chapter you can:
- build the track operator and the split into training and held-back tracks;
- beat optimal interpolation, or show that you can't;
- say which scales a map really resolves.

**Key equations**
- Sea level and flow: $\eta = f_0 \psi / g$, and the model moves $q = \nabla^2 \psi - \psi / L_d^2 + \beta s_2$, with a deformation radius $L_d$
- A score by scale: the power spectrum of the error over that of the signal, at each wavelength

**Derivations.** vardax: [sea-level example](../16_ssh_example.md), [OceanBench](../21_oceanbench.md).

**Where it breaks.** Still to be measured.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 24.1 | Sea-level maps from satellite tracks | sentence | — | QG, finer grid | tracks, held-back data, interpolation against physics against learning | new |

(da-ch25)=
### 25 · Atmosphere

**Level 1 · sentence.** A methane rate over time, from several satellites.

**ELI5.**
A gas well leaks, and nobody knows how much or since when.
Every few days a different satellite passes over and sees a smudge.
One sees fine detail on clear days only, another sees a blur almost every day, and they don't agree with each other.
You have to put the smudges in order, allow for the wind on each day, and say how the leak has changed.

**What it is.**
The unknown is an emission rate that changes slowly, and each overpass is one observation of it through the wind and an instrument.
The notebook builds the operator for each sensor, gives each one a bias, and runs the filter and the smoother of Part II.
It ends with the total released, which is the number people ask for.

**The essence.** Many poor looks at one leak make one good record.

**Objectives.** By the end of the chapter you can:
- turn a plume image into an observation of a rate;
- combine sensors with different footprints, errors and biases;
- report a rate over time and a total, with error bars.

**Key equations**
- A rate that stays positive: $\log Q_{t+1} = \log Q_t + \eta_t$
- One overpass: $\vect{y}_t = Q_t \vect{h}(\vect{v}_t) + b_{i(t)} + \gvect{\varepsilon}_t$, for wind $\vect{v}_t$ and the bias $b_i$ of sensor $i$

**Derivations.** vardax: [methane example](../17_methane_example.md), [observation operators](../11_observation_operators.md).

**Where it breaks.** Still to be measured.
The suspect is the wind, because an error in its speed goes straight into the rate.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 25.1 | One leak, several satellites: a methane rate over time | sentence | — | methane plume | one operator per sensor, wind errors, biases, the total | new, with [plumax](https://jejjohnson.github.io/plumax/) |

(da-ch26)=
### 26 · Land

**Level 1 · sentence.** Soil moisture between the rains.

**ELI5.**
Soil is a bucket.
Rain fills it, the sun and the roots empty it, and when it's full the rest runs off.
A satellite feels how wet the top few centimetres are every couple of days, and the farmer wants to know about the roots.
The rain gauge is in the next village, so you don't quite know what went in either.

**What it is.**
The model is one bucket per layer, and the satellite sees only the top one.
The notebook corrects the deep layer from the surface, treats the rain as uncertain, and estimates how fast the soil drains.
The bucket has a floor and a rim, so the limits from [chapter 4](#da-ch4) come back.

**The essence.** The surface you can see tells you about the water you can't.

**Objectives.** By the end of the chapter you can:
- correct a layer that is never observed;
- put the error where it belongs, in the rain;
- keep a state between its limits.

**Key equations**
- The bucket: $\dot{W} = P - E(W) - D(W)$, with rain $P$, evaporation $E$ and drainage $D$, and $0 \le W \le W_\text{max}$
- Uncertain rain: $P = \hat{P} e^{\eta}$, so a dry day stays dry

**Derivations.** filterax: [Kalman update](https://jejjohnson.github.io/filterax/math/kalman-update/), [inflation](https://jejjohnson.github.io/filterax/math/inflation/).

**Where it breaks.** Still to be measured.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 26.1 | Soil moisture between the rains | sentence | — | soil bucket | surface to roots, uncertain rain, limits, a drainage rate | new |

(da-left-out)=
## What this page leaves out

These subjects touch data assimilation and are taught elsewhere, or not at all, on purpose.

- **Taught in the [linear-algebra series](https://jejjohnson.github.io/gaussx/tutorials/):** how the matrices are stored and solved, and the Kalman filter as linear algebra.
- **Taught in the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/):** kriging, kernels in space and time, and learning their parameters.
- **Taught in the [Gaussianization series](https://jejjohnson.github.io/gauss_flows/tutorials/):** how to build flows and diffusion models.
- **Taught in the [maps series](https://jejjohnson.github.io/gauss_flows/maps-tutorials/):** learned priors from invertible maps, for reduced-order filters and windows.
- **Reference pages, not tutorials:** the proofs, and the full list of adjoint strategies.
- **Not planned:** running at the scale of a weather centre, coupled ocean and atmosphere systems, and foundation models for the weather.
- **No Lorenz systems.** They are easy to run and describe nothing you could go and look at.

(da-build-list)=
## What has to be built first

Five notebooks carry a ⚒.

| For | What is missing | Issue |
| --- | --- | --- |
| 7.1 | model noise for each member, after the forecast and before the correction | [filterax#253](https://github.com/jejjohnson/filterax/issues/253) |
| 13.3 | a hybrid prior for a window, and the loop that recentres its ensemble | [vardax#349](https://github.com/jejjohnson/vardax/issues/349) |
| 16.2 | an instrument bias estimated with the state, in either library | [vardax#350](https://github.com/jejjohnson/vardax/issues/350) |
| 17.4 | a transport step in place of resampling | [filterax#255](https://github.com/jejjohnson/filterax/issues/255) |
| 21.2 | sampling from a learned prior, guided by data | [vardax#351](https://github.com/jejjohnson/vardax/issues/351) |

Two more notebooks can be written without new code, and would be shorter with it.
Notebook 13.1 needs a localised ensemble covariance that optimal interpolation and 3DVar can use directly, and 18.3 has to write the ES-MDA step itself.

The small systems are a few lines each, and start inside their notebooks.
QG and shallow water come from sesmax, through its adapters for both libraries.

(da-written)=
## Where the written notebooks go

The sidebar holds 17 notebooks, nearly all on Lorenz-63 and Lorenz-96, and each sits under the chapter that takes over its subject until its replacement is written. A chapter without a notebook yet is only listed here.
None is lost, and the table says which notebook takes over its subject.

| Written notebook | Goes into |
| --- | --- |
| [01](01_model_based_4dvar_L63.ipynb) Model-based 4DVar | 9.1 |
| [02](02_unrolling_vs_fixedpoint_L63.ipynb) to [06](06_end_to_end_L96.ipynb), [08](08_classical_4dvar_vs_4dvarnet_L63.ipynb) 4DVarNet | 22.1 |
| [07](07_prior_pretraining_L63.ipynb) Prior pre-training | 21.1 |
| [09](09_param_estimation_L63.ipynb) Parameter estimation | 18.1 |
| [10](10_bilevel_opt_L63.ipynb) Bilevel optimisation | 19.1 |
| [11](11_gradient_learning_L63.ipynb) Learning the gradient update | 22.2 |
| [12](12_weak_constraint_4dvar_L63.ipynb) Weak-constraint 4DVar | 9.3 |
| [13](13_neural_closure_L96.ipynb) Neural closures | 20.1 |
| [14](14_posterior_uncertainty_L63.ipynb) Posterior uncertainty | 15.1 |
| [15](15_observation_operators.ipynb) Observation operators | 2.1, 2.3 |
| [16](16_cycled_assimilation_L63.ipynb) Cycled assimilation | 3.2, 11.1 |
| [17](17_amortized_posterior_L63.ipynb) Amortized posterior | 23.1 |
