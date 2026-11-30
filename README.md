# How to use

1. Install python. My recommendation is Anaconda.
2. In a console with python activated (e.g., in Anaconda prompt), type
```
cd [directory]
```
Then press enter to run this command

Where directory is the folder solar_packing.py lies in. Click the file explorer address at the top, copy it in place of the directory

3. Copy into the console and run
```
pip install -r requirements.txt
```
4. To use the tool, copy over and run
```
python solar_packing.py
```

In the opened gui, type in how many of each panel you have at each level. Then press the 'optimise' button.

You can also use the command line

```
python solar_packing.py --cli normal:1:6 normal:3:2 advanced:1:3
```

Each argument is `TYPE:LEVEL:COUNT`, with `TYPE` either `normal` or
`advanced`. The options are:

- `--time S`: the time limit in seconds (default 30).
- `--seeds N`: the number of searches run side by side (default 4).
- `--boost P`: the boost per touching panel, in percent (default 35).
- `--json`: print the full result as JSON instead of a table.

The table lists every panel with its level, its position (`x,y` is the
panel's bottom-left tile, with y counting upwards), its neighbours, and its base and boosted output.

# How it works

The scope of this script is to optimise the total solar panel output with the upgrade 'solar array'.

This script does not take into consideration station coverage/belt routing limits on the shape. Packing shapes into irregular regions with obstacles is generally NP-hard.

An exact LIP solve is too slow, so a heuristic method is used. The optimality of the result cannot be guaranteed.

It works by separating the problem into two steps: optimise for the maximum number of adjacencies, then assign the building levels based on the number of adjacencies. 

The geometric optimisation is done in the following way:

1. Build an initial layout greedily
2. Anneal the panels with random restarts. This mostly involves moving a panel to a new legal spot

By default, 4 seeds are attempted in paralle, the best result is kept. This choice only depends on the number of fast cores in your computer.
For 6 or fewer panel, a mixed-integer linear programming method is used instead to find the exact solution.