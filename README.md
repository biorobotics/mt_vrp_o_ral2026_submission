# Code for Optimal Solutions for the Moving Target Vehicle Routing Problem with Obstacles via Lazy Branch-and-Price

Note: this file is best viewed in a markdown viewer, e.g. https://github.com/joeyespo/grip. The code has been tested on Ubuntu 22.04.5.

## Dependencies
Python 3.10.12

Mosek 10.2. We believe we used the installation instructions here: https://docs.mosek.com/latest/install/installation.html. You need to perform the General Setup. Put the mosek folder in the "\~" directory.

CGAL 6.0

```cmd
pip install gurobipy==12.0.0
pip install scipy==1.15.1
pip install opencv-python==4.10.0.84
pip install shapely==2.0.6
pip install prtpy==0.8.3
```

This code uses pybind11. The experiments in the paper used pybind11 2.11.1 packaged with drake 1.26.0-1, which we installed via apt, as detailed here: https://drake.mit.edu/apt.html. We have also tested the code using pybind11 3.0.1, which can be installed as follows:
```cmd
pip install pybind11==3.0.1
```

Upon cloning this repo, go to the root directory of the repo and run
```cmd
mkdir -p data/tmp
```

The repository https://bitbucket.org/dharabor/pathfinding/src/master/ needs to be cloned into a folder located at "\~/polyanya", i.e. the "anyangle" folder in the linked repo must be contained at "\~/polyanya/anyangle". Then you need to go into polyanya/anyangle/polyanya and run

```cmd
make fast
```

Then go into polyanya/anyangle/polyanya/utils and run
```cmd
make fast
```

Another dependency is Gurobi (we used 12.0.3). Follow the instructions here: https://support.gurobi.com/hc/en-us/articles/4534161999889-How-do-I-install-Gurobi-Optimizer. We require the full installation, not python only. Put the gurobi1203 folder in the "\~" directory.

Now create the following symlinks
```cmd
sudo ln -sf /usr/include/eigen3/Eigen /usr/local/include/Eigen
sudo ln -sf /usr/include/eigen3/unsupported /usr/local/include/unsupported
```

## Compilation
In the root folder of the repo, run the following:
```cmd
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR=~/.local/lib/python3.10/site-packages/pybind11/share/cmake/pybind11/
make -j10
```

## Downloading instances
In the data folder, run
```cmd
mkdir 11_15_2026
mkdir 11_16_2026
mkdir 11_17_2026
```
Download the mt_vrp_o_instances_more_capacity.zip file at https://drive.proton.me/urls/7S2EM9GC98#iC46Gaidqch2 and extract it inside the 11_15_2026 folder. Download the mt_vrp_o_instances_more_capacity_maze.zip file at https://drive.proton.me/urls/8RHFCX8ZSM#xpeB59thXoAg and extract it inside the 11_15_2026 folder. Download the mt_vrp_o_instances_more_capacity_reduce_num_targets_from_15.zip file at https://drive.proton.me/urls/5AVFKWEJNC#Hav0EHDUiQUt and extract it inside the 11_15_2026 folder. Download the mt_vrp_o_instances_more_capacity_reduce_num_targets_from_15_maze.zip file at https://drive.proton.me/urls/ADCTYSQ5E0#RdZDZxkb1kSF and extract it inside the 11_15_2026 folder. Download the mt_vrp_o_instances_more_capacity_reduce_num_targets_from_12.zip file at https://drive.proton.me/urls/PWVV9ZPRC0#ALLgxhdYtgmS and extract it inside the 11_15_2026 folder. Download the mt_vrp_o_instances_more_capacity_reduce_num_targets_from_12_maze.zip file at https://drive.proton.me/urls/H9GRSJ15VC#TatB0W9a1K9K and extract it inside the 11_15_2026 folder. Download the mt_vrp_o_instances_vary_mean_sum_of_tws_start_with_90.zip file at https://drive.proton.me/urls/1Y02CSXY1R#W4FmZISSorib and extract it inside the 11_16_2026 folder. Download the mt_vrp_o_instances_vary_num_agents.zip file at https://drive.proton.me/urls/9F7VDZJRRW#AgRMjImI245u and extract it inside the 11_17_2026 folder.

## Instance generation
This is not required if instances were downloaded as described above. The following commands require being in the scripts folder.

To generate the 12-target instances for varying the number of segments in random grids, in mt_vrp_o_vary_num_segments_ral.py, change "gen_instances = False" to "gen_instances = True" and change "run_no_planners = False" to "run_no_planners = True". Then run
```cmd
python3 mt_vrp_o_vary_num_segments_ral.py
```
Then press enter. To generate the instances for varying the number of segments with 9 and 6 targets in random grids, in change_num_targets.py, change "instance_superdirs = [repo_path + '/data/11_15_2026/mt_vrp_o_instances_more_capacity_maze/']" to "instance_superdirs = [repo_path + 'data/11_15_2026/mt_vrp_o_instances_more_capacity/']" and change "save_superdir = instance_prefix = repo_path + '/data/11_15_2026/mt_vrp_o_instances_more_capacity_reduce_num_targets_from_15_maze/'" to "save_superdir = repo_path + '/data/11_15_2026/mt_vrp_o_instances_more_capacity_reduce_num_targets_from_12/'". Also change "for num_targets in [12, 9, 6]:" to "for num_targets in [9, 6]:". Then run
```cmd
python3 change_num_targets.py
```

To generate the 12-target instances for varying the number of segments in mazes, in mt_vrp_o_vary_num_segments_ral_maze.py, change "gen_instances = False" to "gen_instances = True" and change "run_no_planners = False" to "run_no_planners = True". Then run
```cmd
python3 mt_vrp_o_vary_num_segments_ral_maze.py
```
Then press enter. To generate the instances for varying the number of segments with 9 and 6 targets in mazes, in change_num_targets.py, change "save_superdir = instance_prefix = repo_path + '/data/11_15_2026/mt_vrp_o_instances_more_capacity_reduce_num_targets_from_15_maze/'" to "save_superdir = repo_path + '/data/11_15_2026/mt_vrp_o_instances_more_capacity_reduce_num_targets_from_12_maze/'". Also change "for num_targets in [12, 9, 6]:" to "for num_targets in [9, 6]:". Then run
```cmd
python3 change_num_targets.py
```

To generate the instances for varying the number of targets in random grids, in my_vrp_o_vary_num_targets_ral.py, change "gen_instances = False" to "gen_instances = True" and change "run_no_planners = False" to "run_no_planners = True". Change "for num_targets in [6, 9, 12, 15]:" to "for num_targets in [15]:". Then run
```cmd
python3 mt_vrp_o_vary_num_targets_ral.py
```
Then press enter. This only generates the 15-target instances. To generate the others, in change_num_targets.py, change "instance_superdirs = [repo_path + '/data/11_15_2026/mt_vrp_o_instances_more_capacity_maze/']" to "instance_superdirs = [repo_path + '/data/11_15_2026/mt_vrp_o_instances_more_capacity/']" and change "save_superdir = instance_prefix = repo_path + '/data/11_15_2026/mt_vrp_o_instances_more_capacity_reduce_num_targets_from_15_maze/'" to "save_superdir = instance_prefix = repo_path + '/data/11_15_2026/mt_vrp_o_instances_more_capacity_reduce_num_targets_from_15/'". Then run
```cmd
python3 change_num_targets.py
```

To generate the instances for varying the number of targets in mazes, in my_vrp_o_vary_num_targets_ral_maze.py, change "gen_instances = False" to "gen_instances = True" and change "run_no_planners = False" to "run_no_planners = True". Change "for num_targets in [6, 9, 12, 15]:" to "for num_targets in [15]:". Then run
```cmd
python3 mt_vrp_o_vary_num_targets_ral_maze.py
```
Then press enter. This only generates the 15-target instances. To generate the others, run
```cmd
python3 change_num_targets.py
```

To generate the instances for varying the mean sum of time window lengths per target, in mt_vrp_o_vary_mean_sum_of_tw_lens_ral.py, change "gen_instances = False" to "gen_instances = True" and change "run_no_planners = False" to "run_no_planners = True". Change "for mean_sum_of_tws in [30, 50, 70, 90]:" to "for mean_sum_of_tws in [90]:". Then run 
```cmd
python3 mt_vrp_o_vary_mean_sum_of_tw_lens_ral.py
```
Then press enter. This only generates the instances with mean 90. To generate the others, run
```cmd
python3 shorten_tws_random_sum_of_lengths.py
```

To generate the instances for varying the number of agents, in mt_vrp_o_vary_num_agents_ral.py, change "gen_instances = False" to "gen_instances = True" and change "run_no_planners = False" to "run_no_planners = True". Change "for num_agents in [3, 4, 5, 6]:" to "for num_agents in [3]:". Then run 
```cmd
python3 mt_vrp_o_vary_num_agents.py
```
Then press enter. This only generates the instances with 3 agents. To generate the others, run
```cmd
python3 change_num_agents.py
```

## Running experiments
The following commands require being in the scripts folder.

To vary the number of segments in random grids with 12 targets per instance for Lazy BPRC (called the "presented" method in this code), run
```cmd
python3 mt_vrp_o_vary_num_segments_ral.py presented
```
When this finishes, the number of segments with the best median computation time will be saved to best_num_segments_per_target_presented.npy. To vary the number of segments for Ignore-Obstacles-Heuristic, replace "presented" with "no_affine_heuristic" in the command above. For Non-Lazy, replace "presented" with "nonlazy". For Non-Lazy-Ignore-Obstacles-Heuristic, replace "presented" with "nonlazy_no_affine_heuristic". For Path-Unfolding, replace "presented" with "path_unfolding". The name of the npy file storing the best number of segments per target will be modified according to the provided planner name. To vary the number of segments with fewer targets in random grids, replace "mt_vrp_o_vary_num_segments_ral.py" with "mt_vrp_o_vary_num_segments_ral_9targets.py", "mt_vrp_o_vary_num_segments_ral_6targets.py", or "mt_vrp_o_vary_num_segments_ral_3targets.py" for 9, 6, or 3 targets, respectively. In the following scripts, "presented" can similarly be replaced with names of other methods to run the other methods.

To vary the number of segments in mazes with 12 targets per instance for Lazy BPRC, run
```cmd
python3 mt_vrp_o_vary_num_segments_ral_maze.py presented
```
Replace "mt_vrp_o_vary_num_segments_ral_maze.py" as above to test with fewer targets.

Unlike the scripts above, to run a method with the following scripts, a corresponding npy file storing the number of segments per target must be saved for the method, as described above.

To vary the number of targets in random grids for Lazy BPRC, run
```cmd
python3 mt_vrp_o_vary_num_targets_ral.py presented
```

To vary the number of targets in mazes for Lazy BPRC, run
```cmd
python3 mt_vrp_o_vary_num_targets_ral_maze.py presented
```

To vary the mean sum of time window lengths per target in random grids for Lazy BPRC, run
```cmd
python3 mt_vrp_o_vary_mean_sum_of_tw_lens_ral.py presented
```

To vary the number of agents in random grids for Lazy BPRC, run
```cmd
python3 mt_vrp_o_vary_num_agents_ral.py presented
```
