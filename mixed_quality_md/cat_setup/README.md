# CAT's MetaDrive benchmark with SAFER

SAFER's MetaDrive experiments run on the benchmark of CAT (Zhang et al., *CAT: Closed-loop Adversarial Training for
Safe End-to-End Driving*, CoRL 2023): 500 scenarios from the Waymo Open Motion Dataset replayed in CAT's modified
MetaDrive, scenarios 0-399 for training and 400-499 for testing. Each test scenario is driven once in logged traffic
and once against an opponent that CAT generates for the policy under test.

CAT targets Python 3.9, torch 1.12 and numpy < 1.24; SAFER runs on Python 3.10, torch 2.8 and numpy 2. This folder
holds what is needed to run CAT in SAFER's environment, and it names every change made to CAT.

## Get CAT and its assets

From the root of this repository:

```bash
git clone https://github.com/metadriverse/cat.git cat      # used at commit dcd9152
```

Download three files from the Google Drive folder that CAT's README links to:

| file | where it goes |
|---|---|
| `metadrive.zip` | unzip to `cat/metadrive/`, CAT's modified MetaDrive |
| `raw_scenes_500.zip` | unzip to `cat/raw_scenes_500/` (`0.pkl` to `499.pkl`) |
| `densetnt.bin` | `cat/advgen/pretrained/densetnt.bin`, the traffic prior of the adversarial generator |

The scenarios come from the Waymo Open Motion Dataset; accept its licence at <https://waymo.com/open> before use.

## Environment

SAFER's environment (`environment.yaml` in the repository root) plus a few packages. A copy keeps the CARLA
environment as it is:

```bash
conda create -n safer_md --clone safer && conda activate safer_md
pip install -r mixed_quality_md/cat_setup/requirements.txt
cp mixed_quality_md/cat_setup/pickle5.py "$(python -c 'import site; print(site.getsitepackages()[0])')/"
python mixed_quality_md/cat_setup/build_utils_cython.py
git -C cat apply ../mixed_quality_md/cat_setup/patches/adv_generator_numpy2.patch
```

| step | why |
|---|---|
| `requirements.txt` | panda3d for MetaDrive, `tensorflow-cpu` for a few tensor operations of the generator, two packages that MetaDrive imports, and Cython for the build below; setuptools stays below 81, because Panda3D finds the glTF loader through its `pkg_resources` |
| `pickle5.py` | CAT imports the `pickle5` backport, which does not exist for Python 3.10; this module makes the name resolve to the standard `pickle` |
| `build_utils_cython.py` | CAT ships a compiled extension for Python 3.9; this builds it for the current Python and numpy and copies only the binary into `cat/advgen/` |
| the patch | the one change to CAT's code, described below |

`env_freeze.txt` records the package versions of the environment that the paper's MetaDrive runs used.

## The change to CAT's code

One line in `advgen/adv_generator.py`, `AdvGenerator.generate(mode='train')`: `np.array(...)` over the stored ego
trajectories becomes `list(...)`. The trajectories have different lengths. numpy < 1.24 turned them into an object
array whose elements are the trajectories; numpy >= 1.24 raises an error. A list holds the same elements, so the
generator's output is unchanged. CAT's modified MetaDrive is used as it is.

## Running the experiments

The commands are in the main README. In short: `train_td3_cat.sh` trains the expert and the intermediate policies
with CAT's training loop (`mixed_quality_md/train_td3.py` keeps that loop and adds checkpoints and logging),
`collect_cat_mixed.sh` collects the data, `fqe_values.py` fits the expert's value labels, `train_wm_md.sh` trains
the model offline, `online_md.sh` adapts it online, and `eval_md.sh` evaluates a controller with CAT's protocol.
`seeds_md.sh` repeats training and evaluation for two more seeds. The header of each script lists its settings.

The code expects CAT in `cat/` next to `mixed_quality_md/` and changes into that folder at start, because the
generator loads its weights from a relative path.
