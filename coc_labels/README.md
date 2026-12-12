# Scene labels

Rule-based labels for every transition of the CARLA datasets, computed from the recorded bird's-eye-view frames and
the recorded speed, actions and events. No learned model is involved.

Stage 1 of the offline training uses six of them as an auxiliary target, the *scene factors*: the state of the
traffic light on the route (none, red, yellow, green) and five flags (a vehicle ahead on the route, a vehicle directly
ahead, a pedestrian near the path, a traffic light on the route, the ego on its route). `safer/coc_dataset.py` reads
them. The label files also hold the driving decision at each step, its causes and a one-sentence description.

## Building the labels

The published data come with these labels (`coc_labels/rule_coc_v11/` in each part); build them only for data that
you collect, here a dataset `my_dataset` in `DATA_ROOT`. Run from the repository root:

```bash
DATASETS="expert intermediate my_dataset" bash scripts/train_offline.sh   # writes the frame index, then stops: no labels yet
python -m coc_labels.prepare_meta   --ds my_dataset --frame-index runs/frame_indexes/expert+intermediate+my_dataset.json
python -m coc_labels.build_features --ds my_dataset     # features of every frame -> runs/coc_labels_cache/
python -m coc_labels.build_labels   --ds my_dataset     # labels -> <DATA_ROOT>/my_dataset/coc_labels/rule_coc_v11/
```

`prepare_meta` copies the tables of the dataset to `runs/coc_labels_cache/` and finds its frames through the frame
index, which `scripts/train_offline.sh` writes as its first step. The rules also use a table of the expert's driving;
`build_labels` takes it from the published labels of `expert`.

`build_features` reads every frame of the dataset once and is the long step: about five hours for 10 M frames at its
default read rate of 60 MB/s (`--max-mbps`). It skips finished chunks when it is started again. `build_labels` then
takes a few minutes, so the rules can be changed and the labels rebuilt without reading the frames again.

## Output

`<DATA_ROOT>/<dataset>/coc_labels/rule_coc_v11/`:

| file | content |
|---|---|
| `labels.pt` | a dict of tensors with one entry per row of the dataset's `data/*.pt`, in the same order |
| `vocab.json` | the meaning of every field and of its integer codes |
| `texts.jsonl` | the label sentences; `text_id` in `labels.pt` indexes this file |
| `chunks.json`, `manifest.json` | the chunks of the dataset, the rule constants and fingerprints of the labelled data |

Every row is labelled, including rows with perturbed actions and failed episodes. `valid` marks the real
transitions: it is false for the terminal observation that closes a chunk and for padding after an episode's end.

## Files

| file | content |
|---|---|
| `bev.py` | geometry of the bird's-eye view, reading of the frame files |
| `features.py`, `build_features.py` | what is in each frame: lights, vehicles, pedestrians, route shape, ego offset |
| `rules.py`, `build_labels.py` | decision, causes and text of each step from the features and the recorded driving |
| `schema.py`, `paths.py` | field layout and vocabulary; default locations |
