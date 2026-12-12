"""Default locations. Every script accepts overrides on the command line."""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the corpus ($DATA_ROOT as in scripts/env.sh), the frame index that scripts/train_offline.sh writes for the published
# data, and a local cache for the intermediate tables
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(REPO_ROOT, "data/carla"))
FRAME_INDEX = os.path.join(REPO_ROOT, "runs/frame_indexes/expert+intermediate.json")
CACHE_ROOT = os.path.join(REPO_ROOT, "runs/coc_labels_cache")
VERSION = "rule_coc_v11"
# the published dataset whose label manifest holds the table of the expert's driving that the rules use
EXPERT_DATASET = "expert"

META_COLUMNS = ("speed_xy", "state_vec_2_5", "teacher_action", "teacher_action_valid", "action", "perturbed_action_flag",
                "done", "safety_events", "reward_factors", "reward_factor_valid")


def metadata_path(data_root, ds):
    return os.path.join(data_root, ds, "data", "safer_roach_carla_semantic.pt")


def manifest_path(data_root, ds):
    return os.path.join(data_root, ds, "collection_manifest.json")


def sidecar_path(data_root, ds, key):
    return os.path.join(data_root, ds, ".episodes", f"{key}.pt")


def label_dir(data_root, ds, version=VERSION):
    return os.path.join(data_root, ds, "coc_labels", version)


def meta_dir(cache, ds):
    return os.path.join(cache, ds, "meta")


def features_dir(cache, ds, feature_version):
    return os.path.join(cache, ds, f"features_{feature_version}")


def stage_dir(cache, ds, version=VERSION):
    return os.path.join(cache, ds, f"labels_stage_{version}")


def lut_path(cache):
    return os.path.join(cache, "expert_lut.json")
