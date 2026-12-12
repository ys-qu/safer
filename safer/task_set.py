# task_set.py

# Our task set: the CARLA tasks.
TASK_SET = [
    'safer_roach_carla',  # CARLA roach (nc / cc / lb are data sources, same task)
    'safer_roach_carla_semantic',  # CARLA semantic BEV (1ch int labels); use multiple --data_dirs for nc/cc/lb
    'safer_roach_carla_rendered',  # CARLA rendered BEV (3ch RGB from semantic)
]
