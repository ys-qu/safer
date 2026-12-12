# task_set.py

# Our task set consists of 30 tasks from:
#  - DMControl (https://arxiv.org/abs/1801.00690)
#  - MMBench (https://arxiv.org/abs/2511.19584)
TASK_SET = [
    'walker-stand', 'walker-walk', 'walker-run', 'cheetah-run', 'reacher-easy',
    'reacher-hard', 'acrobot-swingup', 'pendulum-swingup', 'cartpole-balance', 'cartpole-balance-sparse',
    'cartpole-swingup', 'cartpole-swingup-sparse', 'cup-catch', 'finger-spin', 'finger-turn-easy',
    'finger-turn-hard', 'hopper-stand', 'hopper-hop', 'walker-walk-backward', 'walker-run-backward',
    'cheetah-run-backward', 'cheetah-run-front', 'cheetah-run-back', 'cheetah-jump', 'hopper-hop-backward',
    'cup-spin', 'pendulum-spin', 'jumper-jump', 'reacher-three-easy', 'reacher-three-hard',
    'safer_roach_carla',  # CARLA roach (nc / cc / lb are data sources, same task)
    'safer_roach_carla_semantic',  # CARLA semantic BEV (1ch int labels); use multiple --data_dirs for nc/cc/lb
    'safer_roach_carla_rendered',  # CARLA rendered BEV (3ch RGB from semantic)
]
