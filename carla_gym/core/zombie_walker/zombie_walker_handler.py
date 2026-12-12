import carla
import numpy as np
import logging
import os
from .zombie_walker import ZombieWalker


class ZombieWalkerHandler(object):

    def __init__(self, client, spawn_distance_to_ev=10.0):
        self._logger = logging.getLogger(__name__)
        self.zombie_walkers = {}
        self._client = client
        self._world = client.get_world()
        self._spawn_distance_to_ev = spawn_distance_to_ev
        self.last_requested = 0

    def reset(self, num_zombie_walkers, ev_spawn_locations):
        if type(num_zombie_walkers) is list:
            n_spawn = np.random.randint(num_zombie_walkers[0], num_zombie_walkers[1])
        else:
            n_spawn = num_zombie_walkers
        self.last_requested = int(n_spawn)
        self._spawn(n_spawn, ev_spawn_locations)
        self._logger.debug(f'Spawned {len(self.zombie_walkers)} zombie walkers. '
                           f'Should Spawn {num_zombie_walkers}')

    def _spawn(self, num_zombie_walkers, ev_spawn_locations, max_trial=10, tick=True):
        SpawnActor = carla.command.SpawnActor
        DestroyActor = carla.command.DestroyActor
        walker_bp_library = self._world.get_blueprint_library().filter('walker.pedestrian.*')
        walker_controller_bp = self._world.get_blueprint_library().find('controller.ai.walker')
        # 10 spawn batches by default, in data collection, online training and evaluation alike:
        # they place ~99 % of the requested walkers. One batch (as in CARLA's own traffic
        # generator) places only 63-86 % (Town03 63 %, Town06 78 %, Town01 81 %, Town04 86 %).
        # CARLA_ZOMBIE_WALKER_MAX_TRIAL overrides the number.
        effective_max_trial = max(
            1,
            int(os.environ.get("CARLA_ZOMBIE_WALKER_MAX_TRIAL", max_trial)),
        )

        def proximity_to_ev(location): return any([ev_loc.distance(location) < self._spawn_distance_to_ev
                                                   for ev_loc in ev_spawn_locations])

        controller_ids = []
        walker_ids = []
        n_trial = 0
        while len(walker_ids) < num_zombie_walkers:
            spawn_points = []
            _walkers = []

            for i in range(num_zombie_walkers - len(walker_ids)):
                is_proximity_to_ev = True
                spawn_loc = None
                while is_proximity_to_ev:
                    spawn_loc = self._world.get_random_location_from_navigation()
                    if spawn_loc is not None:
                        is_proximity_to_ev = proximity_to_ev(spawn_loc)
                spawn_points.append(carla.Transform(location=spawn_loc))

            batch = []
            for spawn_point in spawn_points:
                walker_bp = np.random.choice(walker_bp_library)
                if walker_bp.has_attribute('is_invincible'):
                    walker_bp.set_attribute('is_invincible', 'false')
                batch.append(SpawnActor(walker_bp, spawn_point))

            for result in self._client.apply_batch_sync(batch, tick):
                if not result.error:
                    _walkers.append(result.actor_id)

            batch = [SpawnActor(walker_controller_bp, carla.Transform(), walker) for walker in _walkers]
            controller_results = self._client.apply_batch_sync(batch, tick)
            orphan_walkers = []
            for walker_id, result in zip(_walkers, controller_results):
                if result.error:
                    self._logger.error(result.error)
                    orphan_walkers.append(walker_id)
                else:
                    walker_ids.append(walker_id)
                    controller_ids.append(result.actor_id)
            if orphan_walkers:
                self._client.apply_batch_sync(
                    [DestroyActor(walker_id) for walker_id in orphan_walkers],
                    tick,
                )

            n_trial += 1
            if n_trial >= effective_max_trial and len(walker_ids) < num_zombie_walkers:
                self._logger.warning(f'{self._world.get_map().name}: '
                                     f'Spawning zombie walkers max trial {n_trial} reached! '
                                     f'spawned/to_spawn: {len(walker_ids)}/{num_zombie_walkers}')
                break

        # CARLA requires one simulation tick after spawning walker controllers
        # before they are started or assigned navigation targets.
        self._world.tick()

        for w_id, c_id in zip(walker_ids, controller_ids):
            self.zombie_walkers[w_id] = ZombieWalker(w_id, c_id, self._world)

        # A walker hit by traffic during these warm-up ticks dies together with its
        # controller; start()/go_to_location() on a dead controller segfaults the CARLA
        # 0.9.15 client, so drop such walkers before every controller call.
        self._prune_dead()
        for zombie_walker in self.zombie_walkers.values():
            zombie_walker.start()

        # Let the navigation client register the full walker population before
        # asking Detour to find routes for it.
        self._world.tick()

        self._prune_dead()
        for zombie_walker in self.zombie_walkers.values():
            zombie_walker.set_destination()

        return self.zombie_walkers

    def _prune_dead(self):
        live_ids = {actor.id for actor in self._world.get_actors()}
        dead = [w_id for w_id, zw in self.zombie_walkers.items() if not zw.is_alive(live_ids)]
        for w_id in dead:
            self.zombie_walkers.pop(w_id).clean(live_ids)   # destroys whichever half survived
        if dead:
            self._logger.debug(f'Dropped {len(dead)} zombie walkers that died during spawning.')

    def tick(self):
        pass

    def clean(self):
        # Server-side list of every live actor: a walker can be dead while its controller
        # is not (and vice versa), so each is checked individually inside ZombieWalker.clean.
        live_ids = {actor.id for actor in self._world.get_actors()}

        for zw in self.zombie_walkers.values():
            zw.clean(live_ids)

        self.zombie_walkers = {}
