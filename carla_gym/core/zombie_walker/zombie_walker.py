import numpy as np


class ZombieWalker(object):
    def __init__(self, walker_id, controller_id, world):

        self._world = world
        self._walker = world.get_actor(walker_id)
        self._controller = world.get_actor(controller_id)

    def is_alive(self, live_ids):
        """Both the walker and its AI controller are still listed by the server."""
        return (
            self._walker is not None and self._controller is not None
            and self._walker.id in live_ids and self._controller.id in live_ids
        )

    def start(self):
        try:
            self._controller.start()
            self._controller.set_max_speed(1 + np.random.random())
        except RuntimeError:
            pass

    def set_destination(self, destination=None):
        if destination is None:
            destination = self._world.get_random_location_from_navigation()
        if destination is not None:
            try:
                self._controller.go_to_location(destination)
            except RuntimeError:
                pass

    def clean(self, live_ids=None):
        # Walkers get run over (often in dense traffic) and their AI controller dies with
        # them; stop()/destroy() on a dead controller segfaults the CARLA 0.9.15 client.
        # Only touch actors the server still lists, and never let one failure abort cleanup.
        for actor, stop in ((self._controller, True), (self._walker, False)):
            if actor is None or (live_ids is not None and actor.id not in live_ids):
                continue
            try:
                if stop:
                    actor.stop()
                actor.destroy()
            except RuntimeError:
                continue
