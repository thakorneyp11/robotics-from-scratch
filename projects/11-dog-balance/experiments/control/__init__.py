"""The contestants. Each has ``pose`` (where it starts), ``period`` (s between its decisions),
``onboard`` (True: runs on the dog's own ESP32, so no serial wire in the loop), ``reset()`` and
``act(reading) -> 15 servo targets`` in plant.JOINTS order, in radians."""
