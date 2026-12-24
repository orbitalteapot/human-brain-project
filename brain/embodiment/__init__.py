"""A body in a world: senses, a motor cortex, and a life lived in it.

The brain meets a world only through the contract in ``world/api.py``. This package is
the brain's side of it:

``senses``     observations to tensors (things, voices, sounds, events, its body)
``scene``      the scene cortex: those tensors to workspace tokens, words through the
               brain's own lexicon
``forward``    the cerebellum's efference model: what its own action will change, and
               the sense of agency read off it
``wiring``     the few calls ``Brain`` makes (built only for the ``scene`` modality)
``objective``  the motor objective trained beside every existing one
``life``       acting and learning in a world, accelerated or in real time
``caregiver``  a scripted caregiver whose guidance it imitates early in life
``fake_world`` a small room to test all of it against, implementing ``WorldClient``
``reference``  the reference world (``world.World``) as rooms: a kitchen to learn to eat
               in, and its own mirror mark scenario
``night``      going to bed at night and the night's phases, in the world (or compressed)
``activities`` films, books and music in its senses and memory, and choosing them (API 2)
``identity``   its name: none until ``--name`` or its owner gives it one in the world
``growing``    growing up: accelerated days in the reference house, then real time
``realistic``  the realistic (Godot) world as rooms for the embodied measures

The motor cortex itself is a region: ``brain/regions/motor_cortex.py``.
"""
