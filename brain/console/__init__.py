"""The owner's console: one page in the browser for everything the owner does with the life.

``static/``: the page (Talk and Mind fold in the life's own pages; Machines, Scale, Nights, Data
and Research are drawn from what ``./hbp`` says). ``manager.py``: the one process that answers
it, as the owner, behind the door, with the console token; it runs only the fixed ``./hbp``
commands of ``actions.py``; the placement plan (``placement.json``) is ``brain/placement.py``'s.
``preview.py``: what a move would do, before it is made. ``views.py``: the sections' JSON.
``nights.py`` and ``record.py``: run in the owner's container, they read the last night from
the record and write the console's steps to it. ``demo.py``: a demonstration with stand-in
machines.
"""
