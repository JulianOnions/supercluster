"""Shared code for the supercluster finders.

Modules:
    io         reading the cluster-centre catalogue
    periodic   minimum-image distances and bounding boxes in a periodic box
    grid       mapping positions onto a density grid
    fof        friends-of-friends grouping
    floodfill  peak finding and flood fill on a density grid

Scripts in scripts/<area>/ import this by putting the repo root on sys.path.
"""
