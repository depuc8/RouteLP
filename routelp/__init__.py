"""RouteLP: last-mile delivery planning on a real road network.

The broad problem "deliver orders at lowest cost" is split into three stages,
each behind its own interface so methods can be swapped and compared:

* placement  -- where to put hubs (Weber / p-median)
* assignment -- which hub serves which order (transportation LP vs greedy)
* routing    -- how each vehicle drives (CVRP: savings, local search, SA, MTZ)
"""

__version__ = "0.1.0"
