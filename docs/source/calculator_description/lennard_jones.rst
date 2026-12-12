========================
Lennard-Jones Calculator
========================

The ``Lennard-Jones Calculator`` is a specialized implementation of Lennard-Jones potentials for molecular simulations. It relies on the `numba` and `vesin` libraries to accelerate computations, making it suitable for large-scale simulations.
This calculator is designed to be compatible with the Atomic Simulation Environment (ASE) framework, allowing for seamless integration into existing workflows.

Although a lot of effort has been made to optimize the performance of this calculator, it is important to note that it may not be as fast as other specialized implementations.
However, its ease of use and integration with ASE make it a valuable tool for many simulation scenarios.

.. autoclass:: flames.calculators.lennard_jones.LennardJones
   :members:
   :noindex:
   :undoc-members:
