=========================
Hybrid TMMC/MD Simulation
=========================


Brief introduction about TMMC simulation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The transition matrix Monte Carlo (TMMC) scheme is based on the determination of the system's transition probabilities going from one macrostate (referring to a fixed number of adsorbates inside the porous material) to another.
For each macrostate, i.e. a fixed number of adsorbates, virtual movements are performed to evaluate the energy change associated with the the transition for neighboring macrostatesstates, i.e. N+1 (insertion) and N-1 (deletion).
The change of the total energy for a virtual insertion and virtual deletion moves is recorded and used to construct the transition matrix (more details are given in the theoretical background) from which all ensemble properties can be derived.
To improve the sampling of the system, the TMMC simulation can be run in combination with a Grand Canonical Monte Carlo (GCMC) and/or Molecular Dynamics (MD) simulation to propagate the system and generate a set of equilibrated configurations for each macrostate.

The main steps of a hybrid TMMC/MD simulation are as follows:

1. `Initiate the system with a fixed number of adsorbates inside the pore <step1_>`__
2. `Equilibrate the system using MC moves, MD moves, or a combination of both <step2_>`__
3. `Generate a set of equilibrated configurations <step3_>`__
4. `Perform virtual insertions and deletions on the equilibrated configurations to construct the transition matrix <step4_>`__
5. `Analyze the results to obtain the macrostate probability distribution (MPD) and all ensemble properties (adsorption isotherm) <step5_>`__

To further improve the sampling of the system, it is possible to run multiple replicas of the same macrostate, that can be combined to obtain a better estimate of the transition matrix and the ensemble properties.

The tutorial below will guide you through the main steps of a hybrid TMMC/MD simulation using the FLAMES package. We will use MIP-211 as an example, but the same steps can be applied to any other porous material, and reproduce the water adsorption results presented in the paper `Achieving Accurate Prediction of Water Adsorption in Mildly Hydrophobic MOFs <_Chemrxiv>`_ [1]_.

.. _Chemrxiv: http://chemrxiv.org/doi/abs/10.26434/chemrxiv.15011663

----

.. _step1:

Step 1. Initializing the simulation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In this example, we will investigate water adsorption in MIP-211, a promising candidate material for water harvesting due to its large water uptake at low relative pressures.

The main files required for the simulation are available in the `Zenodo <_zenododb>`_ repository or in the GitHub of FLAMES. We will use the ``mip211_revpbe.model`` model, which is a MACE machine learning potential trained on DFT data for MIP-211 and water molecules using the RevPBE exchange-correlation functional with D3(BJ) dispersion corrections.

.. _zenododb: https://zenodo.org/records/23806742

The MOF and adsorbate geometry can be found in ``flames/examples/Advanced/02-TMMC/MIP-211.cif`` and ``flames/examples/Advanced/02-TMMC/water_revpbe.xyz``, respectively. The MACE model is located at ``flames/examples/Advanced/02-TMMC/mip211_revpbe.model``.

.. warning:: In this example, we will only run a TMMC simulation for a set of macrostates and linearly interpolate the results, to obtain the full picture every possible macrostates needs to be sufficiently covered.

.. code:: python

    import os
    import warnings

    import ase
    import torch
    from ase.data import vdw_radii
    from ase.io import read
    from mace.calculators import MACECalculator

    from flames.tmmc import TMMC
    from flames.gcmc import GCMC
    from flames.adsorbate import Adsorbate

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE" # Only required for windows users
    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vdw_radii = vdw_radii.copy()
    vdw_radii[1] = 1.0
    vdw_radii[7] = 1.25
    vdw_radii[8] = 1.25

    model = MACECalculator(
        model_paths="mip211_revpbe.model",
        device=device,
        default_dtype="float64"
        )

    FrameworkPath = "MIP-211.cif"
    AdsorbatePath = "water_revpbe.xyz"

    # Load the framework structure
    framework = read(FrameworkPath)  # type: ignore

    # Load the adsorbate structure
    adsorbate = Adsorbate(
        name="H2O",
        structure=AdsorbatePath,
        move_weights={
            "insertion": 0.0,
            "deletion": 0.0,
            "translation": 0.5,
            "rotation": 0.5,
            "reinsertion": 0.0
            }
    )

    MCSteps = 500_000
    MDSteps = 400_000

    ExternalTemperature = 298.0  # in Kelvin

    # The pressure below is used only for the MD steps, the pressures for generating the isotherm will be used later
    ExternalPressure = 100_000  # in Pa = 1 bar

    Macrostates = [0, 1, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 109]

    for NMolecules in Macrostates:

        print(f"\n\nRunning simulation for {NMolecules} molecules...\n")

        outputFolder = f'results_{ExternalTemperature:.2f}_{ExternalPressure:.2f}_{NMolecules:03d}'

        previous_state = os.path.exists(f"Trajectory_{NMolecules - 1:04d}.traj")

        gcmc = GCMC(
            calculator=model,
            framework_atoms=framework,
            adsorbates=adsorbate,
            temperature=ExternalTemperature,
            pressure=ExternalPressure,
            device=device,
            vdw_radii=vdw_radii,
            vdw_factor=1.0,
            overlap_tolerance=0.7,
            max_deltaE = 1.555,
            save_every = 10000,
            print_every = 1000,
            save_rejected = False,
            output_to_file = True,
            fugacity_coeff = 1.0,
            random_seed = None,
            cutoff_radius = 5.0,
            automatic_supercell = False,
            output_folder=outputFolder
            )


        gcmc.logger.print_header()

        if previous_state:
            gcmc.load_state(f"Trajectory_{NMolecules - 1:04d}.traj")
            gcmc.insert_adsorbates(ads_name=adsorbate.name, n_adsorbates=1, max_attempts=10000)
        else:
            gcmc.insert_adsorbates(ads_name=adsorbate.name, n_adsorbates=NMolecules, max_attempts=10000)

        gcmc.run(MCSteps)

        md_traj = Trajectory(f"{outputFolder}/Movies/Trajectory_MD_{NMolecules:04d}.traj", "w")

        gcmc.md(
            nsteps=MDSteps,
            time_step=0.5,
            ensemble="NPT",
            thermostat="MTK",
            movie_interval=2000,
            trajectory_file=md_traj
        )

        # We will discart the first 80 frames of the MD trajectory to avoid any equilibration effects in the TMMC simulation
        traj = Trajectory(f"{outputFolder}/Movies/Trajectory_MD_{NMolecules:04d}.traj", "r")[80:]

        # Write the final trajectory to a new file for the TMMC simulation
        writer = Trajectory(f"Trajectory_{NMolecules:04d}.traj", 'a')

        for atoms in traj:
            writer.write(atoms)

        writer.close()

        tmmc = TMMC(
            calculator=model,
            framework_atoms=framework,
            adsorbates=adsorbate,
            temperature=args.ExternalTemperature,
            pressure=args.ExternalPressure,
            device=device,
            vdw_radii=vdw_radii,
            vdw_factor=1.0,
            overlap_tolerance=0.7,
            save_every=1000,
            print_every=100,
            automatic_supercell=False,
            output_folder=outputFolder
        )

        tmmc.logger.print_header()

        tmmc.run_tmmc(8000, f"Trajectory_{NMolecules:04d}.traj")

        tmmc.logger.print_summary()
        tmmc.save_results()


----

Breaking down the input script
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The first block of the code is similar to the one used in the Widom insertion tutorial, where we import the necessary libraries, set up the device, load the model and read the framework and adsorbate structures.

The block below runs over the range of macrostates, from 0 to 110 molecules, with a step of 3. For each macrostate, we check if there is a previous state available, and if so, we load it and insert one more adsorbate. If not, we insert the number of adsorbates corresponding to the current macrostate.

Starting one macrostate step from the results of the previous one helps to speed up the equilibration considerably.

.. code:: python

    Macrostates = [0, 1, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 109]

    for NMolecules in Macrostates:

        print(f"\n\nRunning simulation for {NMolecules} molecules...\n")

        outputFolder = f'results_{ExternalTemperature:.2f}_{ExternalPressure:.2f}_{NMolecules:03d}'

        previous_state = os.path.exists(f"Trajectory_{NMolecules - 1:04d}.traj")

        gcmc = GCMC(
            calculator=model,
            framework_atoms=framework,
            adsorbates=adsorbate,
            temperature=ExternalTemperature,
            pressure=ExternalPressure,
            device=device,
            vdw_radii=vdw_radii,
            vdw_factor=1.0,
            overlap_tolerance=0.7,
            max_deltaE = 1.555,
            save_every = 10000,
            print_every = 1000,
            save_rejected = False,
            output_to_file = True,
            fugacity_coeff = 1.0,
            random_seed = None,
            cutoff_radius = 5.0,
            automatic_supercell = False,
            output_folder=outputFolder
            )

        if previous_state:
            gcmc.load_state(f"Trajectory_{NMolecules - 1:04d}.traj")
            gcmc.insert_adsorbates(ads_name=adsorbate.name, n_adsorbates=1, max_attempts=10000)
        else:
            gcmc.insert_adsorbates(ads_name=adsorbate.name, n_adsorbates=NMolecules, max_attempts=10000)



.. _step2:

Step 2. Equilibrating the system
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


.. code:: python

    gcmc.run(MCSteps)

    md_traj = Trajectory(f"{outputFolder}/Movies/Trajectory_MD_{NMolecules:04d}.traj", "w")

    gcmc.md(
        nsteps=MDSteps,
        time_step=0.5,
        ensemble="NPT",
        thermostat="MTK",
        movie_interval=2000,
        trajectory_file=md_traj
    )

Here we will run cycles of MC steps followed by MD steps to equilibrate the system. The number of MC and MD steps can be adjusted based on the system and the desired level of equilibration.
Here we are using 500.000 MC steps and 400.000 MD steps, that with a 0.5 fs time step will generate a 200 ps MD simulation. Both should be sufficient to equilibrate the system. The MD simulation is run in the NPT ensemble with a time step of 0.5 fs and a MTK thermostat.


.. _step3:

Step 3. Generating equilibrated configurations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


.. code:: python

    # We will discart the first 80 frames of the MD trajectory to avoid any equilibration effects in the TMMC simulation
    traj = Trajectory(f"{outputFolder}/Movies/Trajectory_MD_{NMolecules:04d}.traj", "r")[80:]

    # Write the final trajectory to a new file for the TMMC simulation
    writer = Trajectory(f"Trajectory_{NMolecules:04d}.traj", 'a')

    for atoms in traj:
        writer.write(atoms)

    writer.close()

Here we will select the equilibrated configurations that will be used to run the TMMC simulation. We will discard the first 80 frames of the MD trajectory to avoid any equilibration effects in the TMMC simulation. The remaining frames will be saved to a new trajectory file that will be used as input for the TMMC simulation.

We will save the trajectory in a separated file for simplicity. This procedure also facilitates the analysis of the results, as we can easily visualize the equilibrated configurations and check if the system is well equilibrated.

.. _step4:

Step 4. Running the TMMC simulation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: python

    tmmc = TMMC(
        calculator=model,
        framework_atoms=framework,
        adsorbates=adsorbate,
        temperature=args.ExternalTemperature,
        pressure=ExternalPressure,
        device=device,
        vdw_radii=vdw_radii,
        vdw_factor=1.0,
        overlap_tolerance=0.7,
        save_every=1000,
        print_every=100,
        automatic_supercell=False,
        output_folder=outputFolder
    )

    tmmc.logger.print_header()


    tmmc.run_tmmc(8000, f"Trajectory_{NMolecules:04d}.traj")

    tmmc.logger.print_summary()
    tmmc.save_results()

Here 8000 virtual insertions and deletions will be performed on each of the 120 frames generated in the previous step, generating in total 960.000 evaluations per macrostate, and 35.200.000 in total.
This will allow the construction of the transition matrix and allowing to calculate the macrostate probability distribution (MPD) and all ensemble properties.

After this step, three new files will be created in the output folder: ``del_ernergy_{NMolecules:04d}.npy``, ``ins_ernergy_{NMolecules:04d}.npy``, and ``volume_{NMolecules:04d}.npy``, containing the deletion energies, insertion energies and volumes, respectively.

.. tip:: Each macrostate can be executed in parallel, in case you have multiple GPUs available, allowing to speed-up the calculations. However, it will require way more MC and MD steps to equilibrate the system, as each macrostate will be started from scratch. In this case, you can alternate MC and MD steps to equilibrate the system, and then run a final production MD step to gather the equilibrated configurations for the TMMC simulation.

In the example folder, there are two python scripts, ``run_tmmc_paralell.py`` and ``run_tmmc_serial.py``. In the second one, each point is started from the final configuration of the previous macrostate, while in the first one, each macrostate runs independently.

.. _step5:

Step 5. Analyzing the output
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The stored values now allow to calculate the macrostate probability distribution (MPD), given access to all ensemble properties. Specifically, we can calculate the adsorption isotherm as follows.


.. code:: python

    import os
    import shutil
    from tqmd import tqdm
    import numpy as np
    import matplotlib.pyplot as plt
    from ase.io import read
    import numpy as np
    from ase.data import vdw_radii

    from pathlib import Path

    from flames.adsorbate import Adsorbate
    from flames.tmmc import TMMC
    from ase.calculators.singlepoint import SinglePointCalculator

    ads = Adsorbate(
        name='H2O',
        structure=read('water_revpbe.xyz'),
        eos={
            "criticalTemperature": 647.096,
            "criticalPressure": 22064000,
            "acentricFactor": 0.3449
        }
    )

    framework = read("MIP-211.cif")

    # Create a dummy calculator to be able to use the TMMC class
    calc = SinglePointCalculator(
        atoms=framework,
        energy=0.0,
        forces=np.zeros((len(framework), 3)),
        stress=np.zeros((3, 3))
        )

    simulator = TMMC(
        model=calc,
        framework_atoms=framework,
        adsorbates=ads,
        temperature=298.0,
        device='cpu',
        pressure=1e5,
        automatic_supercell=False,
    )

    max_loading = 110

    os.makedirs('replica_1', exist_ok=True)
    replica_1_dir = Path('replica_1')

    for folder in Path('.').glob("results_298.00_*"):
        for file in folder.glob("*.npy"):
            shutil.copy(file, replica_1_dir / file.name)

    subset_loadings = [int(file.stem.split('_')[1]) for file in Path('replica_1').glob("volume*.npy")]
    
    press_list = np.concatenate(
        [np.arange(1, 300, 10),
        np.arange(300, 5000, 50)]
        )

    # Calculate the fugacity for each pressure in the list using the PR-EOS of the adsorbate
    fugacity_list = np.array([ads.eos.get_fugacity_coefficient(298.0, pressure_pa) * pressure_pa for pressure_pa in press_list])
    
    ins_w, del_w = simulator.load_tmmc_weights_interpolated(
        loadings=subset_loadings,
        file_path="replica",
        replicas=range(1, 2),
    )

    uptake_avg_log, uptake_sd_log, pi_avg_log = simulator.compute_isotherm_interpolated(
        fugacities_Pa=fugacity_list,
    )

    from plot import plot_isotherm

    fig, ax = plot_isotherm(
        fugacity=fugacity_list,
        uptake=uptake_avg_log,
        uptake_sd=uptake_sd_log,
        conversion_factor=simulator.conv_factors['mg/g']['H2O'] * 1e-3,
        pi_list=pi_avg_log,
        max_loading=max_loading,
        p_sat=3169,
        highlight_points=[0.05, 0.25, 0.41, 0.84],
    )

    plt.show()


Breaking down the input script
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: python

    # Create a dummy calculator to be able to use the TMMC class
    calc = SinglePointCalculator(
        atoms=framework,
        energy=0.0,
        forces=np.zeros((len(framework), 3)),
        stress=np.zeros((3, 3))
        )

    simulator = TMMC(
        model=calc,
        framework_atoms=framework,
        adsorbates=ads,
        temperature=298.0,
        device='cpu',
        pressure=1e5,
        automatic_supercell=False,
    )

This first block of the script is used to create a dummy calculator to be able to use the TMMC class.
The TMMC class requires a calculator to be passed as an argument, but since we are only interested in analyzing the results, we can use a dummy calculator that does not perform any calculations.


.. code:: python

    max_loading = 110

    os.makedirs('replica_1', exist_ok=True)
    replica_1_dir = Path('replica_1')

    for folder in Path('.').glob("results_298.00_*"):
        for file in folder.glob("*.npy"):
            shutil.copy(file, replica_1_dir / file.name)

    subset_loadings = [int(file.stem.split('_')[1]) for file in Path('replica_1').glob("volume*.npy")]


This part of the script is used to copy the results from each macrostate to a new folder called ``replica_1``.
This is done to facilitate the analysis of the results, as usually we will have multiple replicas of the same macrostate, and we want to analyze them together.

Ideally, we would have multiple replicas of each macrostate (usually around 5), and we would want to analyze them together. In this example, we only have one replica for each macrostate, but the code is written in a way that it can handle multiple replicas.

.. code:: python

    press_list = np.concatenate(
        [np.arange(1, 300, 10),
        np.arange(300, 5000, 50)]
        )

    # Calculate the fugacity for each pressure in the list using the PR-EOS of the adsorbate
    fugacity_list = np.array([ads.eos.get_fugacity_coefficient(298.0, pressure_pa) * pressure_pa for pressure_pa in press_list])
    
    ins_w, del_w = simulator.load_tmmc_weights_interpolated(
        loadings=subset_loadings,
        file_path="replica",
        replicas=range(1, 2),
    )

    uptake_avg_log, uptake_sd_log, pi_avg_log = simulator.compute_isotherm_interpolated(
        fugacities_Pa=fugacity_list,
    )

This part of the script is used to load the TMMC weights from the results of the simulations and compute the adsorption isotherm.
It will load the insert and deletion energies and the volumes from all the macrostates and replicas to 
compute the macrostate probability distribution (MPD) and the adsorption isotherm. To facilitate the data processing, we are creating 
a new folder called ``tmmc_weights`` to store the TMMC weights for each replica. This is done to avoid loading the data from the results folder every time we want to compute the isotherm, which can be time-consuming.
The weights are stored as ``{replica}_del_weights.npz``, ``{replica}_ins_weights.npz``.

Then, we compute the adsorption isotherm by passing the fugacities to the ``compute_isotherm_interpolated`` method of the TMMC class. The uptake is returned in ``nmol``, which represents the number of molecules adsorbed per simulation box, and we can convert it to other units using the conversion factors provided by the TMMC class.

Here we are using the experimental value for the saturation pressure of water at 298 K, which is 3169 Pa.

.. code:: python

    fig, ax = plot_isotherm(
        fugacity=fugacity_list,
        uptake=uptake_avg_log,
        uptake_sd=uptake_sd_log,
        conversion_factor=simulator.conv_factors['mg/g']['H2O'] * 1e-3,
        pi_list=pi_avg_log,
        max_loading=max_loading,
        p_sat=3169,
        highlight_points=[0.05, 0.25, 0.41, 0.84],
        )

    plt.show()

Finally, we can plot the adsorption isotherm and the macrostate probability distribution (MPD) using the ``plot_isotherm`` function defined in the script.


.. tip:: This ``plot_isotherm`` function is a simple example of how to plot the results, and it should be modified to suit the user's needs.

The resulting isotherm should be similar to the one shown in the figure below.

.. image:: ../../_static/img/isotherm_MIP-211.png

References
~~~~~~~~~~

.. [1] GRIGOLETTO, Sabrina, GOEMINNE, Ruben, WAHIDUZZAMAN, Mohammad, et al. Achieving Accurate Prediction of Water Adsorption in Mildly Hydrophobic MOFs. 2026.