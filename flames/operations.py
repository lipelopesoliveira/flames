from __future__ import annotations

import math

import ase
import numpy as np
import numba as nb
from scipy.spatial.transform import Rotation
from vesin import NeighborList

from flames.ase_utils import unwrap_positions
from flames.cavity_grid import CavityGrid


@nb.njit(fastmath=True, cache=True)
def _overlap_small_group(
    pos1: np.ndarray,
    r1: np.ndarray,
    pos2: np.ndarray,
    r2: np.ndarray,
    cell: np.ndarray,
    inv_cell: np.ndarray,
) -> bool:
    """
    Checks for van der Waals overlap between two groups of atoms under the
    minimum-image convention (MIC).
    Designed as a Numba-accelerated fast path when group 2 is small and all
    unit-cell widths exceed twice the maximum interaction cutoff.
    Parameters
    ----------
    pos1 : np.ndarray
        Cartesian coordinates of shape ``(N1, 3)`` for the first group.
    r1 : np.ndarray
        van der Waals radii of shape ``(N1,)`` for the first group.
    pos2 : np.ndarray
        Cartesian coordinates of shape ``(N2, 3)`` for the second group.
    r2 : np.ndarray
        van der Waals radii of shape ``(N2,)`` for the second group.
    cell : np.ndarray
        3x3 unit-cell matrix where each row is a lattice vector.
    inv_cell : np.ndarray
        Inverse of the 3x3 unit-cell matrix.
    Returns
    -------
    bool
        True if any atom in group 2 overlaps with an atom in group 1,
        False otherwise.
    """
    # Unpack cell and inverse-cell entries into scalars for register reuse
    c00, c01, c02 = cell[0, 0], cell[0, 1], cell[0, 2]
    c10, c11, c12 = cell[1, 0], cell[1, 1], cell[1, 2]
    c20, c21, c22 = cell[2, 0], cell[2, 1], cell[2, 2]
    ic00, ic01, ic02 = inv_cell[0, 0], inv_cell[0, 1], inv_cell[0, 2]
    ic10, ic11, ic12 = inv_cell[1, 0], inv_cell[1, 1], inv_cell[1, 2]
    ic20, ic21, ic22 = inv_cell[2, 0], inv_cell[2, 1], inv_cell[2, 2]
    for a in range(pos2.shape[0]):
        p2_0 = pos2[a, 0]
        p2_1 = pos2[a, 1]
        p2_2 = pos2[a, 2]
        r2_a = r2[a]
        for j in range(pos1.shape[0]):
            # 1. Compute Cartesian displacement and convert to fractional coordinates
            d0 = pos1[j, 0] - p2_0
            d1 = pos1[j, 1] - p2_1
            d2 = pos1[j, 2] - p2_2
            s0 = d0 * ic00 + d1 * ic10 + d2 * ic20
            s1 = d0 * ic01 + d1 * ic11 + d2 * ic21
            s2 = d0 * ic02 + d1 * ic12 + d2 * ic22
            # 2. Apply minimum-image convention and convert back to Cartesian
            s0 -= round(s0)
            s1 -= round(s1)
            s2 -= round(s2)
            d0 = s0 * c00 + s1 * c10 + s2 * c20
            d1 = s0 * c01 + s1 * c11 + s2 * c21
            d2 = s0 * c02 + s1 * c12 + s2 * c22
            # 3. Compare squared distance against squared radii sum
            rs = r1[j] + r2_a
            if d0 * d0 + d1 * d1 + d2 * d2 < rs * rs:
                return True
    return False

def randon_unit_vector_sphere_marsaglia(rnd_generator: np.random.Generator) -> np.ndarray:
    """
    Generates a random uniform vector in the surface of a sphere with radius 1.

    This function implements the method proposed by George Marsaglia in
    The Annals of Mathematical Statistics, 1972, Vol. 43, No. 2, 645-646

    This is the fastest implementation compared with other approaches,
    such as Gaussian distributions or trigonometric functions.
    This is also faster than simple genaration a vector on a cube.

    Timing the generation of 1 vector, repeated 1,000,000 times.

    Marsaglia: 4.4012 microseconds
    Gaussian:  6.0038 microseconds
    Trig:      10.8591 microseconds
    Cube:      7.9170 microseconds

    Parameters
    ----------
    rnd_generator : np.random.Generator
        Random number generator for reproducibility.

    Returns
    -------
    np.ndarray
        Random vector in cartesian coordinates
    """

    random = rnd_generator.random

    while True:
        z1 = 2.0 * random() - 1.0
        z2 = 2.0 * random() - 1.0
        S = z1 * z1 + z2 * z2
        if S < 1.0:
            break

    scale = math.sqrt(1.0 - S)

    return np.array([2.0 * z1 * scale, 2.0 * z2 * scale, 1.0 - 2.0 * S], dtype=np.float64)


def random_rotation(
    original_position: np.ndarray, cell: np.ndarray, rnd_generator: np.random.Generator
) -> np.ndarray:
    """
    Generates a random rotation of the original position vector around its geometrical center
    using a provided generator.

    Parameters
    ----------
    original_position (np.ndarray):
        The original position of the atom or molecule to be rotated as a 3D vector.
        Can be a single point (shape `(3,)`) or multiple points (shape `(N, 3)`).
    cell (np.ndarray):
        Unit cell used to unwrap the atomic positions and perform the rotation correctly
    rnd_generator (np.random.Generator):
        A random number generator instance for reproducibility.

    Returns
    ----------
        np.ndarray:
            A 3D vector or array of vectors representing the rotated position(s).
    """
    # Unwap the molecule positions to perform the rotation correctly
    unrwap_pos = unwrap_positions(positions=original_position, cell=cell)

    # Calculate the geometric center (centroid) of the points.
    center = np.mean(unrwap_pos, axis=0)

    # Translate the points so their center is at the origin (0, 0, 0).
    # Rotation is always performed around the origin.
    centered_points = np.array(unrwap_pos) - center

    # Generate a uniform random rotation in 3D space using the random generator.
    random_rot = Rotation.random(rng=rnd_generator)

    # Apply the random rotation to the centered points.
    rotated_centered_points = random_rot.apply(centered_points)

    # Translate the rotated points back to their original center.
    rotated_points = rotated_centered_points + center

    return rotated_points


def random_rotation_limited(
    original_position: np.ndarray,
    cell: np.ndarray,
    rnd_generator: np.random.Generator,
    theta_max: float,
) -> np.ndarray:
    """
    Generates a random rotation of the molecule around a random axis,
    with rotation angle limited between -theta_max and theta_max (in radians).

    Parameters
    ----------
    original_position : np.ndarray
        Coordinates of shape (N, 3) or (3,) representing atoms in space.
    cell (np.ndarray):
        Unit cell used to unwrap the atomic positions and perform the rotation correctly
    rnd_generator : np.random.Generator
        Random number generator for reproducibility.
    theta_max : float
        Maximum rotation angle (in radians).

    Returns
    -------
    np.ndarray
        Rotated coordinates with the same shape as input.
    """
    # 1. Unwap the molecule positions to perform the rotation correctly
    unrwap_pos = unwrap_positions(positions=original_position, cell=cell)

    # Compute geometric center
    center = np.mean(unrwap_pos, axis=0)

    # Center coordinates at origin
    centered_points = np.array(unrwap_pos) - center

    # Generate random axis uniformly on the unit sphere
    axis = randon_unit_vector_sphere_marsaglia(rnd_generator)

    # Generate random angle in [-theta_max, theta_max]
    angle = rnd_generator.uniform(-theta_max, theta_max)

    # Create rotation object from quaternion representation
    q = np.array([np.cos(angle / 2), *np.sin(angle / 2) * axis])

    rot = Rotation.from_quat(q, scalar_first=True)

    # Apply rotation
    rotated_points = rot.apply(centered_points) + center

    return rotated_points


def random_translation(
    original_position: np.ndarray,
    cell: np.ndarray,
    max_translation: float,
    rnd_generator: np.random.Generator,
) -> np.ndarray:
    """
    Generates a random translation vector for the original positions on the interval
    [-max_translation/2, max_translation/2] using a provided generator.

    Parameters
    ----------
    original_position (np.ndarray):
        The original positions of the atoms or molecules to be translated as a 3D vector.
        Can be a single point (shape `(3,)`) or multiple points (shape `(N, 3)`).
    cell (np.ndarray):
        Unit cell used to unwrap the atomic positions and perform the rotation correctly
    max_shift (float):
        The maximum shift for the translation.
    rnd_generator (np.random.Generator):
        A random number generator instance for reproducibility.

    Returns
    ----------
        np.ndarray:
            A 3D vector or array of vectors representing the translated position(s).
    """
    # Generate random translation vectors on the interval [-0.5, 0.5].
    translation_vectors = rnd_generator.uniform(
        -max_translation / 2, max_translation / 2, size=(1, 3)
    )

    # Unrap the atomic positions
    unwrap_pos = unwrap_positions(positions=original_position, cell=cell)

    # Apply the translation to the original positions.
    translated_positions = unwrap_pos + translation_vectors

    return translated_positions


def random_position_cell(
    original_position: np.ndarray, lattice_vectors: np.ndarray, rnd_generator: np.random.Generator
) -> np.ndarray:
    """
    Generates a random translation vector within the parallelepiped
    defined by the lattice vectors, using a random generator for reproducibility.

    Parameters:
    ----------
    original_position (np.ndarray):
        The original position of the atom or molecule to be translated as a 3D vector.

    lattice_vectors (np.ndarray):
        A 3x3 matrix where each row is a lattice vector defining the unit cell.

    rnd_generator (np.random.Generator):
        A random number generator instance for reproducibility.

    Returns:
    ----------
        np.ndarray:
            A 3D random position inside the unit cell.
    """
    # Unwrap the atomic positions to perform the translation correctly
    unwrap_pos = unwrap_positions(positions=original_position, cell=lattice_vectors)

    # Use the 'rnd_generator' to generate random numbers
    random_fractions = rnd_generator.random(3)

    # Convert fractional coordinates to a Cartesian vector
    translation_vector = random_fractions @ lattice_vectors

    return unwrap_pos + translation_vector


def random_mol_insertion(
    framework: ase.Atoms,
    molecule: ase.Atoms,
    rnd_generator: np.random.Generator,
    cavity_grid: CavityGrid | None = None
) -> ase.Atoms:
    """
    Generates a random position within the unit cell defined by the lattice vectors.

    Parameters:
    ----------
    framework (ase.Atoms):
        The framework into which the molecule will be inserted.
    molecule (ase.Atoms):
        The molecule to be inserted.
    cavity_grid (CavityGrid | None):
        The cavity grid to use for biasing the insertion. If None, a random position within the unit cell is used.
    rnd_generator (np.random.Generator):
        A random number generator instance for reproducibility.

    Returns:
    ----------
        np.ndarray: A 3D random position inside the unit cell
    """

    tmp_molecule = molecule.copy()

    # Center the molecule at the origin before translation
    tmp_molecule.set_positions(tmp_molecule.get_positions() - tmp_molecule.get_center_of_mass())

    if cavity_grid is not None:
        random_pos = tmp_molecule.get_positions() 
        
        # Translate the molecule to the center of a random accessible voxel in the cavity grid
        random_pos += cavity_grid.get_random_accessible_voxel(rnd_generator, jitter=True)

    else:
        random_pos = random_position_cell(
            tmp_molecule.get_positions(), framework.cell.array, rnd_generator
        )

    # Generate a random position within the unit cell and set the molecule's positions
    tmp_molecule.set_positions(
        random_pos
    )

    # Generate a random rotation for the molecule
    tmp_molecule.set_positions(
        random_rotation(tmp_molecule.get_positions(), framework.cell.array, rnd_generator)
    )

    new_framework = framework.copy()
    new_framework += tmp_molecule

    return new_framework


def swap_positions(framework: ase.Atoms, molecule1: list, molecule2: list) -> ase.Atoms:
    """
    Swaps the positions of two molecules within a framework.

    Parameters:
    ----------
    framework (ase.Atoms):
        The ASE Atoms object representing the framework.
    molecule1 (list):
        List of indices for atoms in the first molecule.
    molecule2 (list):
        List of indices for atoms in the second molecule.

    Returns:
    ----------
        ase.Atoms: A new ASE Atoms object with the two molecules swapped.
    """

    # Create a copy of the framework to avoid modifying the original
    new_framework = framework.copy()

    mol_1_cm = unwrap_positions(
        positions=framework.get_positions()[molecule1[0] : molecule1[-1] + 1], cell=framework.cell
    ).mean(axis=0)
    mol_2_cm = unwrap_positions(
        positions=framework.get_positions()[molecule2[0] : molecule2[-1] + 1], cell=framework.cell
    ).mean(axis=0)

    # Calculate the translation vector to swap the molecules
    translation_vector = mol_2_cm - mol_1_cm

    # Apply the translation to the positions of the two molecules
    new_framework.positions[molecule1[0] : molecule1[-1] + 1] += translation_vector
    new_framework.positions[molecule2[0] : molecule2[-1] + 1] -= translation_vector

    return new_framework


def check_overlap(
    atoms: ase.Atoms, group1_indices: np.ndarray, group2_indices: np.ndarray, vdw_radii: np.ndarray
) -> bool:
    """
    Checks for van der Waals overlap between two specified groups of atoms.

    This function is more efficient as it calculates a distance matrix between
    the two groups in a single call rather than looping.

    This function is now a legacy method and will be deprecated in favor of the faster check_overlap_vesin function.
    Parameters:
    ----------
        atoms (ase.Atoms):
            The ASE Atoms object containing the entire system.
        group1_indices (array_like):
            A list or array of indices for atoms in the first group.
        group2_indices (array_like):
            A list or array of indices for atoms in the second group.
        vdw_radii (array_like):
            A n array mapping atomic numbers to van der Waals radii.

    Returns:
        has_overlap (bool):
            True if any atom in group1 overlaps with an atom in group2, False otherwise.
    """
    # Get all necessary atomic numbers and vdW radii at once
    numbers = atoms.get_atomic_numbers()
    radii1 = np.array([vdw_radii[numbers[i]] for i in group1_indices])
    radii2 = np.array([vdw_radii[numbers[j]] for j in group2_indices])

    # Create a matrix of the required vdW sum for each pair
    # Each element (i, j) will be the sum of radii for atom i in group1 and atom j in group2
    vdw_sum_matrix = radii1[:, np.newaxis] + radii2

    # Get the distance matrix between the two groups in a single, efficient call
    distance_matrix = np.array(
        [atoms.get_distances(group1_indices, i, mic=True) for i in group2_indices]
    ).T

    # Check for any overlap using a fast vectorized comparison
    has_overlap: bool = np.any(distance_matrix < vdw_sum_matrix)  # type: ignore

    return has_overlap


def check_overlap_vesin(
    atoms: ase.Atoms,
    group1_indices: np.ndarray,
    group2_indices: np.ndarray,
    vdw_radii: np.ndarray,
    overlap_tolerance: float = 0.0,
) -> bool:
    """
    Checks for van der Waals overlap between two groups using the vesin library.

    On average 10 times faster than the check_overlap function, especially for large systems.

    Parameters:
    ----------
        atoms (ase.Atoms):
            The ASE Atoms object containing the entire system.
        group1_indices (array_like):
            A list or array of indices for atoms in the first group.
        group2_indices (array_like):
            A list or array of indices for atoms in the second group.
        vdw_radii (array_like):
            A n array mapping atomic numbers to van der Waals radii.
        overlap_tolerance (float, optional):
            Allowed overlap distance subtracted from the sum of vdW radii. Defaults to 0.0.

    Returns:
        has_overlap (bool):
            True if any atom in group1 overlaps with an atom in group2, False otherwise.
    """
    if len(group1_indices) == 0 or len(group2_indices) == 0:
        return False

    numbers = atoms.get_atomic_numbers()

    # 1. Determine the absolute maximum interaction distance
    radii1 = vdw_radii[numbers[group1_indices]]
    radii2 = vdw_radii[numbers[group2_indices]]
    max_cutoff = float(radii1.max() + radii2.max()) + 1e-4  # Buffer for floating point safety

    # Fast path for a small moved/inserted group (one molecule): direct minimum-image
    # distances to the other atoms, valid when all cell widths exceed 2 x the largest
    # radii sum (then at most one periodic image can be within range).
    cell = np.asarray(atoms.cell.array, dtype=float)
    if len(group2_indices) <= 64 and np.all(atoms.pbc) and abs(np.linalg.det(cell)) > 0:
        inv_cell = np.linalg.inv(cell)
        widths = 1.0 / np.linalg.norm(inv_cell, axis=0)
        if np.all(widths > 2.0 * max_cutoff):
            return bool(
                _overlap_small_group(
                    np.ascontiguousarray(atoms.positions[group1_indices]),
                    radii1.astype(float),
                    np.ascontiguousarray(atoms.positions[group2_indices]),
                    radii2.astype(float),
                    cell,
                    inv_cell,
                )
            )

    # 2. Extract unique atoms so vesin only processes the relevant subset
    concatenated = np.concatenate([group1_indices, group2_indices])
    subset_indices, inverse = np.unique(concatenated, return_inverse=True)
    positions = atoms.positions[subset_indices]
    
    # 3. Create boolean masks to track which atoms belong to which group
    group1_len = len(group1_indices)
    is_group1 = np.zeros(len(subset_indices), dtype=bool)
    is_group1[inverse[:group1_len]] = True

    is_group2 = np.zeros(len(subset_indices), dtype=bool)
    is_group2[inverse[group1_len:]] = True

    # 4. Delegate PBC math and distance calculations to vesin
    calculator = NeighborList(cutoff=max_cutoff, full_list=False)
    i, j, d = calculator.compute(
        points=positions, box=atoms.cell.array, periodic=atoms.pbc, quantities="ijd"
    )

    if len(d) == 0:
        return False

    # 5. Filter for cross-group interactions
    valid_pairs = (is_group1[i] & is_group2[j]) | (is_group2[i] & is_group1[j])

    if not np.any(valid_pairs):
        return False

    i_valid, j_valid, d_valid = i[valid_pairs], j[valid_pairs], d[valid_pairs]

    # 6. Verify specific overlap against precise radii sums minus tolerance
    subset_numbers = numbers[subset_indices]
    r_threshold = (
        vdw_radii[subset_numbers[i_valid]] + vdw_radii[subset_numbers[j_valid]] - overlap_tolerance
    )

    return bool(np.any(d_valid < r_threshold))
