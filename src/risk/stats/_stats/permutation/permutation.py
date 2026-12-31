"""
risk/stats/_stats/permutation/permutation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from typing import Any, Callable, Dict, List, Tuple, Union

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from ._test_functions import DISPATCH_TEST_FUNCTIONS

BATCHES_PER_WORKER = 20  # Batches handed to each worker, which sets how often progress moves


def compute_permutation_test(
    clusters: csr_matrix,
    annotation: csr_matrix,
    score_metric: str = "sum",
    null_distribution: str = "network",
    num_permutations: int = 1000,
    random_seed: int = 888,
    max_workers: int = 1,
) -> Dict[str, Any]:
    """
    Compute permutation test for enrichment and depletion in clusters.

    Args:
        clusters (csr_matrix): Sparse binary matrix representing clusters.
        annotation (csr_matrix): Sparse binary matrix representing annotation.
        score_metric (str, optional): Metric to use for scoring ('sum' or 'stdev'). Defaults to "sum".
        null_distribution (str, optional): Type of null distribution ('network' or 'annotation'). Defaults to "network".
        num_permutations (int, optional): Number of permutations to run. Defaults to 1000.
        random_seed (int, optional): Seed for random number generation. Defaults to 888.
        max_workers (int, optional): Number of workers for multiprocessing. Defaults to 1.

    Returns:
        Dict[str, Any]: Dictionary containing depletion and enrichment p-values.
    """
    # Ensure that the matrices are in the correct format and free of NaN values
    # NOTE: Keep the data type as float32 to avoid locking issues with dot product operations
    clusters = clusters.astype(np.float32)
    annotation = annotation.astype(np.float32)
    # Retrieve the appropriate cluster score function based on the metric
    cluster_score_func = DISPATCH_TEST_FUNCTIONS[score_metric]

    # Run the permutation test to calculate depletion and enrichment counts
    counts_depletion, counts_enrichment = _run_permutation_test(
        clusters=clusters,
        annotation=annotation,
        cluster_score_func=cluster_score_func,
        null_distribution=null_distribution,
        num_permutations=num_permutations,
        random_seed=random_seed,
        max_workers=max_workers,
    )
    # Compute p-values for depletion and enrichment
    # Count the observed score as one permutation so p-values are never zero
    depletion_pvals = (counts_depletion + 1) / (num_permutations + 1)
    enrichment_pvals = (counts_enrichment + 1) / (num_permutations + 1)

    return {
        "depletion_pvals": depletion_pvals,
        "enrichment_pvals": enrichment_pvals,
    }


def _run_permutation_test(
    clusters: csr_matrix,
    annotation: csr_matrix,
    cluster_score_func: Callable,
    null_distribution: str = "network",
    num_permutations: int = 1000,
    random_seed: int = 888,
    max_workers: int = 4,
) -> tuple:
    """
    Run the permutation test to calculate depletion and enrichment counts.

    Args:
        clusters (csr_matrix): Sparse binary matrix representing clusters.
        annotation (csr_matrix): Sparse binary matrix representing annotation.
        cluster_score_func (Callable): Function to calculate cluster scores.
        null_distribution (str, optional): Type of null distribution ('network' or 'annotation'). Defaults to "network".
        num_permutations (int, optional): Number of permutations. Defaults to 1000.
        random_seed (int, optional): Seed for random number generation. Defaults to 888.
        max_workers (int, optional): Number of workers for multiprocessing. Defaults to 4.

    Returns:
        tuple: Depletion and enrichment counts.

    Raises:
        ValueError: If an invalid null_distribution value is provided.
        RuntimeError: If a worker process exits unexpectedly.
    """
    # Initialize the RNG for reproducibility
    rng = np.random.default_rng(seed=random_seed)
    # Determine the indices to use based on the null distribution type
    if null_distribution == "network":
        idxs = range(annotation.shape[0])
    elif null_distribution == "annotation":
        idxs = np.nonzero(annotation.getnnz(axis=1) > 0)[0]
    else:
        raise ValueError(
            "Invalid null_distribution value. Choose either 'network' or 'annotation'."
        )

    # Replace NaNs with zeros in the sparse annotation matrix
    annotation.data[np.isnan(annotation.data)] = 0
    annotation_matrix_obsv = annotation[idxs]
    clusters_matrix_obsv = clusters.T[idxs].T
    # Calculate observed cluster scores
    with np.errstate(invalid="ignore", divide="ignore"):
        observed_cluster_scores = cluster_score_func(clusters_matrix_obsv, annotation_matrix_obsv)

    # Initialize count matrices for depletion and enrichment
    counts_depletion = np.zeros(observed_cluster_scores.shape)
    counts_enrichment = np.zeros(observed_cluster_scores.shape)
    # Generate precomputed permutations
    permutations = [rng.permutation(idxs) for _ in range(num_permutations)]

    # Skip the worker processes when only one worker is requested
    if max_workers == 1:
        for permuted_idxs in tqdm(permutations, desc="Total progress"):
            annotation_matrix_permut = annotation[permuted_idxs]
            with np.errstate(invalid="ignore", divide="ignore"):
                permuted_cluster_scores = cluster_score_func(
                    clusters_matrix_obsv, annotation_matrix_permut
                )

            counts_depletion = np.add(
                counts_depletion, permuted_cluster_scores <= observed_cluster_scores
            )
            counts_enrichment = np.add(
                counts_enrichment, permuted_cluster_scores >= observed_cluster_scores
            )

        return counts_depletion, counts_enrichment

    # Hand out several batches per worker so that the progress bar moves as batches finish
    batch_size = max(1, -(-num_permutations // (max_workers * BATCHES_PER_WORKER)))
    batches = [
        permutations[start : start + batch_size] for start in range(0, num_permutations, batch_size)
    ]

    # Execute the permutation test using multiprocessing
    results = []
    try:
        # ProcessPoolExecutor raises BrokenProcessPool if a worker dies, unlike Pool, which
        # silently respawns workers and leaves the run waiting forever. No Manager process is used:
        # on Windows, one that dies while starting leaves its parent waiting forever.
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=get_context("spawn")) as pool:
            # Send no data until a worker has started: before Python 3.11 on Windows, a large
            # message to workers that all died is never delivered, and the pool waits on it forever
            pool.submit(int).result()
            futures = {
                pool.submit(
                    _permutation_process_batch,
                    batch,  # Pass the batch of precomputed permutations
                    annotation,
                    clusters_matrix_obsv,
                    observed_cluster_scores,
                    cluster_score_func,
                ): len(batch)
                for batch in batches
            }
            with tqdm(total=num_permutations, desc="Total progress", position=0) as progress:
                for future in as_completed(futures):
                    results.append(future.result())
                    progress.update(futures[future])
    except (BrokenProcessPool, EOFError) as e:
        raise RuntimeError(
            "A permutation worker process exited unexpectedly. RISK starts workers with the "
            "'spawn' method, which re-imports your main script in each worker. If you are "
            "running from a script, guard its entry point with `if __name__ == '__main__':`."
        ) from e

    # Accumulate results from each worker
    for local_counts_depletion, local_counts_enrichment in results:
        counts_depletion = np.add(counts_depletion, local_counts_depletion)
        counts_enrichment = np.add(counts_enrichment, local_counts_enrichment)

    return counts_depletion, counts_enrichment


def _permutation_process_batch(
    permutations: Union[List, Tuple, np.ndarray],
    annotation_matrix: csr_matrix,
    clusters_matrix_obsv: csr_matrix,
    observed_cluster_scores: np.ndarray,
    cluster_score_func: Callable,
) -> tuple:
    """
    Process a batch of permutations in a worker process.

    Args:
        permutations (Union[List, Tuple, np.ndarray]): Permutation batch to process.
        annotation_matrix (csr_matrix): Sparse binary matrix representing annotation.
        clusters_matrix_obsv (csr_matrix): Sparse binary matrix representing observed clusters.
        observed_cluster_scores (np.ndarray): Observed cluster scores.
        cluster_score_func (Callable): Function to calculate cluster scores.

    Returns:
        tuple: Local counts of depletion and enrichment.
    """
    # Initialize local count matrices for this worker
    local_counts_depletion = np.zeros(observed_cluster_scores.shape)
    local_counts_enrichment = np.zeros(observed_cluster_scores.shape)

    # Each worker runs on one BLAS thread, since the workers already share the cores
    # NOTE: This does not work for Mac M chips due to a bug in the threadpoolctl package
    # This is currently a known issue and is being addressed by the maintainers [https://github.com/joblib/threadpoolctl/issues/135]
    with threadpool_limits(limits=1, user_api="blas"):
        for permuted_idxs in permutations:
            # Apply precomputed permutation
            annotation_matrix_permut = annotation_matrix[permuted_idxs]
            # Calculate permuted cluster scores
            with np.errstate(invalid="ignore", divide="ignore"):
                permuted_cluster_scores = cluster_score_func(
                    clusters_matrix_obsv, annotation_matrix_permut
                )

            # Update local depletion and enrichment counts
            local_counts_depletion = np.add(
                local_counts_depletion, permuted_cluster_scores <= observed_cluster_scores
            )
            local_counts_enrichment = np.add(
                local_counts_enrichment,
                permuted_cluster_scores >= observed_cluster_scores,
            )

    return local_counts_depletion, local_counts_enrichment
