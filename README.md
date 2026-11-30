# fos: Poisson semi-NMF for whole-brain Fos maps

This package fits a factor model to whole-brain Fos imaging data, described in Friedmann et al. ([TODO: title, journal, year]). Each mouse's Fos map is summarized by a set of brain-wide non-negative **factors**, i.e. spatial maps of Fos activity, shared across all mice. Each mouse also has a short vector of real-valued **loadings** (called *weights* in the paper) saying how much it uses each factor. The loadings are low-dimensional features of each brain that can be compared across drug groups, used to classify treatments, or related to behavior.

The model is fit jointly to two measurements per mouse and voxel:

- **cell count**: the number of Fos-positive cells in the voxel;
- **mean intensity**: the mean log Fos intensity of those cells.

## Model

The model treats each brain's detected cells and their Fos intensities as a marked spatial point process and discretizes it into voxels. Let $N_{m,v}$ be the cell count and $\bar{y}_{m,v}$ the mean log intensity for mouse $m = 1, \dots, M$ and voxel $v = 1, \dots, V$. The model is

$$
\begin{aligned}
N_{m,v} &\sim \mathrm{Po}\big(f(a_{m,v})\big), & a_{m,v} &= \gamma_v + \textstyle\sum_{k=0}^{K} \beta_{m,k}\, \theta_{k,v}, \\
\bar{y}_{m,v} &\sim \mathrm{N}\big(\mu_{m,v},\; \sigma_v^2 / N_{m,v}\big), & \mu_{m,v} &= \gamma'_v + \textstyle\sum_{k=0}^{K} \beta'_{m,k}\, \theta_{k,v},
\end{aligned}
$$

where $f$ is the softplus function and

- $\theta_k$ ($k = 1, \dots, K$) are the **shared factors**, non-negative and normalized to sum to one over voxels, so each can be read as a distribution of Fos activity across the brain;
- $\beta_{m,k}, \beta'_{m,k}$ ($k \geq 1$) are the per-mouse **count loadings** and **intensity loadings**, which may be negative (hence *semi*-NMF);
- $\theta_0 = \mathbf{1}$, so $\beta_{m,0}, \beta'_{m,0}$ are **per-mouse effects** absorbing each mouse's overall Fos level;
- $\gamma_v, \gamma'_v$ are **per-voxel effects** absorbing the average map, so the loadings describe each mouse's deviation from it;
- $\sigma_v^2$ is a per-voxel variance of single-cell log intensity. The intensity term applies only where $N_{m,v} > 0$.

The loadings have a Laplace prior (an elastic-net prior is also supported), the factors a uniform Dirichlet prior, and the variances a weak inverse-gamma prior. The model is fit by maximum a posteriori estimation with a proximal Newton method:

- coordinate ascent on a quadratic approximation of the log likelihood, alternating between per-mouse parameters (in parallel across mice) and factors (in parallel across voxels);
- a backtracking line search after each block;
- closed-form variance updates.

It is compiled with JAX to run on a GPU. Parameters are initialized with a non-negative SVD, which also sets the per-voxel effects. **In this implementation the per-voxel effects stay fixed at their initial values** (the average transformed counts and the count-weighted average intensities across mice).

**The full model, derivations, and algorithm are in the technical note, [`docs/technical_note.pdf`](docs/technical_note.pdf)** (LaTeX source in `docs/`). The note uses the same notation as this README, and its last section maps each symbol to the variable names in the code.

The model has no batch term. In the paper, effects of the experimental batch (week) are handled when analyzing the fitted loadings, not inside the model.

## Installation

The code requires Python ≥ 3.9 and JAX. Install JAX for your hardware first, following the [JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html) (a GPU is strongly recommended for whole-brain data). Then:

```bash
git clone https://github.com/lindermanlab/fos.git
cd fos
pip install -e .
pip install tensorflow-probability jaxtyping fastprogress numpy scipy
```

The scripts and notebooks also use `click`, `pandas`, `scikit-learn`, `matplotlib`, and `wandb` (for logging).

## Quick start

```python
from fos import seminmf_full as seminmf

# counts:    (num_mice, num_voxels) array of Fos+ cell counts
# intensity: (num_mice, num_voxels) array of mean log intensity per voxel
#            (set to 0 where counts == 0)

num_factors = 14
params = seminmf.initialize_nnsvd(counts, intensity, num_factors, "softplus")

params, losses, heldout_lls = seminmf.fit_poisson_seminmf(
    counts, intensity, params,
    mask=None,                  # boolean (num_mice, num_voxels); False = held out
    mean_func="softplus",
    sparsity_penalty=0.01,      # strength of the prior on the weights
    elastic_net_frac=1.0,       # 1.0 = pure L1 (Laplace); 0.0 = pure L2
    num_iters=500,
    num_coord_ascent_iters=1,
    tolerance=1e-5,
)

params.factors              # (K, V) shared factors, theta_{1:K}
params.count_loadings       # (M, K) count loadings, beta_{m,1:K}
params.intensity_loadings   # (M, K) intensity loadings, beta'_{m,1:K}
params.count_row_effects    # (M,) per-mouse effects, beta_{m,0}
params.count_col_effects    # (V,) per-voxel effects, gamma_v
```

The function defaults (`sparsity_penalty=1.0`, `elastic_net_frac=0.0`) differ from the paper. Pass the values above to reproduce it.

To estimate weights for **new mice** with the factors held fixed, as for held-out mice:

```python
new_params, _, _ = seminmf.predict_poisson_seminmf(
    new_counts, new_intensity, params,
    mean_func="softplus", sparsity_penalty=0.01, elastic_net_frac=1.0,
    num_iters=100, num_coord_ascent_iters=1, tolerance=1e-8,
)
new_params.count_loadings
```

`predict_poisson_seminmf` uses the factors, per-voxel effects, and variances in `params` and re-estimates only the per-mouse parameters.

The settings above (14 factors, L1 strength 0.01) are those used in the paper. They were chosen by cross-validation: for each mouse, three random 10 × 10 × 10 blocks of voxels were held out, and the grid covered K ∈ {2, 4, …, 24} and α ∈ {10⁻⁴, …, 10⁰}. See the technical note, Section 3. Pass a `mask` to `fit_poisson_seminmf` to hold out entries; `heldout_lls` then tracks the held-out log likelihood.

## Repository layout

| Path | Contents |
|---|---|
| `fos/seminmf_full.py` | The model: parameters (`SemiNMFParams`), initialization (`initialize_nnsvd`, `initialize_prediction`), fitting (`fit_poisson_seminmf`), prediction for new mice (`predict_poisson_seminmf`), held-out log likelihood (`heldout_loglike`). |
| `fos/prox.py`, `fos/utils.py` | Proximal operators (soft thresholding, simplex projection) and pytree helpers. |
| `fos/old/` | Earlier model versions kept for reference. **Not used in the paper.** |
| `docs/` | Technical note on the model and algorithm: `technical_note.pdf` and its LaTeX source (`main.tex`, `preamble.tex`, `refs.bib`). Build with `latexmk -pdf -jobname=technical_note main.tex`. |
| `scripts/compress_fos_csvs.py` | Converts per-cell detections (one CSV per mouse) to per-voxel cell counts and mean log intensities. |
| `scripts/downsample_fos_npzs.py` | Aggregates voxels to 100 µm (counts summed, mean log intensity averaged over cells). |
| `scripts/process_fos.py` | Stacks the mice into a (mice × voxels) matrix restricted to voxels with any detected cells. |
| `scripts/seminmf-fos-heldout.py` | Fits the model to a random 75% of mice and saves the parameters, for held-out predictions. |
| `scripts/seminmf-fos-boostrap.py`, `scripts/serotonin_bootstrap.sh` | Stratified bootstrap fits (SLURM). |
| `notebooks/simple_demo_v4.ipynb` | Small demonstration of the model. |
| `notebooks/fos_counts_intensity.ipynb` | Fits the full model and plots factors and weights (including weights by drug and by batch). |
| `notebooks/2024-05-30 seminmf-fos-boostrap.ipynb` | Analysis of the bootstrap fits. |
| `notebooks/2024-06-18 fos-behavior predictions.ipynb`, `notebooks/2024-07-09 fos-behavior-heldout.ipynb` | Prediction of behavior from Fos weights (and the reverse), in held-out mice. |
| `notebooks/2024-07-25 seminmf-fos-postprocess.ipynb` | Post-processing of fitted models. |

The scripts contain hard-coded paths from the original analysis (the Stanford Sherlock cluster and personal machines). Set `--data_dir` and `--results_dir`, or edit the paths, before running.

## Data

The fitting scripts and notebooks read `downsampled_data_4.npz` (arrays `counts`, `intensity`, and `mouse_inds`; counts and intensity have shape mice × 89 × 95 × 80 at 100 µm resolution) and `drug_ids.npy`. These are derived from the per-cell Fos detections released with the paper. [TODO: data repository link. The step that assembles the per-mouse files into `downsampled_data_4.npz` is not yet in this repository.]

## Related code

- Behavioral tensor decomposition (Dirichlet Tucker decomposition): https://github.com/lindermanlab/dirichlet-tucker
- [TODO: paper repository that maps each figure to the code that generates it]

## Citation

If you use this code, please cite:

> [TODO: full citation for Friedmann et al.]

## License

MIT (see `LICENSE`).
