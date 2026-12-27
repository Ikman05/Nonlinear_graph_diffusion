# Nonlinear diffusion on random hypergraphs

Can a neural network predict the state of a new weighted hypergraph at time $T=0.1$ as accurately and quickly as a short integration? This notebook compares eight neural architectures with explicit Euler and classical fourth-order Runge-Kutta (RK4). All methods solve the same 250 held-out initial value problems.

**Main result.** The 64-layer HGNN-edgeReLU achieved 1.182% mean relative error. Four FP32 RK4 steps gave 0.103% and took 7.56 ms per test batch, compared with 23.98 ms for the network on a Tesla T4. At a much smaller budget, FluxNet reached 2.097% in 1.78 ms. Four Euler steps took 1.75 ms and gave 4.247% error. These numbers describe this implementation, graph distribution and endpoint.

## Start here

The entry point is [random_diffusion.ipynb](random_diffusion.ipynb). The notebook generates the graphs and reference solutions from scratch. No external dataset, private credentials or pretrained weights are needed. Cell descriptions and many original plot labels are in Russian. The instructions below follow the numbered sections in the notebook.

| Goal | Setting | Work performed |
|---|---|---|
| Check that the environment works | `MODE = 'smoke'` | 32 graphs split 16/8/8, depths 4, 16, 100, one seed, 3 epochs, 20 fits |
| Reproduce the report | `MODE = 'full'` | 1,000 graphs split 500/250/250, six depths, three seeds, up to 500 epochs, 114 fits |
| Inspect existing results | Extract a completed ZIP and use the checks below | No training required |

## Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/). Choose **File → Open notebook → GitHub** and paste the URL of this repository, then select `random_diffusion.ipynb`. Alternatively, download the notebook from GitHub and use **File → Upload notebook**.
2. Select **Runtime → Change runtime type**, choose a GPU and save. A T4 most closely matches the recorded run. CPU execution also works, but the timings will describe a different device.
3. In the first code cell, set the three switches below. For an initial check use `smoke`. For the complete experiment use the configuration shown.
   
   ```python
   MODE = 'full'
   USE_DRIVE = True
   DOWNLOAD = False
   ```

4. Choose **Runtime → Run all**. With Drive enabled, authorize the mount when prompted. Check the printed configuration, device and output path. Keep the runtime connected during training. The line ending in `114/114` marks the final fit in the full experiment. Let the remaining analysis and export cells finish too.
5. The final cell creates a ZIP in the current working directory, normally `/content`. Download it using the displayed link or the Files panel. Setting `DOWNLOAD = True` requests an automatic browser download. With Drive enabled the unpacked results persist under `/content/drive/MyDrive`, while the ZIP is created in the runtime working directory.
6. Save a copy of the executed notebook if you want to retain the interactive outputs. The ZIP holds arrays, metrics and plots. It does not contain the notebook itself.

**Restarting after a disconnect.** Run the cells from the beginning with the same configuration. Data generation, reference integration and fixed-step benchmarks run again. A completed training run is loaded from its NPZ file. An interrupted fit restarts from epoch one. No optimizer checkpoint or trained state dictionary is stored. The reported sum of training times includes previously completed runs.

The output directory is `random_diffusion_<hash>`. The suffix is the first ten hexadecimal digits of SHA-256 over the serialized configuration, including package versions and the device name. A different GPU or library version can therefore start a separate directory. Changes to model code, the generator, tolerances or optimizer details can leave the hash unchanged. **Increment the version in the configuration or choose a fresh output root before running modified code.** To reproduce the original timing experiment, start in an empty directory.

## Run locally

Use a fresh Python environment. The following commands assume Python 3 is available as `python` and that the terminal is open in the repository root.

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell users can activate with .\.venv\Scripts\Activate.ps1 instead
python -m pip install --upgrade pip
python -m pip install torch numpy scipy pandas matplotlib jupyterlab ipykernel jinja2
python -m ipykernel install --user --name diffusion --display-name "Python (diffusion)"
python -m jupyter lab
```

Open the notebook, choose **Python (diffusion)**, leave `USE_DRIVE = False` and `DOWNLOAD = False`, and run all cells. For NVIDIA hardware, install a CUDA-compatible PyTorch build for your driver using the [PyTorch installer](https://pytorch.org/get-started/locally/) and verify the device in the first cell. The full run uses a single training batch. If GPU memory runs out, try a larger GPU or check the setup in smoke mode. Reducing width or depth changes the experiment.

**Recorded environment.** Python 3.13.18, PyTorch 2.14.1+cu130, NumPy 2.4.6, SciPy 1.16.3, Tesla T4. See `config.json` in the output directory. The installation commands install compatible current packages. They do not pin the original Colab image. Device kernels, timings, stopping epochs and depth choices may differ across systems. The three seeds share a single split.

## Mathematical task

For hyperedge $e$ let $s_e$ be its size, $w_e$ its weight, $m_e$ its current mean and $v_e$ its population variance. Each vertex receives a contribution from every incident hyperedge.

$$
m_e=\frac{1}{s_e}\sum_{i\in e}u_i,\qquad
v_e=\frac{1}{s_e}\sum_{i\in e}(u_i-m_e)^2.
$$

$$
\frac{du_i}{dt}=\sum_{e\ni i} w_e(1+9v_e^2)(m_e-u_i),\qquad
u(0)=x,\quad T=0.1.
$$

The square applies to the **variance**. When $v_e=1/3$ the baseline rate doubles. All contributions within one hyperedge sum to zero. At a maximum the derivative is nonpositive and at a minimum it is nonnegative. These properties give checks on the calculation. Training uses only endpoint MSE.

## Reproduce the experiment section by section

### 1. Generate a connected dataset

- Use NumPy `default_rng(711)`. Draw all vertex counts uniformly from 20 through 60 and all hyperedge counts from 10 through 100. Sample initial hyperedge sizes from 3 through 8. If the total capacity after reserving one overlap per additional hyperedge is insufficient, enlarge randomly chosen hyperedges up to size 8.
- Permute vertices. The first hyperedge starts a component. Later hyperedges attach new vertices to seen ones until all vertices are covered. Sample remaining hyperedges without duplicate sets. This construction guarantees connectivity and induces a specific distribution over structures.
- Draw weights uniformly from [0.5, 1.5] and one initial vector per graph uniformly from [0, 2]. The same generator then permutes graph indices for the split. Preserve the order of random draws to recover the same data.
- The dense incidence matrices have shape `(1000, 60, 100)`. Vertex arrays have shape `(1000, 60)`. Use only the first `N[i]` vertices and `M[i]` hyperedges. The masks exclude padding from loss and evaluation. IDs in the split arrays are zero-based global graph indices.

### 2. Compute the reference

SciPy `solve_ivp` uses adaptive DOP853 in double precision with `rtol=1e-10`, `atol=1e-12`. The notebook checks completion, the final time and initial bounds. It repeats 50 random cases and the maximum-weighted-degree case with `rtol=1e-12`, `atol=1e-14`, removing duplicate indices. The reference run checked 51 graphs. The largest absolute difference was about 4.28e-12. This is a tolerance sensitivity check on a subset.

### 3. Benchmark explicit integration

Use $h=T/s$ for $s=1,2,4,8,16,32,64$ in FP32 and FP64. Euler uses one right-hand-side evaluation per step and RK4 uses four. Identity returns the initial state. The reference is independent of these fixed-step implementations.

A failure means a nonfinite final value or a final magnitude above $10^6$ on a real vertex. Failed graphs have missing error fields. Always check the failure column before comparing means. In FP32, RK4 failed on 30 graphs at one step and 11 at two. The two-step error describes only the 239 successful graphs. Four steps were the first tested RK4 configuration with complete coverage.

For GPU timing, build the input tensors and operators first. Run one untimed call, synchronize CUDA before and after each of five timed calls and take the median wall-clock time in milliseconds. One call predicts all 250 test graphs. Model timings are averaged over three seeds. Training, data transfers and preparation are excluded. The 114 training loops together took about 59.5 minutes in the recorded run, before generation, analysis and export.

### 4. Check the model implementations

Let $H$ be the vertex-by-hyperedge incidence matrix, $W$ the diagonal weight matrix, $B$ the diagonal hyperedge size matrix and $D$ the diagonal weighted vertex degree matrix. On real vertices define

$$
U=B^{-1}H^\top,\quad V=D^{-1}HW,\quad P=UD^{-1/2},\quad Q=D^{-1/2}HW.
$$

The pair matrix is $HWH^\top$ with its diagonal **replaced** by ones. Normalize it symmetrically by its new row sums to obtain $G$. Features are $x_i-1$ and $D_{ii}/10$. For the six deep models, an affine projection and ReLU give 24 hidden features. Each of the $L-2$ blocks computes one message $M$ and updates $Z$ as follows, with separate affine maps $A,C$ per block and $\rho$ denoting ReLU.

$$
Z_{new}=\operatorname{LayerNorm}\left(Z+\frac{\rho(M)}{\sqrt{L-2}}\right).
$$

| Implementation | Message or prediction rule |
|---|---|
| Logistic | Twice a sigmoid of an affine map of the two vertex features and $(VUx)_i-1$. Bounded regression. |
| MLP | $A(Z)$ |
| GCN | $G A(Z)$ |
| HGNN | $QP A(Z)$ |
| HGNN-edgeReLU | $Q\rho(P A(Z))$ |
| HNHN | $A(V\rho(C(UZ)))$ |
| HNHN-linearEdge | $A(VC(UZ))$ |
| FluxNet | Four shared substeps using current hyperedge statistics, described below. |

Layer normalization acts across channels. The final projection adds one correction to each initial value. Depth includes the input and output projections. Each HNHN block has an additional learned hyperedge map. The two 64-layer HGNN variants have 40,273 parameters each.

FluxNet maps the mean and variance of each hyperedge through `Linear(2,24) → SiLU → Linear(24,2)`. The final weights start with standard deviation 0.01 and zero bias. Its 122 parameters are shared over four updates. At each update, recompute mean and variance, clamp the variance to zero from below, and predict $(a_e,b_e)$. Then update

$$
u_i \leftarrow u_i+\frac{T}{4}\sum_{e\ni i}w_e(a_e-b_e u_i).
$$

The model has access to statistics used by the true law. The learned outputs are independent, so the exact identity $a_e=b_e m_e$ is not imposed. The notebook checks shapes, masks and finite gradients before training.

### 5–7. Train, select depth and compare epoch budgets

1. Sweep 4, 8, 16, 32, 64 and 100 layers for the six deep networks. Logistic has depth code 1. FluxNet has code 0 for its fixed four-update architecture. With seeds 11, 29 and 53 this gives $(6\times6+2)\times3=114$ fits.
2. Make one full-batch AdamW update per epoch. Use learning rate 0.003, weight decay 0.0001 and gradient norm clipping at 1. Average squared error within each graph before averaging over the 500 graphs. The width and optimizer settings are shared controls. There was no separate width or learning-rate search.
3. Evaluate on all 250 validation graphs after each update. Restore the checkpoint with the smallest validation MSE. Stop after 40 consecutive epochs without improvement or at epoch 500. The history records training loss before the update and validation loss after it.
4. For each architecture, choose the depth with the smallest mean best validation MSE over the three seeds. Break ties in favor of fewer layers. Test predictions are saved for every configuration, but the test errors do not select the depth.
5. Compare budgets of 1, 5, 10, 20, 40, 80, 120, 160, 200, 250, 300, 400 and 500 epochs using the running minimum validation MSE. Keep the last best value after early stopping. These are prefixes of the same training runs at a fixed selected depth. A separate depth search at each budget could select different models.

### 8–11. Read the results

For a graph with reference $y$, prediction $p$ and initial state $x$, the reported relative error is $\lVert p-y\rVert_2/\max(\lVert y\rVert_2,10^{-8})$. The change metric replaces $y$ in the denominator by $y-x$. Compute RMSE, MAE and maximum absolute error within each graph. Average graph scores with equal weights, then average the three runs. The sample standard deviation in the summary is across initializations. The 95th percentile uses per-graph errors averaged across seeds.

| Method | Selected depth or steps | Mean relative error | Test batch (ms) |
|---|---:|---:|---:|
| Identity | 0 | 29.54% | input only |
| Logistic | fixed | 11.718% | 0.14 |
| MLP | 100 | 5.487% | 20.16 |
| GCN | 64 | 1.463% | 16.25 |
| HGNN | 64 | 1.269% | 16.40 |
| HGNN-edgeReLU | 64 | 1.182% | 23.98 |
| HNHN | 32 | 1.455% | 13.79 |
| HNHN-linearEdge | 32 | 1.663% | 13.46 |
| FluxNet | fixed | 2.097% | 1.78 |
| Euler FP32 | 16 | 0.769% | 6.40 |
| RK4 FP32 | 4 | 0.103% | 7.56 |
| RK4 FP32 | 8 | 0.0064% | 14.98 |

The best network's error relative to the diffusion increment is 5.08%. Its mean relative error on the endpoint is 1.18%. These use different denominators. For comparing speeds, use the same device, precision, batch size and failure policy. Four RK4 steps are a tested operating point. The best setting depends on the required tolerance.

## Locate the results

The final ZIP contains the following files at its root. The suffix of the directory depends on the configuration. The recorded full run used `random_diffusion_07ab1b1e10`.

| Files | Contents |
|---|---|
| `config.json`, `graphs.csv`, `dataset.npz` | Environment and settings, graph descriptors, incidence H, weights W, inputs X, references Y, counts N and M, split indices and function evaluation counts |
| `accuracy_check.csv`, `numerical.csv` | Reference sensitivity and per-graph solver scores including failures |
| `<model>_<L>_<seed>.npz` | Best-checkpoint test predictions (`pred`, in test-index order), training history (`hist`) and JSON metadata (`info`) |
| `runs.csv`, `history.csv`, `per_graph.csv` | One row per fit, per epoch and per test graph per fit, respectively |
| `depth.csv`, `selected.csv`, `summary.csv` | Means by depth, 24 selected runs and grouped mean/standard deviation |
| `budgets.csv`, `graph_errors.csv` | Error versus training budget and seed-averaged test scores joined to graph descriptors |
| `equivalent_steps.csv`, `ratio_rk4.csv` | First tested successful step count meeting each network's mean error, and graph-level ratios against FP64 RK4 at 64 steps |
| `*.png` | Data checks, learning curves, depth sweeps, solver comparisons and example forecasts |

The figures in the report redraw the recorded values in English. For the first forecast, use the test graph in position 125 after sorting by hyperedge count and the first initialization of the selected HGNN-edgeReLU. Table 5 uses the post-processing check below.

## Verify an extracted full run

Open a Python session in the directory containing `config.json` and `dataset.npz` and run the following block. It recomputes the selection using only validation results, then checks the solver means and recomputes the physical diagnostics in Table 5 directly from the saved test arrays. To use it inside the notebook set `root = OUT`.

~~~python
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(".")
data = np.load(root / "dataset.npz")
runs = pd.read_csv(root / "runs.csv")
assert len(runs) == 114 and not runs.duplicated(["model", "L", "seed"]).any()
assert len(pd.read_csv(root / "per_graph.csv")) == 28500
ids = np.concatenate([data[s] for s in ("train", "val", "test")])
assert np.array_equal(np.sort(ids), np.arange(1000))
grid = runs.groupby(["model", "L"], as_index=False).val.mean()
choice = grid.sort_values(["val", "L"]).drop_duplicates("model")
chosen = runs.merge(choice[["model", "L"]], on=["model", "L"])
assert len(chosen) == 24
print(chosen.groupby("model")[["rel", "ms", "train_s"]].mean())
solvers = pd.read_csv(root / "numerical.csv")
print(solvers.groupby(["method", "steps"])[["failed", "rel", "ms"]].mean())

for name, group in chosen.groupby("model"):
    drift = []
    outside = increases = 0
    for filename in group.file:
        with np.load(root / filename) as run:
            predictions = run["pred"].astype(float)
        for graph, row in zip(data["test"], predictions):
            n = int(data["N"][graph])
            x, p = data["X"][graph, :n], row[:n]
            drift.append(100 * abs((p - x).sum()) / x.sum())
            outside += int(p.min() < x.min()-1e-6 or p.max() > x.max()+1e-6)
            initial = ((x - x.mean())**2).sum()
            final = ((p - x.mean())**2).sum()
            increases += int(final > initial + 1e-6)
    assert len(drift) == 750
    print(name, np.mean(drift), max(drift), outside, increases)
~~~

In the recorded run HGNN-edgeReLU had a mean absolute relative drift of 0.225% and a maximum of 1.275%. There were zero endpoint range violations and zero energy increases across 6,000 selected predictions at the stated tolerance. This test checks only the endpoint, on one set of initial conditions. A structural guarantee would require a proof about the network update.

## Interpreting a new run

- Check `accuracy_check.csv`, numerical failure rates and the graph split before interpreting the ranking. Timings can vary with GPU load even when the data are identical.
- The validation error improved through epoch 500 in many fits. The depth sweep compares networks at a fixed width and epoch limit. Both parameter count and computation per epoch change with depth.
- The test set contains new connected structures from the training generator. The experiment does not measure transfer to different graph families, higher weight ranges, larger systems or multiple forecast horizons.
- Retain the exact source notebook, the output ZIP and the environment information together. To reproduce an individual prediction without training, load the corresponding test row of `pred`. To obtain a model for new inputs, rerun training and save its best weights explicitly.

## References

The implementation adapts [GCN](https://arxiv.org/abs/1609.02907), [HGNN](https://arxiv.org/abs/1809.09401) and [HNHN](https://arxiv.org/abs/2006.12278) to regression. The reference uses [SciPy solve_ivp](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html). The notebook defines the exact operators and initialization used for this study.
