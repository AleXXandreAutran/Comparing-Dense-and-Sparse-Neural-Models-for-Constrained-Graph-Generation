# Comparing Dense and Sparse Graph Generation

This PyTorch project compares dense and sparse models for generating connected graphs under an edge budget. It measures graph quality, memory use and generation time, and includes the trained models and results.

## Results

Nine models were trained on stochastic block model and planar graphs with 32 nodes and 64 edges. All generated graphs met the connectivity and edge-budget constraints.

### Runtime and memory

At 512 nodes, sparse generation used less memory than dense generation but took about three times longer.

![Runtime, memory use, and candidate counts as graph size increases](figures/research/scaling.png)

### Graph quality

Dense models matched the clustering of the test graphs better than sparse ones at the same number of steps. None of the generated graphs were planar.

![Degree, clustering, and spectral MMD² for SBM and planar graph datasets](figures/research/quality.png)

### Moving agents

For agents that move over time, keeping and repairing the previous graph is compared with rebuilding it at every frame.

![Connection changes, algebraic connectivity, and runtime in the moving-agent experiment](figures/research/dynamic.png)

Details are in [results](docs/RESULTS.md) and [methods](docs/METHODS.md).

## Quick start

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m frugal_graphs.research sample --nodes 32 --budget 64 --degree-cap 6 --output generated/demo
```

## License

[MIT License](LICENSE). Copyright © 2026 Alexandre Autran.
