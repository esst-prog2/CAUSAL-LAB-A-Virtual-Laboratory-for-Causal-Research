"""Causal Lab: a virtual laboratory for causal research.

The Streamlit app is causal_lab/app.py. The estimators, simulated worlds,
checks and theory models are importable without Streamlit, for example:

    from causal_lab.estimators.did import estimate_did
    from causal_lab.simulation_engine.dgp import VirtualWorldConfig, generate

Only causal_lab.ui and causal_lab.utils.deployment need Streamlit
(pip install "causal-lab[app]").
"""
__version__ = "1.0"   # same as utils.reproducibility.APP_VERSION and pyproject.toml (tests/test_package.py)
