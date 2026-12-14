"""NumPyro chain transform: pmap across devices, vmap within each device."""
from functools import wraps

DEVICE_AXIS = "hmc_devices"
LOCAL_CHAIN_AXIS = "hmc_local_chains"
HMC_NUMPYRO_CHAIN_METHODS = frozenset({'auto', 'parallel', 'vectorized', 'sequential', 'hybrid'})


class HybridChainMap:
    """Keep a flat public chain axis for samples, diagnostics and checkpoints.

    Only inside the transform is the axis split into devices and local chains.
    NumPyro receives a single-chain function; vmap maps that complete function,
    including its postprocessing, without changing the MCMC kernel interface.
    """

    def __init__(self, num_chains, chains_per_device=1):
        import jax

        for name, value in (("num_chains", num_chains), ("chains_per_device", chains_per_device)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if num_chains % chains_per_device:
            raise ValueError("Hybrid num_chains must be divisible by chains_per_device.")
        self.num_chains = num_chains
        self.chains_per_device = chains_per_device
        self.num_devices = num_chains // chains_per_device
        available = jax.local_devices()
        if self.num_devices > len(available):
            raise ValueError(
                f"Hybrid HMC needs {self.num_devices} JAX devices for {num_chains} chains "
                f"with {chains_per_device} chains per device, but only {len(available)} are visible. "
                "Select more GPUs or increase chains_per_device (--chains-per-gpu)."
            )
        self.devices = tuple(available[:self.num_devices])

    def __call__(self, function):
        import jax
        import jax.numpy as jnp

        mapped = jax.pmap(
            jax.vmap(function, axis_name=LOCAL_CHAIN_AXIS),
            devices=self.devices, axis_name=DEVICE_AXIS,
        )

        @wraps(function)
        def apply(arguments):
            def group(value):
                value = jnp.asarray(value)
                if value.ndim == 0 or value.shape[0] != self.num_chains:
                    raise ValueError("Hybrid HMC input must have one leading entry per chain.")
                return value.reshape((self.num_devices, self.chains_per_device) + value.shape[1:])

            grouped = jax.tree_util.tree_map(group, arguments)
            result = mapped(grouped)
            return jax.tree_util.tree_map(
                lambda value: value.reshape((self.num_chains,) + value.shape[2:]), result,
            )

        return apply


def resolve_chain_method_hmc_numpyro(args):
    """
    Choose NumPyro MCMC chain execution strategy.

    ``auto`` (default):
      - multiple JAX devices and num_chains > 1 -> ``parallel`` (pmap, 1 chain/GPU)
      - single device and num_chains > 1 -> ``vectorized`` (vmap on one GPU)
      - otherwise -> ``parallel``
    """
    method = str(getattr(args, 'chain_method_hmc_numpyro', 'auto')).strip().lower()
    if method not in HMC_NUMPYRO_CHAIN_METHODS:
        raise ValueError(
            f"Unknown chain_method_hmc_numpyro {method!r}. "
            f"Choose one of: {sorted(HMC_NUMPYRO_CHAIN_METHODS)}"
        )

    import jax

    n_devices = jax.local_device_count()
    n_chains = int(getattr(args, 'num_chains_hmc_numpyro', 1))
    if method != 'auto':
        return method
    if n_chains > 1 and n_devices > 1:
        return 'parallel'
    if n_chains > 1:
        return 'vectorized'
    return 'parallel'
