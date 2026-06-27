from abc import abstractmethod

import datajoint as dj
import numpy as np
from matplotlib import pyplot as plt


class LayerNameTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_z_dens
        ---
        w_l1 : float32  # weight for layer 1
        w_l2 : float32  # weight for layer 2
        w_l3 : float32  # weight for layer 3
        w_l4 : float32  # weight for layer 4
        w_l5 : float32  # weight for layer 5
        w_l6 : float32  # weight for layer 6
        w_l7 : float32  # weight for layer 7
        w_l8 : float32  # weight for layer 7

        layer_name : varchar(16)  # name of the layer based on the weights
        """
        return definition

    @property
    @abstractmethod
    def tab_z_dens(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_z_dens.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, plot_init=False, plot_fit=False, verbose: bool = False):
        z_dens, zmin, zmax = (self.tab_z_dens & key).fetch1(
            "z_dens", "zmin", "zmax"
        )

        if np.sum(z_dens) == 0:
            if verbose:
                print(f"Skipping key {key} because z_dens is all zeros")
            return

        results = compute_percentiles_from_histogram(
            bin_edges=np.linspace(zmin, zmax, z_dens.shape[0] + 1),
            frequencies=z_dens,
            percentiles=self._percentiles,
        )

        results = {f'perc_z_{p:03d}': results[p] for p in self._percentiles}

        row = dict(
            **key,
            **results,
        )

        self.insert1(row)

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch("KEY"))

        z_dens, zmin, zmax = (self.tab_z_dens & key).fetch1(
            "z_dens", "zmin", "zmax"
        )
        z_grid = np.linspace(zmin, zmax, z_dens.shape[0])

        perc_z_dict = (self & key).fetch1()

        # Plot
        fig, ax = plt.subplots(1, 1, figsize=(6, 4))
        ax.plot(z_grid, z_dens, label="data", color="C0")
        ax.set_xlabel("Z (um)")
        ax.set_ylabel("Density (a.u.)")

        cmap = plt.get_cmap('viridis')

        for p in self._percentiles:
            perc = perc_z_dict[f'perc_z_{p:03d}']
            ax.axvline(perc, linestyle='--', label=f'{p}th perc: {perc:.1f} um', color=cmap(p / 100))

        ax.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=12)
        plt.show()

def compute_percentiles_from_histogram(bin_edges, frequencies, percentiles=None):
    """
    Compute percentiles from histogram data using linear interpolation.

    Parameters:
    -----------
    bin_edges : array-like
        The edges of the histogram bins (length = n_bins + 1)
    frequencies : array-like
        The frequency count for each bin (length = n_bins)
    percentiles : array-like, optional
        Percentile values to compute (0-100). If None, computes quartiles.
        Examples: [25, 50, 75] for quartiles, [10, 90] for deciles

    Returns:
    --------
    dict : Dictionary containing computed percentiles
           Keys are 'P{percentile}' (e.g., 'P25', 'P50', 'P95')
    """
    if percentiles is None:
        percentiles = [25, 50, 75]

    percentiles = np.array(percentiles)

    # Validate percentiles
    if np.any(percentiles < 0) or np.any(percentiles > 100):
        raise ValueError("Percentiles must be between 0 and 100")

    frequencies = np.array(frequencies)
    bin_edges = np.array(bin_edges)

    # Calculate bin widths
    bin_widths = np.diff(bin_edges)

    # Calculate cumulative frequencies
    cumsum = np.cumsum(frequencies)
    n = cumsum[-1]

    if n == 0:
        raise ValueError("Total frequency is zero")

    def interpolate_percentile(percentile):
        """Interpolate to find the percentile value"""
        # Calculate the position for this percentile
        position = (percentile / 100) * n

        # Find the bin containing this position
        bin_idx = np.searchsorted(cumsum, position, side='right')

        # Handle edge cases
        if bin_idx == 0:
            cf_prev = 0
        else:
            cf_prev = cumsum[bin_idx - 1]

        # Handle case where position is beyond all data
        if bin_idx >= len(bin_edges) - 1:
            return bin_edges[-1]

        # Linear interpolation within the bin
        L = bin_edges[bin_idx]  # Lower boundary
        f = frequencies[bin_idx]  # Frequency in this bin
        w = bin_widths[bin_idx]  # Width of bin

        if f == 0:
            return L

        percentile_value = L + ((position - cf_prev) / f) * w
        return percentile_value

    results = {}
    for p in percentiles:
        results[p] = interpolate_percentile(p)

    return results
