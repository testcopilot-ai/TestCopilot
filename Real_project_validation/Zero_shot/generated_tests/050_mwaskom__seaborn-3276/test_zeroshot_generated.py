import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from seaborn import matrix as mat

class TestHeatmapNormNone:
    def test_heatmap_with_explicit_norm_none(self):
        """Test that passing norm=None explicitly does not break vmin/vmax handling."""
        vals = np.linspace(0.2, 1, 9)
        cmap = plt.cm.binary
        
        # Create two heatmaps: one with default norm, one with explicit norm=None
        fig, (ax1, ax2) = plt.subplots(2)
        
        # Default norm (norm not passed)
        sns.heatmap([vals], vmin=0, cmap=cmap, ax=ax1)
        fc_default = ax1.collections[0].get_facecolors()
        
        # Explicit norm=None
        sns.heatmap([vals], vmin=0, norm=None, cmap=cmap, ax=ax2)
        fc_explicit = ax2.collections[0].get_facecolors()
        
        # Both should produce the same colors
        np.testing.assert_array_almost_equal(fc_default, fc_explicit, decimal=2)
        
        plt.close(fig)
    
    def test_heatmap_norm_none_vmin_vmax(self):
        """Test that vmin/vmax are still applied when norm=None is passed."""
        data = np.array([[0.1, 0.5], [0.9, 1.0]])
        
        fig, ax = plt.subplots()
        sns.heatmap(data, vmin=0.2, vmax=0.8, norm=None, ax=ax)
        
        # Get the face colors
        fc = ax.collections[0].get_facecolors()
        
        # Values below vmin should be mapped to vmin color
        # Values above vmax should be mapped to vmax color
        # This test just ensures no exception is raised and colors are reasonable
        assert fc.shape == (4, 4)  # 4 cells, RGBA
        assert np.all(fc >= 0) and np.all(fc <= 1)
        
        plt.close(fig)
    
    def test_heatmap_norm_none_consistency(self):
        """Test consistency between norm=None and default norm for same data."""
        data = np.random.rand(5, 5)
        
        fig, (ax1, ax2) = plt.subplots(1, 2)
        
        sns.heatmap(data, ax=ax1)
        sns.heatmap(data, norm=None, ax=ax2)
        
        fc1 = ax1.collections[0].get_facecolors()
        fc2 = ax2.collections[0].get_facecolors()
        
        np.testing.assert_array_almost_equal(fc1, fc2, decimal=2)
        
        plt.close(fig)