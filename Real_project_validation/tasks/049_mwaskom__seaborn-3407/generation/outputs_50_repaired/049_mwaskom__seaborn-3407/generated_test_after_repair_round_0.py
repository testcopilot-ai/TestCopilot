import numpy as np
import pandas as pd
import seaborn as sns
from seaborn import axisgrid as ag
import matplotlib
matplotlib.use('Agg')


class TestPairGrid:

    def test_pairplot_column_multiindex(self):
        cols = pd.MultiIndex.from_arrays([["x", "y"], [1, 2]])
        df = self.df[["x", "y"]].set_axis(cols, axis=1)
        g = ag.pairplot(df)
        assert g.diag_vars == list(cols)