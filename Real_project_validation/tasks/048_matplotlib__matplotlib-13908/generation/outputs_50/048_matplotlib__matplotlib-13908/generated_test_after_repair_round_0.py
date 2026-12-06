import numpy as np
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


def test_minor_ticklabels_at_major_positions():
    """
    Test that minor tick labels at positions of major ticks are visible.
    Regression test for issue where minor ticklabels were missing at major tick positions.
    """
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.ones(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    # Force a draw to update ticks
    fig.canvas.draw()

    # Get all minor tick labels
    minor_labels = ax.xaxis.get_minorticklabels()
    minor_label_texts = [label.get_text() for label in minor_labels]

    # Check that '00:00' labels are present (they should be at major tick positions)
    assert '00:00' in minor_label_texts, (
        "Minor tick label '00:00' is missing at major tick position"
    )

    # Check that we have all expected minor tick labels
    # For 3 days with 4 hourly ticks per day (0,6,12,18), we expect 12 labels
    # (including those at major positions)
    assert len(minor_label_texts) == 12, (
        f"Expected 12 minor tick labels, got {len(minor_label_texts)}"
    )