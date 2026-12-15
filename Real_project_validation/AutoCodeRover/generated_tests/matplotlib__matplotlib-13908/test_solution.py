import numpy as np
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.testing.decorators import check_figures_equal


def test_minor_ticklabels_at_major_positions():
    """Test that minor ticklabels are present at positions of major ticks."""
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.random.rand(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    fig.canvas.draw()

    # Get all tick labels (both major and minor)
    major_labels = [label.get_text() for label in ax.xaxis.get_majorticklabels()]
    minor_labels = [label.get_text() for label in ax.xaxis.get_minorticklabels()]

    # Check that '00:00' appears in minor labels (it should be at major tick positions)
    assert '00:00' in minor_labels, "Minor ticklabel '00:00' is missing at major tick position"


def test_minor_ticklabels_count():
    """Test that the correct number of minor ticklabels are present."""
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.random.rand(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    fig.canvas.draw()

    minor_labels = ax.xaxis.get_minorticklabels()
    # For 3 days with 4 minor ticks per day, we expect 12 minor ticklabels
    assert len(minor_labels) == 12, f"Expected 12 minor ticklabels, got {len(minor_labels)}"


def test_minor_ticklabels_visibility():
    """Test that all minor ticklabels are visible (not empty strings)."""
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.random.rand(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    fig.canvas.draw()

    minor_labels = [label.get_text() for label in ax.xaxis.get_minorticklabels()]
    # All minor labels should be non-empty
    assert all(label != '' for label in minor_labels), "Some minor ticklabels are empty"


def test_minor_ticklabels_at_midnight():
    """Test that minor ticklabels at midnight (00:00) are present for each day."""
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.random.rand(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    fig.canvas.draw()

    minor_labels = [label.get_text() for label in ax.xaxis.get_minorticklabels()]
    # Count occurrences of '00:00'
    midnight_count = minor_labels.count('00:00')
    # For 3 days, we expect 3 midnight labels
    assert midnight_count == 3, f"Expected 3 '00:00' labels, got {midnight_count}"


@check_figures_equal(extensions=['png'])
def test_minor_ticklabels_consistency(fig_test, fig_ref):
    """Test that minor ticklabels are consistent with expected behavior."""
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.random.rand(len(t))

    # Reference: use older behavior where minor labels at major positions are shown
    ax_ref = fig_ref.subplots()
    ax_ref.plot(t, x)
    ax_ref.xaxis.set_major_locator(mdates.DayLocator())
    ax_ref.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))
    ax_ref.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax_ref.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    # Test: current behavior
    ax_test = fig_test.subplots()
    ax_test.plot(t, x)
    ax_test.xaxis.set_major_locator(mdates.DayLocator())
    ax_test.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))
    ax_test.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax_test.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))
