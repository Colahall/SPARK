import pytest
import scipy.signal as signal
import numpy as np
import spark

@pytest.mark.parametrize("filter_design", [
    dict(type='butter', order=4),
    dict(type='cheby1', order=6, rp=1),
    dict(type='ellip', order=5, rp=1, rs=40), # Test odd order
    dict(type='bessel', order=3)
])

def test_cascade_parallel_equivalence(filter_design):
    """
    Tests if the parallel SOS form is equivalent to the cascade form
    by comparing their impulse responses.
    """
    # Design a representative cascaded filter using SciPy
    fs = 48000
    fc = fs / 4  # A wide-enough bandwidth
    sos_cascade = signal.iirfilter(
        N=filter_design.pop('order'),
        Wn=fc,
        btype='lowpass',
        ftype=filter_design.pop('type'),
        fs=fs,
        output='sos',
        **filter_design
    )

    # Convert the cascade to its parallel equivalent
    sos_parallel = spark.eq.sos_cascade_to_parallel(sos_cascade)

    # Create an impulse signal to test with
    # The impulse response fully characterizes a linear time-invariant filter.
    n_samples = 48000
    impulse = signal.unit_impulse(n_samples)

    output_cascade = signal.sosfilt(sos_cascade, impulse)
    output_parallel = spark.eq.psosfilt(sos_parallel, impulse)

    np.testing.assert_allclose(output_cascade, output_parallel, rtol=1e-7, atol=1e-9)
