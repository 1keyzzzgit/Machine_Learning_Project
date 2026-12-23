"""Checks of the rules that keep the comparisons valid."""

import numpy as np
import pandas as pd
import pytest

from src.data import Recording, split_segments
from src.features import (
    FeatureSet,
    PipelineSettings,
    build_features,
    cut_windows,
    window_starts,
)
from src.model import build_model
from src.preprocessing import align_heart_rate, downsample, fill_gaps
from src.train import cross_validate
from src.utils import load_config

CONFIG = load_config("configs/config.yaml")
REFERENCE = PipelineSettings.from_config(CONFIG)
RATES = CONFIG["experiments"]["sampling_rates_hz"]


def make_recording(subject_id=1, activity_id=1, duration_s=20.0, seed=0) -> Recording:
    """Random signals; used only to exercise the code."""
    generator = np.random.default_rng(seed)
    n_samples = round(duration_s * 100)
    times = 7.0 + np.arange(n_samples) / 100
    return Recording(
        subject_id=subject_id,
        activity_id=activity_id,
        times=times,
        imu=generator.normal(activity_id, 1.0, (n_samples, 18)),
        heart_rate_times=times[::11],
        heart_rate=generator.normal(90, 1, len(times[::11])),
    )


def amplitude_at(signal, rate_hz, frequency_hz):
    spectrum = 2 * np.abs(np.fft.rfft(signal)) / len(signal)
    return spectrum[round(frequency_hz * len(signal) / rate_hz)]


def test_18_hz_sine_folds_to_2_hz_only_without_filter():
    time = np.arange(2000) / 100
    sine = np.sin(2 * np.pi * 18 * time)[:, None]
    naive = downsample(sine, 20, CONFIG["reference"]["anti_aliasing"] | {"enabled": False})
    filtered = downsample(sine, 20, CONFIG["reference"]["anti_aliasing"])
    assert amplitude_at(naive[:, 0], 20, 2) == pytest.approx(1, abs=0.01)
    assert amplitude_at(filtered[:, 0], 20, 2) < 0.01


@pytest.mark.parametrize("rate_hz", RATES)
def test_windows_cover_the_same_time_at_every_rate(rate_hz):
    n_samples = 2137
    times = np.arange(n_samples)[:: 100 // rate_hz, None] / 100
    starts = window_starts(n_samples, REFERENCE.window_s, REFERENCE.step_s)
    windows = cut_windows(times, starts, rate_hz, REFERENCE.window_s)[:, :, 0]
    assert len(starts) == 7
    assert windows.shape[1] / rate_hz == REFERENCE.window_s
    assert (windows[:, 0] >= starts - 1e-9).all()
    assert (windows[:, -1] < starts + REFERENCE.window_s).all()


@pytest.mark.parametrize("rate_hz", RATES)
def test_band_amplitude_does_not_depend_on_the_rate(rate_hz):
    recording = make_recording()
    sine = np.sin(2 * np.pi * 0.6 * recording.times)
    recording.imu[:] = 0
    recording.imu[:, 0] = sine
    features = build_features([recording], REFERENCE.with_changes(rate_hz=rate_hz)).X
    expected = pytest.approx(1 / np.sqrt(2), rel=0.05)
    assert features["hand_acc_rms_0.3_1hz"].iloc[2] == expected


def test_high_pass_removes_gravity_from_the_posture_features():
    recording = make_recording(duration_s=60)
    recording.imu[:, 0] = 9.81
    spec = {"type": "highpass", "cutoff_hz": 0.3, "order": 4, "zero_phase": True}
    features = build_features([recording], REFERENCE.with_changes(filter_spec=spec)).X
    assert np.abs(features["hand_acc_mean_x"]).max() < 0.01


def test_development_and_test_subjects_are_disjoint():
    assert not set(CONFIG["subjects"]["development"]) & set(CONFIG["subjects"]["test"])


def test_held_out_subject_is_never_used_for_training(monkeypatch):
    recordings = [make_recording(s, a, seed=10 * s + a) for s in (1, 2, 3) for a in (1, 2)]
    features = build_features(recordings, REFERENCE)
    features.X["subject_marker"] = features.subjects
    seen = []

    class Spy:
        def fit(self, X, y):
            self.train = set(X["subject_marker"])
            return self

        def predict(self, X):
            seen.append((self.train, set(X["subject_marker"])))
            return np.ones(len(X), dtype=int)

    monkeypatch.setattr("src.train.build_model", lambda *_: Spy())
    cross_validate([("reference", "spy", features, features)], {}, seed=0, n_jobs=1)
    assert len(seen) == 3
    assert all(not train & test for train, test in seen)


def test_segments_never_mix_activities_or_clock_jumps():
    activity = np.repeat([1, 0, 1, 2, 2], 100)
    timestamp = np.arange(500) / 100
    timestamp[400:] += 3
    frame = pd.DataFrame({"timestamp": timestamp, "activity_id": activity})
    segments = split_segments(frame, 1, max_time_step_s=0.015)
    assert [segment.activity_id for segment in segments] == [1, 1, 2, 2]
    assert all(segment.frame["activity_id"].nunique() == 1 for segment in segments)


def test_causal_heart_rate_ignores_future_measures():
    times = np.array([0.0, 1.0, 2.0])
    query = np.arange(0, 3, 0.01)
    before = align_heart_rate(times, np.array([60.0, 70.0, 80.0]), query, "last_known")
    after = align_heart_rate(times, np.array([60.0, 70.0, 999.0]), query, "last_known")
    np.testing.assert_array_equal(before[query < 1.99], after[query < 1.99])
    assert np.isnan(align_heart_rate(times, times, np.array([-0.5]), "last_known")).all()


def test_scaler_statistics_come_from_training_rows_only():
    recordings = [make_recording(s, a, seed=10 * s + a) for s in (1, 2) for a in (1, 2)]
    features = build_features(recordings, REFERENCE)
    is_train = features.subjects == 1
    train = FeatureSet(features.X[is_train], features.windows[is_train])
    model = build_model("lda", {"shrinkage": None}, seed=0).fit(train.X, train.y)
    np.testing.assert_allclose(model[0].mean_, train.X.mean().to_numpy())
    assert not np.allclose(model[0].mean_, features.X.mean().to_numpy())


@pytest.mark.parametrize("method", ["last_value", "linear", "pchip", "spline"])
def test_only_short_gaps_are_filled(method):
    signal = np.linspace(0, 10, 1000)[:, None]
    signal[100:150] = np.nan
    signal[400:600] = np.nan
    filled = fill_gaps(signal, method, max_gap_s=1.0)
    assert not np.isnan(filled[100:150]).any()
    assert np.isnan(filled[400:600]).all()
