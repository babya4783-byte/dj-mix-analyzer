#!/usr/bin/env python3
"""
Rekordbox / Traktor Pro DJ Mix Analyzer v28.0 LIBRARY REFERENCES
- Removed Genre Descriptions from Graph Reports and Logs
- Local metrical-family tempo decoding + persistent tempo-state transitions
- Direct pulse and 2x/4x repetition evidence + Tempo Detail CSV
- Local 140/144/152-style tempo zones + transition ramps; short false excursions are bridged
- Multi-Feature Track Transition Confidence + Phrase/Bar Estimation
- Local Camelot Key Journey + Bass Swap/EQ + Build/Break/Drop Structure

설치 예 (Miniconda):
  conda create -n djmix python=3.11 tk -y
  conda activate djmix
  python -m pip install "librosa==0.11.0" numpy scipy matplotlib
  python analyze.py
기존 ffmpeg 기반 오디오 로딩에는 ffmpeg 실행 파일도 필요합니다.

BPM 해석:
  1/2/4배 반복 성분과 직접 자기상관으로 지역 BPM 후보를 평가합니다.
  기본 허용 범위는 70~200이며 특정 믹스의 120 하한을 공통 적용하지 않습니다.
  시작 BPM 힌트는 선택 사항이고 처음 90초에만 점차 약해지는 가중치로 작동합니다.
  힌트는 측정값이나 정답이 아니며 일괄 분석 시 선택한 모든 파일에 적용됩니다.
  raw_periodicity_bpm은 기존 50~250 탐색의 진단용 값으로 최종 BPM과 다를 수 있습니다.
  measured_bpm이 비어 있으면 측정되지 않은 구간입니다. local_mix_bpm은 유지값도 포함합니다.
  observed는 주기성 후보의 지지를 뜻하며 개별 4분음표 시각을 검증했다는 뜻은 아닙니다.
  confidence는 후보 분리도 휴리스틱이며 정확도 확률이 아닙니다.
  짧은 돌출 보정과 중앙값 필터가 있으므로 초단위 변화나 무박 구간은 확정하지 않습니다.

"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import threading
import subprocess
import tempfile
import gc
import warnings
import csv
import copy
import json
from library_ui import LibraryMixin
from dj_library import reference_rows, mapped_beats, export_csv

# Numba must not try to create cache files inside the Python installation.
# Keep JIT writes outside Python installation and bundled package directories.
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(tempfile.gettempdir(), 'djmix-analyzer-numba'))
os.makedirs(os.environ['NUMBA_CACHE_DIR'], exist_ok=True)

import numpy as np
import scipy.signal
import scipy.ndimage
import librosa
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

plt.style.use("dark_background")
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 유틸리티: 시간 / 키
# ---------------------------------------------------------------------------

def format_time(seconds):
    m, s = divmod(int(max(0, seconds)), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def get_camelot_key(chroma_sum, is_minor=True):
    pitches = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    pitch_idx = int(np.argmax(chroma_sum))
    pitch_name = pitches[pitch_idx]
    camelot_minor = {
        "G#": "1A", "D#": "2A", "A#": "3A", "F": "4A", "C": "5A", "G": "6A",
        "D": "7A", "A": "8A", "E": "9A", "B": "10A", "F#": "11A", "C#": "12A",
    }
    camelot_major = {
        "B": "1B", "F#": "2B", "C#": "3B", "G#": "4B", "D#": "5B", "A#": "6B",
        "F": "7B", "C": "8B", "G": "9B", "D": "10B", "A": "11B", "E": "12B",
    }
    code = camelot_minor.get(pitch_name, "8A") if is_minor else camelot_major.get(pitch_name, "8B")
    return f"{code} ({pitch_name} {'m' if is_minor else 'Maj'})"


# ---------------------------------------------------------------------------
# 비테르비(Viterbi) DP 경로 최적화 & 소수점 서브빈 보간 BPM 엔진
# ---------------------------------------------------------------------------

def parabolic_interpolation(col, freqs, idx):
    if idx <= 0 or idx >= len(col) - 1:
        return freqs[idx]
    y0, y1, y2 = col[idx - 1], col[idx], col[idx + 1]
    denom = (y0 - 2 * y1 + y2)
    if abs(denom) < 1e-6:
        return freqs[idx]
    delta = 0.5 * (y0 - y2) / denom
    step = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    return freqs[idx] + delta * step


def _interp_bpm_curve(bpm_axis, values, target_bpms):
    """BPM 축 위의 값을 안전하게 선형 보간한다."""
    bpm_axis = np.asarray(bpm_axis, dtype=float)
    values = np.asarray(values, dtype=float)
    target_bpms = np.asarray(target_bpms, dtype=float)
    valid = np.isfinite(bpm_axis) & np.isfinite(values)
    if np.sum(valid) < 2:
        return np.zeros_like(target_bpms, dtype=float)
    x = bpm_axis[valid]
    y = values[valid]
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    return np.interp(target_bpms, x, y, left=0.0, right=0.0)


def _window_periodicity_scores(env, sr, hop_length, start, end, bpm_grid):
    """
    한 구간의 onset envelope에서 BPM별 주기성 점수를 계산한다.

    FFT 주기성 + autocorrelation을 같이 사용한다.
    FFT는 빠른 subdivision(예: 170 BPM)을, autocorrelation은 kick/snare pulse를
    서로 보완해서 잡도록 구성했다.
    """
    seg = np.asarray(env[start:end], dtype=float)
    if seg.size < 16 or np.max(np.abs(seg)) < 1e-10:
        return np.zeros(len(bpm_grid), dtype=float)

    seg = seg - np.mean(seg)
    seg *= np.hanning(len(seg))
    frame_rate = float(sr) / float(hop_length)

    # 충분한 zero-padding으로 BPM 축의 소수점 후보 비교를 부드럽게 만든다.
    n_fft = 1
    target = max(512, len(seg) * 8)
    while n_fft < target:
        n_fft <<= 1

    spec = np.abs(np.fft.rfft(seg, n=n_fft)) ** 2
    bpm_axis = np.fft.rfftfreq(n_fft, d=1.0 / frame_rate) * 60.0
    fft_score = _interp_bpm_curve(bpm_axis, spec, bpm_grid)
    if np.max(fft_score) > 0:
        fft_score = fft_score / (np.max(fft_score) + 1e-12)

    # Autocorrelation은 lag -> BPM으로 변환해서 보간한다.
    ac = scipy.signal.fftconvolve(seg, seg[::-1], mode="full")[len(seg) - 1:]
    if ac.size:
        ac = ac / (abs(ac[0]) + 1e-12)
    ac = np.clip(ac, 0.0, None)
    lag = (60.0 * frame_rate) / np.maximum(bpm_grid, 1e-6)
    ac_score = np.interp(lag, np.arange(len(ac), dtype=float), ac, left=0.0, right=0.0)
    if np.max(ac_score) > 0:
        ac_score = ac_score / (np.max(ac_score) + 1e-12)

    return 0.58 * fft_score + 0.42 * ac_score


def _maxplus_l1_transition(prev_scores, bpm_step, cost_per_bpm=0.032, cap=2.20):
    """
    max_i(prev[i] - min(cost*|BPM_i-BPM_j|, cap))를 O(N)에 계산한다.
    기존 O(N^2) 전이보다 촘촘한 0.25초 분석에서도 훨씬 가볍다.
    """
    n = len(prev_scores)
    step_cost = float(bpm_step) * float(cost_per_bpm)

    left = np.empty(n, dtype=float)
    left_src = np.empty(n, dtype=int)
    left[0] = prev_scores[0]
    left_src[0] = 0
    for j in range(1, n):
        carry = left[j - 1] - step_cost
        if prev_scores[j] >= carry:
            left[j] = prev_scores[j]
            left_src[j] = j
        else:
            left[j] = carry
            left_src[j] = left_src[j - 1]

    right = np.empty(n, dtype=float)
    right_src = np.empty(n, dtype=int)
    right[-1] = prev_scores[-1]
    right_src[-1] = n - 1
    for j in range(n - 2, -1, -1):
        carry = right[j + 1] - step_cost
        if prev_scores[j] >= carry:
            right[j] = prev_scores[j]
            right_src[j] = j
        else:
            right[j] = carry
            right_src[j] = right_src[j + 1]

    best = np.where(left >= right, left, right)
    src = np.where(left >= right, left_src, right_src)

    # 아주 먼 BPM으로 점프할 때의 패널티는 cap 이상 커지지 않게 한다.
    gsrc = int(np.argmax(prev_scores))
    gscore = float(prev_scores[gsrc]) - float(cap)
    use_global = gscore > best
    best[use_global] = gscore
    src[use_global] = gsrc
    return best, src


def _build_tempo_segments(times, confirmed, confidence, octave_rescued, hop_sec,
                          rhythmic_activity=None, jump_thr=6.0, total_duration=None):
    """DJ MIX에서 의미 있는 'tempo zone'만 만든다.

    작은 BPM 흔들림, build-up/intro의 짧은 오판정을 구간으로 만들지 않고,
    최소 수 초 이상 유지되는 실제 tempo 이동만 분리한다.
    """
    times = np.asarray(times, dtype=float)
    confirmed = np.asarray(confirmed, dtype=float)
    confidence = np.asarray(confidence, dtype=float)
    octave_rescued = np.asarray(octave_rescued, dtype=bool)
    activity = np.ones_like(confirmed) if rhythmic_activity is None else np.asarray(rhythmic_activity, dtype=float)
    T = len(confirmed)
    if T == 0:
        return []

    # 약 9초 폭으로 tempo zone의 중심값을 본다.
    smooth_size = max(3, int(round(9.0 / max(hop_sec, 1e-3))))
    if smooth_size % 2 == 0:
        smooth_size += 1
    stable = scipy.ndimage.median_filter(confirmed, size=smooth_size, mode="nearest")

    # 새 BPM이 최소 약 10초 유지될 때만 zone change로 인정한다.
    sustain = max(3, int(round(10.0 / max(hop_sec, 1e-3))))
    bounds = [0]
    anchor = float(np.median(stable[:min(T, sustain)]))
    i = sustain
    while i < T:
        look = stable[i:min(T, i + sustain)]
        if len(look) < sustain:
            break
        local = float(np.median(look))
        act_local = float(np.mean(activity[i:min(T, i + sustain)])) if activity.size else 1.0
        conf_local = float(np.mean(confidence[i:min(T, i + sustain)])) if confidence.size else 1.0
        rescue_local = bool(np.mean(octave_rescued[i:min(T, i + sustain)]) >= 0.25) if octave_rescued.size else False
        octave_jump = (
            abs(local - 2.0 * anchor) <= 6.0
            or abs(anchor - 2.0 * local) <= 6.0
        )

        # 일반 tempo 이동은 충분한 rhythmic evidence가 있을 때만 분리.
        evidence_ok = ((act_local >= 0.20 and conf_local >= 0.12) or (act_local >= 0.50 and conf_local >= 0.07))
        if (abs(local - anchor) >= jump_thr and evidence_ok) or (octave_jump and (evidence_ok or rescue_local)):
            b = max(bounds[-1] + 1, i)
            bounds.append(b)
            anchor = local
            i += sustain
        else:
            anchor = 0.96 * anchor + 0.04 * local
            i += 1
    bounds.append(T)

    # 24초 미만의 작은 zone은 주변과 합친다. Mix-set의 큰 흐름만 남긴다.
    min_seg_points = max(3, int(round(24.0 / max(hop_sec, 1e-3))))
    changed = True
    while changed and len(bounds) > 2:
        changed = False
        for k in range(1, len(bounds) - 1):
            a, b, c = bounds[k - 1], bounds[k], bounds[k + 1]
            if (b - a) >= min_seg_points:
                continue
            med_a = float(np.median(stable[a:b])) if b > a else float(stable[a])
            med_b = float(np.median(stable[b:c])) if c > b else float(stable[min(b, T - 1)])
            # Mix-Focus에서는 10초 미만의 독립 tempo zone 자체를 만들지 않는다.
            # 급격한 실제 BPM 전환은 이후의 긴 안정 구간 경계로 표현한다.
            bounds.pop(k)
            changed = True
            break

    segments = []
    prev_med = None
    for a, b in zip(bounds[:-1], bounds[1:]):
        vals = stable[a:b]
        if vals.size == 0:
            continue
        med = float(np.median(vals))
        st = 0.0 if a == 0 else float(times[a])
        et = float(total_duration) if (b == T and total_duration is not None) else float(times[b - 1] + hop_sec)
        conf = float(np.mean(confidence[a:b])) if confidence.size else 0.0
        rescue_ratio = float(np.mean(octave_rescued[a:b])) if octave_rescued.size else 0.0
        act = float(np.mean(activity[a:b])) if activity.size else 1.0

        if prev_med is None:
            kind, delta, jfrom = "start", None, None
        else:
            delta = med - prev_med
            jfrom = prev_med
            if abs(med - 2.0 * prev_med) <= 6.0 or abs(prev_med - 2.0 * med) <= 6.0:
                kind = "octave"
            elif abs(delta) >= 20.0:
                kind = "cut"
            elif abs(delta) >= jump_thr:
                kind = "shift"
            else:
                kind = "ride"

        segments.append({
            "start": st, "end": et, "bpm": med,
            "bpm_min": float(np.percentile(vals, 15)),
            "bpm_max": float(np.percentile(vals, 85)),
            "conf": conf, "rhythm_activity": act,
            "octave_rescue_ratio": rescue_ratio,
            "jump_from": jfrom, "jump_delta": delta,
            "jump_kind": kind, "duration": et - st,
        })
        prev_med = med

    # 서로 거의 같은 인접 zone은 마지막으로 한 번 더 합친다.
    merged = []
    for seg in segments:
        if merged and abs(seg["bpm"] - merged[-1]["bpm"]) < 3.0 and seg["jump_kind"] != "octave":
            prev = merged[-1]
            total = max(1e-9, prev["duration"] + seg["duration"])
            prev["bpm"] = (prev["bpm"] * prev["duration"] + seg["bpm"] * seg["duration"]) / total
            prev["end"] = seg["end"]
            prev["duration"] = prev["end"] - prev["start"]
            prev["bpm_min"] = min(prev["bpm_min"], seg["bpm_min"])
            prev["bpm_max"] = max(prev["bpm_max"], seg["bpm_max"])
            prev["conf"] = (prev["conf"] + seg["conf"]) * 0.5
            prev["rhythm_activity"] = (prev.get("rhythm_activity", 1.0) + seg.get("rhythm_activity", 1.0)) * 0.5
            prev["octave_rescue_ratio"] = max(prev["octave_rescue_ratio"], seg["octave_rescue_ratio"])
        else:
            merged.append(dict(seg))

    # merge 후 jump metadata 재계산
    prev_bpm = None
    for seg in merged:
        if prev_bpm is None:
            seg["jump_from"], seg["jump_delta"], seg["jump_kind"] = None, None, "start"
        else:
            delta = seg["bpm"] - prev_bpm
            seg["jump_from"], seg["jump_delta"] = prev_bpm, delta
            if abs(seg["bpm"] - 2.0 * prev_bpm) <= 6.0 or abs(prev_bpm - 2.0 * seg["bpm"]) <= 6.0:
                seg["jump_kind"] = "octave"
            elif abs(delta) >= 20.0:
                seg["jump_kind"] = "cut"
            elif abs(delta) >= jump_thr:
                seg["jump_kind"] = "shift"
            else:
                seg["jump_kind"] = "ride"
        prev_bpm = seg["bpm"]
    return merged


# Mix-focused tempo tracking settings.
# RAW range is intentionally wide so the analyzer can see aliases such as
# 70/140/210 or 75/150/225.  The final DJ-mix BPM is decoded on the canonical
# range below instead of displaying the strongest subdivision as the BPM.
TEMPO_MIN_BPM = 50.0
TEMPO_MAX_BPM = 250.0
MIX_CANONICAL_MIN_BPM = 70.0
MIX_CANONICAL_MAX_BPM = 200.0
# General default; per-file known bounds can be entered in the UI.
# Rejected candidates remain unknown; bounds never clamp the output.
MIX_ACCEPT_MIN_BPM = 70.0
MIX_ACCEPT_MAX_BPM = 200.0
TEMPO_REFERENCE_BPM = None  # Optional soft hint for the opening tempo.


def _quarter_envelopes(y, sr, hop_length):
    """Positive spectral flux for full-band and low-band rhythm evidence."""
    n_fft = 2048
    freq = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    band = (freq >= 35) & (freq <= min(220, sr * .45))
    padded = np.pad(y, (n_fft // 2, n_fft // 2))
    count = 1 + len(y) // hop_length
    full, low = np.zeros(count), np.zeros(count)
    previous = None
    for a in range(0, count, 2048):
        b = min(count, a + 2048)
        chunk = padded[a * hop_length:(b - 1) * hop_length + n_fft]
        logged = np.log1p(10 * np.abs(librosa.stft(
            chunk, n_fft=n_fft, hop_length=hop_length, center=False)))
        lead = logged[:, :1] if previous is None else previous
        flux = np.maximum(np.diff(logged, axis=1, prepend=lead), 0)
        previous = logged[:, -1:].copy()
        full[a:b] = np.mean(flux, axis=0)
        low[a:b] = np.mean(flux[band], axis=0)
    del padded
    for env in (full, low):
        scale = np.percentile(env, 99)
        if scale > 1e-10:
            env /= scale
        np.clip(env, 0, 3, out=env)
    return low, full


def _pulse_grid_scores(env, sr, hop_length, start, end, bpm_grid):
    """Quarter-pulse hypotheses: direct autocorrelation and 1/2/4 harmonics.

    Analyze modulation frequencies beyond the displayed BPM range. In particular
    110.5 BPM can be expressed predominantly at 221 and 442 BPM. Do not convert
    a 221 peak into 147.5 merely because 3:2 aliases were given a large weight.
    This is periodicity evidence, not proof of the musical metrical level.
    """
    seg = np.asarray(env[start:end], dtype=float)
    if len(seg) < 16 or np.max(np.abs(seg)) < 1e-10:
        return np.zeros(len(bpm_grid))
    seg = (seg - np.mean(seg)) * np.hanning(len(seg))
    n_fft = 1
    while n_fft < len(seg)*8:
        n_fft <<= 1
    power = np.abs(np.fft.rfft(seg, n=n_fft))**2
    axis = np.fft.rfftfreq(n_fft, hop_length/float(sr))*60.0
    power /= max(float(np.max(power)), 1e-12)
    ac = scipy.signal.fftconvolve(seg, seg[::-1], mode="full")[len(seg)-1:]
    ac /= max(float(ac[0]), 1e-12)
    lag = 60.0*sr/hop_length/bpm_grid
    direct_ac = np.maximum(0, np.interp(lag, np.arange(len(ac)), ac, left=0, right=0))
    def harmonic(k):
        return np.interp(k*bpm_grid, axis, power, left=0, right=0)
    return .35*direct_ac + .35*harmonic(1) + .55*harmonic(2) + .40*harmonic(4)


def _bridge_short_tempo_excursions(times, bpm, max_excursion_sec=28.0,
                                    min_deviation=11.0, context_sec=18.0):
    """Bridge short BPM valleys/peaks surrounded by a stable DJ tempo.

    This is deliberately offline/look-ahead logic.  A 10-20 second breakdown
    that briefly suggests 115 BPM inside a 152 BPM track should not become a
    new tempo zone.  Genuine tempo changes that persist are left untouched.
    """
    times = np.asarray(times, dtype=float)
    x = np.asarray(bpm, dtype=float).copy()
    if len(x) < 5:
        return x
    hop = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    ctx = max(2, int(round(context_sec / max(hop, 1e-6))))
    max_run = max(2, int(round(max_excursion_sec / max(hop, 1e-6))))

    # Compare against robust left/right context, not only a centered median.
    i = 1
    while i < len(x) - 1:
        left = x[max(0, i - ctx):i]
        if len(left) < 2:
            i += 1
            continue
        left_med = float(np.median(left))
        if abs(x[i] - left_med) < min_deviation:
            i += 1
            continue

        direction = np.sign(x[i] - left_med)
        j = i
        while j + 1 < len(x) and (j - i + 1) <= max_run:
            if direction * (x[j] - left_med) < min_deviation * 0.55:
                break
            j += 1

        if (j - i) <= max_run and j < len(x) - 2:
            right = x[j:min(len(x), j + ctx)]
            if len(right) >= 2:
                right_med = float(np.median(right))
                # If both sides are close, bridge directly.  If the right side
                # is a new higher tempo, also bridge a short downward valley
                # before that transition.
                sides_close = abs(right_med - left_med) <= 7.0
                valley_before_rise = direction < 0 and right_med >= left_med - 3.0
                peak_before_return = direction > 0 and right_med <= left_med + 7.0
                if sides_close or valley_before_rise or peak_before_return:
                    n = max(1, j - i)
                    if abs(right_med - left_med) <= 7.0:
                        fill = np.linspace(left_med, right_med, n, endpoint=False)
                    else:
                        fill = np.full(n, left_med)
                    x[i:j] = fill
                    i = j
                    continue
        i += 1

    # Remove only frame-level grit.  Major transitions survive this filter.
    smooth_pts = max(3, int(round(5.0 / max(hop, 1e-6))))
    if smooth_pts % 2 == 0:
        smooth_pts += 1
    return scipy.ndimage.median_filter(x, size=smooth_pts, mode="nearest")


def _tempo_zone_curve(times, segments, fallback):
    """Render coarse DJ tempo zones back onto the analysis time grid."""
    times = np.asarray(times, dtype=float)
    out = np.asarray(fallback, dtype=float).copy()
    if not segments:
        return out
    for seg in segments:
        mask = (times >= seg["start"]) & (times < seg["end"])
        out[mask] = float(seg["bpm"])
    out[times >= segments[-1]["start"]] = np.where(
        times[times >= segments[-1]["start"]] <= segments[-1]["end"],
        float(segments[-1]["bpm"]),
        out[times >= segments[-1]["start"]])
    return out


def _local_candidate_confidence(family_obs, mix_grid, proposed):
    """Local candidate separation, independent of the full-set path."""
    family_obs = np.asarray(family_obs, dtype=float)
    mix_grid = np.asarray(mix_grid, dtype=float)
    proposed = np.asarray(proposed, dtype=float)
    out = np.zeros(len(proposed), dtype=float)
    for i, bpm in enumerate(proposed):
        j = int(np.argmin(np.abs(mix_grid - bpm)))
        row = family_obs[i]
        best = float(row[j])
        far = np.abs(mix_grid - bpm) >= 4.0
        second = float(np.max(row[far])) if np.any(far) else 0.0
        margin = (best - second) / (abs(best) + 1e-9)
        out[i] = float(np.clip(margin / 0.30, 0.0, 1.0))
    return out


def _clean_local_tempo_curve(times, proposed, activity, confidence,
                             weak_activity=.10, weak_conf=.035):
    """Keep local BPM changes, while holding through beat-poor passages.

    Unlike the old whole-set Viterbi path, this function does not allow a
    later dominant tempo to pull earlier tracks toward the set median.
    """
    times = np.asarray(times, dtype=float)
    x = np.asarray(proposed, dtype=float).copy()
    activity = np.asarray(activity, dtype=float)
    confidence = np.asarray(confidence, dtype=float)
    if len(x) < 3:
        return x

    good = (activity >= weak_activity) & (confidence >= weak_conf)
    idx = np.flatnonzero(good)
    if len(idx):
        first = int(idx[0])
        x[:first] = x[first]
        last = float(x[first])
        for i in range(first, len(x)):
            if good[i]:
                last = float(x[i])
            else:
                x[i] = last

    hop = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    med1 = max(3, int(round(13.0 / max(hop, 1e-6))))
    if med1 % 2 == 0:
        med1 += 1
    x = scipy.ndimage.median_filter(x, size=med1, mode="nearest")

    # Short false valleys/peaks caused by breakdowns or subdivisions are
    # bridged, but persistent track-to-track changes survive.
    x = _bridge_short_tempo_excursions(
        times, x, max_excursion_sec=40.0, min_deviation=8.0, context_sec=30.0)

    med2 = max(3, int(round(9.0 / max(hop, 1e-6))))
    if med2 % 2 == 0:
        med2 += 1
    return scipy.ndimage.median_filter(x, size=med2, mode="nearest")


def _build_local_tempo_zones(times, curve, activity, confidence, total_duration,
                             jump_thr=3.0, lookahead_sec=30.0,
                             min_support_ratio=.20, max_mad=2.2):
    """Detect persistent local tempo states instead of one set-wide average.

    A new BPM must remain stable in a forward window.  This preserves genuine
    140 -> 144 -> 152 track progression while rejecting short 164/133/114
    excursions seen in the reference mixtape.
    """
    times = np.asarray(times, dtype=float)
    curve = np.asarray(curve, dtype=float)
    activity = np.asarray(activity, dtype=float)
    confidence = np.asarray(confidence, dtype=float)
    if len(curve) == 0:
        return [], []

    hop = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    look = max(8, int(round(lookahead_sec / max(hop, 1e-6))))
    seed = min(len(curve), max(look, int(round(60.0 / max(hop, 1e-6)))))
    anchor = float(np.median(curve[:seed]))
    bounds = [0]
    i = max(3, int(round(15.0 / max(hop, 1e-6))))

    while i + look < len(curve):
        vals = curve[i:i + look]
        local = float(np.median(vals))
        mad = float(np.median(np.abs(vals - local)))
        support = float(np.mean(
            (activity[i:i + look] >= .10) & (confidence[i:i + look] >= .035)))
        if abs(local - anchor) >= jump_thr and mad <= max_mad and support >= min_support_ratio:
            bounds.append(i)
            anchor = local
            i += look
        else:
            i += 1
    bounds.append(len(curve))

    raw = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        st = 0.0 if a == 0 else float(times[a])
        et = float(total_duration) if b == len(curve) else float(times[b])
        vals = curve[a:b]
        raw.append({
            "start": st, "end": et, "duration": et - st,
            "bpm": float(np.median(vals)),
            "bpm_min": float(np.percentile(vals, 15)),
            "bpm_max": float(np.percentile(vals, 85)),
            "conf": float(np.mean(confidence[a:b])) if b > a else 0.0,
            "rhythm_activity": float(np.mean(activity[a:b])) if b > a else 0.0,
            "octave_rescue_ratio": 0.0,
        })

    # A short intermediate state between two longer monotonic states is a
    # tempo transition/ramp, not a standalone track BPM zone.
    transitions = []
    keep = [True] * len(raw)
    for k in range(1, len(raw) - 1):
        prev, cur, nxt = raw[k - 1], raw[k], raw[k + 1]
        if cur["duration"] > 60.0:
            continue
        lo, hi = sorted((prev["bpm"], nxt["bpm"]))
        between = lo < cur["bpm"] < hi
        overall = abs(nxt["bpm"] - prev["bpm"])
        if between and overall >= jump_thr:
            keep[k] = False
            transitions.append({
                "start": cur["start"], "end": cur["end"],
                "time": 0.5 * (cur["start"] + cur["end"]),
                "from_bpm": float(prev["bpm"]), "to_bpm": float(nxt["bpm"]),
                "duration": float(cur["duration"]), "kind": "ramp",
                "confidence": float(min(prev.get("conf", 0.0), nxt.get("conf", 0.0))),
            })

    major = [dict(z) for k, z in enumerate(raw) if keep[k]]
    # If a removed ramp leaves a gap, divide that ramp at its midpoint between
    # the adjacent stable zones.  The local curve still shows the real ramp.
    for tr in transitions:
        mid = tr["time"]
        left = max((z for z in major if z["end"] <= tr["end"] and z["bpm"] == tr["from_bpm"]),
                   key=lambda z: z["end"], default=None)
        right = min((z for z in major if z["start"] >= tr["start"] and z["bpm"] == tr["to_bpm"]),
                    key=lambda z: z["start"], default=None)
        if left is not None:
            left["end"] = mid
            left["duration"] = left["end"] - left["start"]
        if right is not None:
            right["start"] = mid
            right["duration"] = right["end"] - right["start"]

    # Add direct stable-zone transitions not already represented as ramps.
    transitions_sorted = list(transitions)
    for a, b in zip(major[:-1], major[1:]):
        if abs(b["bpm"] - a["bpm"]) < jump_thr:
            continue
        boundary = 0.5 * (a["end"] + b["start"])
        if any(abs(tr["time"] - boundary) <= 45.0 for tr in transitions_sorted):
            continue
        transitions_sorted.append({
            "start": boundary, "end": boundary, "time": boundary,
            "from_bpm": float(a["bpm"]), "to_bpm": float(b["bpm"]),
            "duration": 0.0, "kind": "step",
            "confidence": float(min(a.get("conf", 0.0), b.get("conf", 0.0))),
        })
    transitions_sorted.sort(key=lambda z: z["time"])

    # Jump metadata for compatibility/reporting.
    prev_bpm = None
    for z in major:
        if prev_bpm is None:
            z["jump_from"], z["jump_delta"], z["jump_kind"] = None, None, "start"
        else:
            d = float(z["bpm"] - prev_bpm)
            z["jump_from"], z["jump_delta"] = float(prev_bpm), d
            z["jump_kind"] = "cut" if abs(d) >= 18.0 else ("shift" if abs(d) >= jump_thr else "ride")
        prev_bpm = z["bpm"]
    return major, transitions_sorted


def _zone_curve_from_major(times, segments, fallback):
    """Stable-zone reference curve, separate from the local transition curve."""
    out = np.asarray(fallback, dtype=float).copy()
    times = np.asarray(times, dtype=float)
    for z in segments:
        m = (times >= z["start"]) & (times <= z["end"])
        out[m] = float(z["bpm"])
    return out


def analyze_variable_bpm_viterbi(y, sr, hop_length=256, window_sec=10.0,
                                  hop_sec=1.0, min_bpm=50.0, max_bpm=250.0,
                                  bpm_step=.5, prefer_fast_bpm=False,
                                  fast_bpm_threshold=145.0, reference_bpm=None,
                                  accept_min_bpm=None, accept_max_bpm=None):
    """Local DJ-mix tempo tracking with multiscale pulse evidence.

    The full set is no longer decoded by one global Viterbi path.  Each local
    window proposes a pulse from direct and 2x/4x repetition evidence; persistent local states become
    stable tempo zones.  This prevents the dominant 152-BPM middle section of
    a long mix from flattening genuine 140/144-BPM opening tracks.
    """
    y = np.asarray(y)
    if y.ndim != 1 or y.size < 2048 or not np.all(np.isfinite(y)):
        raise ValueError("BPM 분석에는 유효한 모노 오디오가 필요합니다.")
    if not (sr >= 1000 and hop_length > 0 and window_sec > 0 and hop_sec > 0
            and 0 < min_bpm < max_bpm and bpm_step > 0):
        raise ValueError("샘플레이트, 분석 간격, BPM 범위를 확인하세요.")

    accept_min_bpm = MIX_ACCEPT_MIN_BPM if accept_min_bpm is None else float(accept_min_bpm)
    accept_max_bpm = MIX_ACCEPT_MAX_BPM if accept_max_bpm is None else float(accept_max_bpm)
    if not (min_bpm <= accept_min_bpm < accept_max_bpm <= max_bpm):
        raise ValueError(f"허용 BPM 범위는 후보 탐색 범위 {min_bpm:g}-{max_bpm:g} 안에 있어야 합니다.")
    mix_min = max(float(min_bpm), min(MIX_CANONICAL_MIN_BPM, accept_min_bpm))
    mix_max = min(float(max_bpm), max(MIX_CANONICAL_MAX_BPM, accept_max_bpm))

    if reference_bpm is not None:
        reference_bpm = float(reference_bpm)
        if not (accept_min_bpm <= reference_bpm <= accept_max_bpm):
            raise ValueError("시작 BPM 힌트는 허용 범위 안의 숫자로 입력하세요.")
    low, full = _quarter_envelopes(y, sr, hop_length)
    if max(np.max(low), np.max(full)) < 1e-8:
        raise ValueError("리듬 근거가 없어 BPM을 측정할 수 없습니다.")

    fps = float(sr) / float(hop_length)
    duration = len(y) / float(sr)
    times = np.arange(0.0, duration, hop_sec, dtype=float)
    raw_grid = np.arange(min_bpm, max_bpm + bpm_step * .1, bpm_step, dtype=float)
    mix_grid = np.arange(mix_min, mix_max + bpm_step * .1, bpm_step, dtype=float)

    family_rows, raw_proposed, family_proposed, strengths, alias_corrected = [], [], [], [], []
    center_strengths = []
    for t in times:
        a = max(0, int((t - window_sec / 2.0) * fps))
        b = min(len(full), int((t + window_sec / 2.0) * fps))
        if b - a < 16:
            b = min(len(full), a + 16)
        ls = _window_periodicity_scores(low, sr, hop_length, a, b, raw_grid)
        fs = _window_periodicity_scores(full, sr, hop_length, a, b, raw_grid)
        le = float(np.mean(low[a:b])) if b > a else 0.0
        fe = float(np.mean(full[a:b])) if b > a else 0.0
        low_weight = .85 if le >= .035 else .20
        base = low_weight * ls + (1.0 - low_weight) * fs
        # Balanced bands avoid treating a modulating bass tone as the only clock.
        family = (.45*_pulse_grid_scores(low, sr, hop_length, a, b, mix_grid)
                  + .55*_pulse_grid_scores(full, sr, hop_length, a, b, mix_grid))
        # Optional opening-only soft prior. Multiplication cannot fabricate a
        # score in silence; the prior expires after 90 seconds and never sets BPM.
        if reference_bpm is not None and t < 90:
            near = np.exp(-.5*((mix_grid-reference_bpm)/4.0)**2)
            family *= 1.0 + .8*(1.0-t/90.0)*near
        family_n = family / max(float(np.max(family)), 1e-12) * 4.0
        family_rows.append(family_n)
        rp = float(raw_grid[int(np.argmax(base))])
        fp = float(mix_grid[int(np.argmax(family))])
        raw_proposed.append(rp)
        family_proposed.append(fp)
        strengths.append(max(le, .40 * fe))
        ca, cb = max(0, int((t-1)*fps)), min(len(full), int((t+1)*fps))
        center_strengths.append(max(float(np.mean(low[ca:cb])),
                                    .40*float(np.mean(full[ca:cb]))))
        alias_corrected.append(abs(rp - fp) >= 9.0)

    family_obs = np.asarray(family_rows, dtype=np.float32)
    raw_proposed = np.asarray(raw_proposed, dtype=float)
    proposed = np.asarray(family_proposed, dtype=float)
    strengths = np.asarray(strengths, dtype=float)
    alias_corrected = np.asarray(alias_corrected, dtype=bool)

    s20 = float(np.percentile(strengths, 20))
    s85 = float(np.percentile(strengths, 85))
    # Do not subtract the set's quietest percentile: a clear slower opening
    # track must not become "beatless" just because later tracks are louder.
    activity = np.clip(np.minimum(strengths, center_strengths) / max(s85, .12), 0.0, 1.0)

    # Local confidence is calculated BEFORE any whole-set continuity decision.
    local_confidence = _local_candidate_confidence(family_obs, mix_grid, proposed)
    accepted_range = ((proposed >= accept_min_bpm) &
                      (proposed <= accept_max_bpm))
    supported_candidate = ((activity >= .12) & (local_confidence >= .06)
                           & accepted_range & (times >= window_sec/2)
                           & (times <= duration-window_sec/2))
    if not np.any(supported_candidate):
        raise ValueError("허용 BPM 범위에서 신뢰할 후보가 없습니다. BPM 범위와 음원을 확인하세요.")
    clean_confidence = np.where(supported_candidate, local_confidence, 0.0)
    local_curve = _clean_local_tempo_curve(times, proposed, activity, clean_confidence)
    # Flag large isolated excursions relative to both surrounding sides.
    # This is an uncertainty test, not evidence that a true brief pitch move is impossible.
    width = max(3, int(round(41.0/hop_sec)))
    if width % 2 == 0:
        width += 1
    context_curve = scipy.ndimage.median_filter(local_curve, size=width, mode="reflect")
    transient = np.abs(local_curve-context_curve) > 8.0
    local_curve[transient] = context_curve[transient]
    # A held/interpolated value cannot inherit the original candidate's support.
    observed = supported_candidate & ~transient & (np.abs(local_curve-proposed) <= 3.0)
    clean_confidence = np.where(observed, local_confidence, 0.0)

    segments, tempo_transitions = _build_local_tempo_zones(
        times, local_curve, activity, clean_confidence, duration,
        jump_thr=3.0, lookahead_sec=30.0)
    zone_curve = _zone_curve_from_major(times, segments, local_curve)

    measured = np.where(observed, local_curve, np.nan)
    status = np.where(observed, "observed", "predicted")

    values = measured[observed]
    if not len(values):
        raise ValueError("보정 후 검증 가능한 템포 구간이 없습니다.")
    min_out, max_out = float(np.min(values)), float(np.max(values))
    median_out = float(np.median(values))
    first = int(np.flatnonzero(observed)[0])
    status = status.astype("<U12")
    status[:first] = "unknown"
    reason = np.where(~accepted_range, "outside_profile",
                      np.where(~supported_candidate, "weak_candidate",
                               np.where(transient, "short_excursion",
                                        np.where(~observed, "held_or_bridged", "supported"))))
    for tr in tempo_transitions:
        left = np.flatnonzero(observed & (times <= tr["time"]))
        right = np.flatnonzero(observed & (times >= tr["time"]))
        if not len(left) or not len(right):
            tr["confidence"] = 0.0
            tr["kind"] = "uncertain"
        elif times[right[0]]-times[left[-1]] > 2*hop_sec:
            tr.update(start=float(times[left[-1]]), end=float(times[right[0]]),
                      time=float((times[left[-1]]+times[right[0]])/2),
                      duration=float(times[right[0]]-times[left[-1]]),
                      confidence=0.0, kind="uncertain")

    return {
        "times": times,
        # confirmed is the local transition-aware curve; stable_zone_curve is
        # separately available for coarse summaries.
        "confirmed": local_curve,
        "stable_zone_curve": zone_curve,
        "measured": measured,
        "proposed": proposed,
        "raw_proposed": raw_proposed,
        "confidence": clean_confidence,
        "candidate_confidence": local_confidence,
        "support_reason": reason,
        "opening_reference_bpm": reference_bpm,
        "accepted_min_bpm": accept_min_bpm,
        "accepted_max_bpm": accept_max_bpm,
        "status": status,
        "rhythm_activity": activity,
        "alias_corrected": alias_corrected,
        "octave_ambiguous": alias_corrected,
        "octave_rescued": alias_corrected,
        "segments": segments,
        "tempo_transitions": tempo_transitions,
        "min_bpm": min_out,
        "max_bpm": max_out,
        "median_bpm": median_out,
        "beat_times": times,
        "beat_supported": observed,
        "beat_bpm_raw": raw_proposed,
        "beat_bpm": measured,
        "beat_confidence": clean_confidence,
        "beat_status": status,
    }

def _plot_local_bpm_axis(ax, bpm):
    times, curve = bpm["times"], bpm["confirmed"]
    valid = np.isfinite(bpm["measured"])
    held = np.full(len(times), np.nan)
    last_time = None
    for i, t in enumerate(times):
        if valid[i]:
            last_time = t
        elif last_time is not None and t-last_time <= 8:
            held[i] = curve[i]
            if i and valid[i-1]:
                held[i-1] = curve[i-1]
    ax.plot(times, held, "--", color="#999999", lw=1, label="Estimate (up to 8s)")
    ax.plot(times, bpm["measured"], color="#CE93D8", lw=1.5, marker=".",
            markersize=2, label="Supported local BPM")
    ax.plot(times[~valid], np.full(np.sum(~valid), .02), "|", markersize=3,
            color="#777777", transform=ax.get_xaxis_transform(), label="Unmeasured")
    for tr in bpm.get("tempo_transitions", []):
        if tr.get("kind") == "uncertain":
            continue
        ax.axvline(tr["time"], color="#FFD740", lw=.8, alpha=.4)
    lo, hi = bpm["min_bpm"], bpm["max_bpm"]
    pad = max(3, .12*(hi-lo))
    ax.set_ylim(lo-pad, hi+pad)
    ax.set_ylabel("BPM")
    ax.set_title(f"6. Local BPM | supported {100*np.mean(valid):.0f}% | allowed "
                 f"{bpm['accepted_min_bpm']:g}-{bpm['accepted_max_bpm']:g}",
                 color="#00E676", fontsize=11, fontweight="bold", loc="left")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=.15)


def export_beat_detail_csv(path, bpm):
    """Export raw periodicity, local candidate, cleaned BPM and stable zone."""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["window_index", "time_sec", "rhythm_supported",
                    "raw_periodicity_bpm", "local_candidate_bpm",
                    "local_mix_bpm", "stable_zone_bpm",
                    "confidence", "status", "metrical_alias_corrected", "support_reason", "measured_bpm", "opening_reference_bpm"])
        raw = np.asarray(bpm.get("raw_proposed", bpm.get("beat_bpm_raw", [])), dtype=float)
        candidate = np.asarray(bpm.get("proposed", []), dtype=float)
        local = np.asarray(bpm.get("confirmed", []), dtype=float)
        zone = np.asarray(bpm.get("stable_zone_curve", local), dtype=float)
        support = np.asarray(bpm.get("beat_supported", np.zeros(len(local), dtype=bool)), dtype=bool)
        for i, t in enumerate(bpm.get("times", [])):
            w.writerow([
                i, f"{float(t):.3f}", int(support[i]) if i < len(support) else 0,
                f"{raw[i]:.2f}" if i < len(raw) and np.isfinite(raw[i]) else "",
                f"{candidate[i]:.2f}" if i < len(candidate) and np.isfinite(candidate[i]) else "",
                f"{local[i]:.2f}" if i < len(local) and np.isfinite(local[i]) else "",
                f"{zone[i]:.2f}" if i < len(zone) and np.isfinite(zone[i]) else "",
                f"{bpm['confidence'][i]:.3f}" if i < len(bpm.get('confidence', [])) else "",
                bpm["status"][i] if i < len(bpm.get("status", [])) else "",
                int(bpm["alias_corrected"][i]) if i < len(bpm.get("alias_corrected", [])) else 0,
                bpm["support_reason"][i],
                f"{bpm['measured'][i]:.2f}" if np.isfinite(bpm['measured'][i]) else "",
                bpm.get("opening_reference_bpm") if bpm.get("opening_reference_bpm") is not None else "",
            ])


# ---------------------------------------------------------------------------
# DJ SET 구조 분석 v24: Transition / Phrase / Local Key / Energy / Loop / EQ
# ---------------------------------------------------------------------------

CAMELOT_MINOR = {
    "G#": "1A", "D#": "2A", "A#": "3A", "F": "4A", "C": "5A", "G": "6A",
    "D": "7A", "A": "8A", "E": "9A", "B": "10A", "F#": "11A", "C#": "12A",
}
CAMELOT_MAJOR = {
    "B": "1B", "F#": "2B", "C#": "3B", "G#": "4B", "D#": "5B", "A#": "6B",
    "F": "7B", "C": "8B", "G": "9B", "D": "10B", "A": "11B", "E": "12B",
}
PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Schmuckler 계열 pitch-class profile. DJ mix에서는 절대 Key 확정값보다
# 전환 전후의 상대적인 harmonic change를 안정적으로 보는 용도로 사용한다.
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=float)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=float)


def _robust_norm(x, q_low=10.0, q_high=95.0):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x.copy()
    lo = float(np.nanpercentile(x, q_low))
    hi = float(np.nanpercentile(x, q_high))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + 1e-12:
        return np.zeros_like(x, dtype=float)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _safe_cosine(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    den = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / den)


def _local_bpm_at(t, bpm_times, bpm_values, fallback=128.0):
    if len(bpm_times) == 0 or len(bpm_values) == 0:
        return float(fallback)
    return float(np.interp(float(t), np.asarray(bpm_times, dtype=float), np.asarray(bpm_values, dtype=float)))


def estimate_key_from_chroma(chroma_vec):
    """12-bin chroma에서 Major/Minor 24개 후보를 비교해 Camelot + confidence를 반환."""
    v = np.asarray(chroma_vec, dtype=float).reshape(-1)
    if v.size != 12 or np.max(np.abs(v)) < 1e-12:
        return {"camelot": "?", "name": "Unknown", "mode": "?", "confidence": 0.0, "score": 0.0}
    v = np.maximum(v, 0.0)
    v = v / (np.linalg.norm(v) + 1e-12)

    candidates = []
    for root in range(12):
        maj = np.roll(_KS_MAJOR, root)
        minp = np.roll(_KS_MINOR, root)
        maj = maj / (np.linalg.norm(maj) + 1e-12)
        minp = minp / (np.linalg.norm(minp) + 1e-12)
        candidates.append((float(np.dot(v, maj)), root, "Maj"))
        candidates.append((float(np.dot(v, minp)), root, "m"))
    candidates.sort(reverse=True, key=lambda z: z[0])
    best, second = candidates[0], candidates[1]
    score, root, mode = best
    pitch = PITCHES[root]
    camelot = CAMELOT_MAJOR.get(pitch, "?") if mode == "Maj" else CAMELOT_MINOR.get(pitch, "?")
    margin = max(0.0, score - second[0])
    conf = float(np.clip(margin / 0.10, 0.0, 1.0))
    return {
        "camelot": camelot,
        "name": f"{pitch} {mode}",
        "mode": mode,
        "confidence": conf,
        "score": float(score),
    }


def analyze_local_keys(chroma_cqt, sr, hop_length, total_duration, window_sec=24.0, step_sec=8.0):
    """DJ mix 전체를 하나의 Key로 만들지 않고, 긴 창으로 안정적인 Local Key Journey를 만든다."""
    chroma = np.asarray(chroma_cqt, dtype=float)
    if chroma.ndim != 2 or chroma.shape[0] != 12 or chroma.shape[1] == 0:
        return [], {"camelot": "?", "name": "Unknown", "confidence": 0.0}

    overall = estimate_key_from_chroma(np.sum(chroma, axis=1))
    fps = float(sr) / float(hop_length)
    win = max(16, int(round(window_sec * fps)))
    step = max(1, int(round(step_sec * fps)))
    centers, labels, confs, names = [], [], [], []
    start = 0
    while start < chroma.shape[1]:
        end = min(chroma.shape[1], start + win)
        if end - start < max(12, win // 3):
            break
        info = estimate_key_from_chroma(np.sum(chroma[:, start:end], axis=1))
        centers.append(0.5 * (start + end) / fps)
        labels.append(info["camelot"])
        names.append(info["name"])
        confs.append(info["confidence"])
        start += step

    if not centers:
        return [], overall

    # 한 칸짜리 key flicker는 좌우가 동일하면 가운데를 합친다.
    labels = list(labels)
    names = list(names)
    for i in range(1, len(labels) - 1):
        if labels[i - 1] == labels[i + 1] and labels[i] != labels[i - 1]:
            labels[i] = labels[i - 1]
            names[i] = names[i - 1]

    segments = []
    a = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[a]:
            st = 0.0 if a == 0 else max(0.0, centers[a] - step_sec * 0.5)
            et = total_duration if i == len(labels) else min(total_duration, centers[i - 1] + step_sec * 0.5)
            segments.append({
                "start": float(st),
                "end": float(et),
                "key": labels[a],
                "name": names[a],
                "confidence": float(np.mean(confs[a:i])) if i > a else 0.0,
            })
            a = i
    return segments, overall


def _key_at(t, key_segments):
    if not key_segments:
        return "?"
    for seg in key_segments:
        if seg["start"] <= t <= seg["end"]:
            return seg["key"]
    return key_segments[-1]["key"]


def build_phrase_grid(bpm_times, bpm_values, total_duration, onset_env=None, sr=22050, hop_length=256, phrase_bars=8):
    """가변 BPM을 적분해 8-bar phrase grid를 추정한다. 첫 강한 onset을 beat offset으로 사용."""
    bpm_times = np.asarray(bpm_times, dtype=float)
    bpm_values = np.asarray(bpm_values, dtype=float)
    if bpm_times.size < 2:
        return np.array([], dtype=float)

    beat_offset = 0.0
    if onset_env is not None and len(onset_env) > 0:
        first_frames = min(len(onset_env), int(round(8.0 * sr / hop_length)))
        if first_frames > 4:
            peaks, props = scipy.signal.find_peaks(np.asarray(onset_env[:first_frames], dtype=float), distance=max(1, int(0.20 * sr / hop_length)))
            if len(peaks):
                strengths = np.asarray(onset_env)[peaks]
                beat_offset = float(peaks[int(np.argmax(strengths))] * hop_length / sr)

    dense_t = np.concatenate(([0.0], bpm_times, [float(total_duration)]))
    dense_t = np.unique(np.clip(dense_t, 0.0, total_duration))
    bpm_dense = np.interp(dense_t, bpm_times, bpm_values, left=bpm_values[0], right=bpm_values[-1])
    dt = np.diff(dense_t)
    beats = np.zeros_like(dense_t)
    if len(dt):
        beats[1:] = np.cumsum(dt * 0.5 * (bpm_dense[:-1] + bpm_dense[1:]) / 60.0)
    beat_at_offset = float(np.interp(beat_offset, dense_t, beats))
    phrase_beats = float(phrase_bars * 4)
    first_target = beat_at_offset
    targets = np.arange(first_target, beats[-1] + 1e-9, phrase_beats)
    grid = np.interp(targets, beats, dense_t)
    grid = grid[(grid >= 0.0) & (grid <= total_duration)]
    return np.asarray(grid, dtype=float)


def analyze_energy_structure(rms_smooth, low_norm, mid_norm, high_norm, times, sr, hop_length):
    """Energy Journey와 Build / Breakdown / Drop 후보를 검출한다."""
    n = min(len(rms_smooth), len(low_norm), len(mid_norm), len(high_norm), len(times))
    if n < 8:
        return np.array([]), []
    rms_n = _robust_norm(np.asarray(rms_smooth[:n], dtype=float), 5, 98)
    low = np.asarray(low_norm[:n], dtype=float)
    mid = np.asarray(mid_norm[:n], dtype=float)
    high = np.asarray(high_norm[:n], dtype=float)
    energy = rms_n * (0.55 + 0.25 * low + 0.10 * mid + 0.10 * high)
    sigma = max(1.0, 1.2 * sr / hop_length)
    energy = scipy.ndimage.gaussian_filter1d(energy, sigma=sigma)
    energy = _robust_norm(energy, 3, 98)

    # 3초 전후 변화량으로 긴 build/break 흐름을 본다.
    shift = max(1, int(round(3.0 * sr / hop_length)))
    delta = np.zeros(n, dtype=float)
    if n > 2 * shift:
        delta[shift:-shift] = energy[2 * shift:] - energy[:-2 * shift]
    up = _robust_norm(np.clip(delta, 0, None), 50, 98)
    down = _robust_norm(np.clip(-delta, 0, None), 50, 98)

    min_dist = max(1, int(round(18.0 * sr / hop_length)))
    drop_peaks, _ = scipy.signal.find_peaks(energy, distance=min_dist, prominence=0.16)
    break_peaks, _ = scipy.signal.find_peaks(down, distance=min_dist, prominence=0.28)
    build_peaks, _ = scipy.signal.find_peaks(up, distance=max(1, min_dist // 2), prominence=0.22)

    events = []
    # Major drop는 직전 6초 대비 실제 에너지 상승이 있는 경우 우선 채택.
    pre = max(1, int(round(6.0 * sr / hop_length)))
    post = max(1, int(round(2.0 * sr / hop_length)))
    for p in drop_peaks:
        l0, l1 = max(0, p - pre), p
        r0, r1 = p, min(n, p + post)
        before = float(np.median(energy[l0:l1])) if l1 > l0 else float(energy[p])
        after = float(np.median(energy[r0:r1])) if r1 > r0 else float(energy[p])
        if energy[p] - before >= 0.10 or after - before >= 0.08:
            events.append({"time": float(times[p]), "kind": "DROP", "strength": float(energy[p])})

    for p in break_peaks:
        if down[p] >= 0.45:
            events.append({"time": float(times[p]), "kind": "BREAKDOWN", "strength": float(down[p])})
    for p in build_peaks:
        if up[p] >= 0.48:
            # DROP 직전 3~20초의 build만 주로 보존한다.
            t = float(times[p])
            near_drop = any(3.0 <= d["time"] - t <= 20.0 for d in events if d["kind"] == "DROP")
            if near_drop:
                events.append({"time": t, "kind": "BUILD", "strength": float(up[p])})

    # 시간순 정렬 + 너무 가까운 동일 종류 중복 제거
    events.sort(key=lambda e: e["time"])
    cleaned = []
    for e in events:
        if cleaned and e["kind"] == cleaned[-1]["kind"] and e["time"] - cleaned[-1]["time"] < 8.0:
            if e["strength"] > cleaned[-1]["strength"]:
                cleaned[-1] = e
        else:
            cleaned.append(e)
    return energy, cleaned


def analyze_transitions(mfcc, chroma_cqt, low_norm, mid_norm, high_norm, stft_times,
                        bpm_times, bpm_values, key_segments, sr, hop_length, total_duration):
    """MFCC 하나가 아닌 여러 독립 증거를 합쳐 실제 Track Transition 후보를 만든다."""
    n = min(mfcc.shape[1], chroma_cqt.shape[1], len(low_norm), len(mid_norm), len(high_norm), len(stft_times))
    if n < 16:
        return np.array([]), []

    mfcc = np.asarray(mfcc[:, :n], dtype=float)
    chroma = np.asarray(chroma_cqt[:, :n], dtype=float)
    low = np.asarray(low_norm[:n], dtype=float)
    mid = np.asarray(mid_norm[:n], dtype=float)
    high = np.asarray(high_norm[:n], dtype=float)
    times = np.asarray(stft_times[:n], dtype=float)

    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_n = _robust_norm(np.mean(np.abs(mfcc_delta), axis=0), 40, 98)

    lag = max(1, int(round(1.5 * sr / hop_length)))
    chroma_n = np.zeros(n, dtype=float)
    chroma_unit = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9)
    if n > lag:
        sim = np.sum(chroma_unit[:, lag:] * chroma_unit[:, :-lag], axis=0)
        chroma_n[lag:] = _robust_norm(1.0 - np.clip(sim, -1.0, 1.0), 30, 98)

    smooth_sigma = max(1.0, 0.6 * sr / hop_length)
    low_s = scipy.ndimage.gaussian_filter1d(low, sigma=smooth_sigma)
    mid_s = scipy.ndimage.gaussian_filter1d(mid, sigma=smooth_sigma)
    high_s = scipy.ndimage.gaussian_filter1d(high, sigma=smooth_sigma)
    band_change = np.abs(np.gradient(low_s)) + 0.6 * np.abs(np.gradient(mid_s)) + 0.5 * np.abs(np.gradient(high_s))
    band_n = _robust_norm(band_change, 50, 99)
    bass_n = _robust_norm(np.abs(np.gradient(low_s)), 60, 99)

    bpm_interp = np.interp(times, bpm_times, bpm_values, left=bpm_values[0], right=bpm_values[-1]) if len(bpm_times) else np.full(n, 128.0)
    bpm_delta = np.abs(np.gradient(scipy.ndimage.gaussian_filter1d(bpm_interp, sigma=max(1.0, sr / hop_length))))
    bpm_n = _robust_norm(bpm_delta, 60, 99)

    score = 0.34 * mfcc_n + 0.27 * chroma_n + 0.20 * band_n + 0.11 * bass_n + 0.08 * bpm_n
    score = scipy.ndimage.gaussian_filter1d(score, sigma=max(1.0, 0.9 * sr / hop_length))
    score = _robust_norm(score, 25, 99)

    min_dist = max(1, int(round(22.0 * sr / hop_length)))
    height = max(0.48, float(np.percentile(score, 82)))
    peaks, props = scipy.signal.find_peaks(score, height=height, prominence=0.12, distance=min_dist)

    events = []
    common_bars = np.array([4, 8, 16, 24, 32, 48, 64], dtype=float)
    for p in peaks:
        # MFCC/Chroma 중 하나는 실제 구조 변화를 지지해야 drop 단독 오탐을 줄인다.
        if max(mfcc_n[p], chroma_n[p]) < 0.24 and band_n[p] < 0.58:
            continue
        t = float(times[p])
        bpm = max(55.0, _local_bpm_at(t, bpm_times, bpm_values, 128.0))
        bar_sec = (60.0 / bpm) * 4.0
        max_frames = max(8, int(round(12.0 * bar_sec * sr / hop_length)))
        threshold = max(0.25, float(score[p]) * 0.42)

        left = p
        floor_count = 0
        while left > max(0, p - max_frames):
            left -= 1
            floor_count = floor_count + 1 if score[left] < threshold else 0
            if floor_count >= max(2, int(round(0.8 * sr / hop_length))):
                break
        right = p
        floor_count = 0
        while right < min(n - 1, p + max_frames):
            right += 1
            floor_count = floor_count + 1 if score[right] < threshold else 0
            if floor_count >= max(2, int(round(0.8 * sr / hop_length))):
                break

        # 너무 좁은 peak는 실제 DJ blend 길이 관점에서 최소 ±2 bars로 확장.
        min_half = int(round(2.0 * bar_sec * sr / hop_length))
        left = min(left, max(0, p - min_half))
        right = max(right, min(n - 1, p + min_half))
        st, et = float(times[left]), float(times[right])
        dur = max(0.0, et - st)
        raw_bars = dur / max(bar_sec, 1e-6)
        bars = int(common_bars[int(np.argmin(np.abs(common_bars - raw_bars)))])

        # transition 안에서 bass 변화가 가장 큰 지점을 bass swap/cut 후보로 본다.
        bass_slice = bass_n[left:right + 1]
        if len(bass_slice):
            bp = left + int(np.argmax(bass_slice))
            bass_t = float(times[bp])
            look = max(1, int(round(2.0 * bar_sec * sr / hop_length)))
            before = float(np.mean(low_s[max(0, bp - look):bp])) if bp > 0 else float(low_s[bp])
            after = float(np.mean(low_s[bp:min(n, bp + look)]))
            dlow = after - before
            if dlow > 0.10:
                bass_kind = "BASS IN"
            elif dlow < -0.10:
                bass_kind = "BASS CUT"
            else:
                bass_kind = "BASS SWAP/BLEND"
        else:
            bass_t, bass_kind = t, "BASS SWAP/BLEND"

        # transition 전후 harmonic key를 window 바깥쪽에서 읽는다.
        key_from = _key_at(max(0.0, st - 2.0 * bar_sec), key_segments)
        key_to = _key_at(min(total_duration, et + 2.0 * bar_sec), key_segments)
        confidence = float(np.clip(0.45 * score[p] + 0.20 * mfcc_n[p] + 0.20 * chroma_n[p] + 0.15 * band_n[p], 0.0, 1.0))

        events.append({
            "time": t, "start": st, "end": et, "dur": dur,
            "bpm": bpm, "bars": bars, "raw_bars": raw_bars,
            "confidence": confidence,
            "bass_swap_time": bass_t, "bass_kind": bass_kind,
            "key_from": key_from, "key_to": key_to,
            "components": {
                "mfcc": float(mfcc_n[p]), "chroma": float(chroma_n[p]),
                "band": float(band_n[p]), "bass": float(bass_n[p]), "bpm": float(bpm_n[p]),
            },
        })

    # transition window가 심하게 겹치면 confidence가 낮은 쪽을 제거.
    filtered = []
    for ev in sorted(events, key=lambda e: e["time"]):
        if filtered and ev["start"] < filtered[-1]["end"] and ev["time"] - filtered[-1]["time"] < 18.0:
            if ev["confidence"] > filtered[-1]["confidence"]:
                filtered[-1] = ev
        else:
            filtered.append(ev)
    for i, ev in enumerate(filtered, 1):
        ev["id"] = i
        ev["from_track"] = f"Track {i:02d}"
        ev["to_track"] = f"Track {i + 1:02d}"
    return score, filtered


def analyze_loops(chroma_cqt, low_norm, mid_norm, high_norm, stft_times, bpm_times, bpm_values, step_sec=0.5):
    """4/8/16/32-beat 반복성을 비교해 loop type과 구간을 추정한다."""
    if len(stft_times) < 8 or chroma_cqt.shape[1] < 8 or len(bpm_times) < 2:
        return np.array([]), np.array([]), [], 0.85
    total = min(float(stft_times[-1]), float(bpm_times[-1]))
    sample_t = np.arange(0.0, total, step_sec)
    if len(sample_t) < 16:
        return sample_t, np.zeros(len(sample_t)), [], 0.85
    # 실제 STFT 시간축에서 직접 nearest frame을 찾아 sample-rate 추정 오차를 피한다.
    frame_idx = np.searchsorted(np.asarray(stft_times), sample_t)
    frame_idx = np.clip(frame_idx, 0, chroma_cqt.shape[1] - 1)
    chroma = np.asarray(chroma_cqt[:, frame_idx], dtype=float)
    chroma = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9)
    low = np.interp(sample_t, stft_times[:len(low_norm)], low_norm)
    mid = np.interp(sample_t, stft_times[:len(mid_norm)], mid_norm)
    high = np.interp(sample_t, stft_times[:len(high_norm)], high_norm)
    feat = np.vstack([chroma, low[None, :], mid[None, :], high[None, :]])
    feat = feat / (np.linalg.norm(feat, axis=0, keepdims=True) + 1e-9)

    beat_options = np.array([4, 8, 16, 32], dtype=int)
    best_score = np.zeros(len(sample_t), dtype=float)
    best_beats = np.zeros(len(sample_t), dtype=int)
    for i, t in enumerate(sample_t):
        bpm = max(55.0, _local_bpm_at(t, bpm_times, bpm_values, 128.0))
        for beats in beat_options:
            lag_sec = beats * 60.0 / bpm
            j = int(round((t - lag_sec) / step_sec))
            if j < 0 or j >= i:
                continue
            sim = max(0.0, _safe_cosine(feat[:, i], feat[:, j]))
            # 현재와 한 loop 전만 같고 주변은 다르면 우연일 수 있으므로 1초 주변 평균도 반영.
            near = []
            for d in (-1, 0, 1):
                ii, jj = i + d, j + d
                if 0 <= ii < len(sample_t) and 0 <= jj < len(sample_t):
                    near.append(max(0.0, _safe_cosine(feat[:, ii], feat[:, jj])))
            s = float(np.mean(near)) if near else sim
            if s > best_score[i]:
                best_score[i] = s
                best_beats[i] = int(beats)
    best_score = scipy.ndimage.gaussian_filter1d(best_score, sigma=max(1.0, 1.0 / step_sec))
    threshold = float(max(0.82, np.percentile(best_score, 90)))
    active = np.where(best_score >= threshold)[0]
    events = []
    if len(active):
        groups = np.split(active, np.where(np.diff(active) > int(round(1.5 / step_sec)))[0] + 1)
        for g in groups:
            if len(g) < max(3, int(round(2.0 / step_sec))):
                continue
            st = float(sample_t[g[0]])
            et = float(sample_t[min(g[-1] + 1, len(sample_t) - 1)])
            b = best_beats[g]
            b = b[b > 0]
            if len(b) == 0:
                continue
            vals, counts = np.unique(b, return_counts=True)
            beats = int(vals[int(np.argmax(counts))])
            events.append({"start": st, "end": et, "duration": et - st, "beats": beats, "confidence": float(np.mean(best_score[g]))})
    return sample_t, best_score, events, threshold


def export_dj_timeline_csv(path, res):
    rows = []
    for s in res.get("segments", []):
        rows.append([s["start"], "TEMPO", f"{s['bpm']:.1f} BPM", s.get("conf", 0.0), s["end"]])
    for tr in res.get("tempo_transitions", []):
        rows.append([tr["time"], "TEMPO_CHANGE",
                     f"{tr['from_bpm']:.1f} -> {tr['to_bpm']:.1f} BPM ({tr['kind']})",
                     tr.get("confidence", 0.0), tr["end"]])
    for e in res.get("transitions_info", []):
        rows.append([e["time"], "TRANSITION", f"{e['from_track']} -> {e['to_track']} | ~{e['bars']} bars | {e['key_from']}->{e['key_to']}", e["confidence"], e["end"]])
        rows.append([e["bass_swap_time"], "EQ", e["bass_kind"], e["confidence"], e["bass_swap_time"]])
    for e in res.get("structure_events", []):
        rows.append([e["time"], "STRUCTURE", e["kind"], e["strength"], e["time"]])
    for k in res.get("local_key_segments", []):
        rows.append([k["start"], "KEY", f"{k['key']} ({k['name']})", k["confidence"], k["end"]])
    for lp in res.get("loop_events", []):
        rows.append([lp["start"], "LOOP", f"{lp['beats']}-beat loop", lp["confidence"], lp["end"]])
    rows.sort(key=lambda r: (r[0], r[1]))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["time_sec", "type", "detail", "confidence", "end_sec"])
        w.writerows(rows)


# ---------------------------------------------------------------------------
# GUI App & 분석 컨트롤러
# ---------------------------------------------------------------------------

class DJAnalyzerApp(LibraryMixin):
    def __init__(self, root):
        self.root = root
        self.root.title("Rekordbox / Traktor Pro DJ Mix Analyzer v28.0 LIBRARY REFERENCES")
        self.root.geometry("1400x1000")
        self.root.configure(bg="#121212")
        self.canvas_widget = None
        self.toolbar = None
        self.last_dir = os.path.expanduser("~")

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.setup_ui()
        self.setup_library_ui()

    def setup_ui(self):
        header_frame = tk.Frame(self.root, bg="#1E1E1E", height=60, relief="flat")
        header_frame.pack(side=tk.TOP, fill=tk.X)
        self.lbl_main_track = tk.Label(
            header_frame,
            text="🎧 REKORDBOX & TRAKTOR PRO ANALYZER  ·  v28.0 LIBRARY REFERENCES",
            font=("Segoe UI", 16, "bold"),
            bg="#1E1E1E",
            fg="#00E676",
            anchor="w",
            padx=20,
        )
        self.lbl_main_track.pack(side=tk.LEFT, fill=tk.Y)

        ctrl_frame = tk.Frame(self.root, bg="#181818", pady=10, padx=15)
        ctrl_frame.pack(side=tk.TOP, fill=tk.X, padx=15, pady=10)

        self.btn_select = tk.Button(
            ctrl_frame,
            text="📁 ANALYZE MIXES (음원 선택, 최대 10개)",
            command=self.start_analysis,
            font=("Segoe UI", 10, "bold"),
            bg="#00E676",
            fg="#121212",
            activebackground="#00B0FF",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=15,
            pady=8,
            cursor="hand2",
        )
        self.btn_select.pack(side=tk.LEFT)

        self.lbl_status = tk.Label(
            ctrl_frame, text="READY  ·  DJ SET MIX-FOCUS BPM + TRANSITION ENGINE",
            font=("Segoe UI", 10, "bold"), bg="#181818", fg="#888888",
        )
        self.lbl_status.pack(side=tk.LEFT, padx=20)

        self.progress = ttk.Progressbar(ctrl_frame, mode="indeterminate", length=200)

        bpm_settings = tk.Frame(self.root, bg="#181818", padx=15, pady=6)
        bpm_settings.pack(side=tk.TOP, fill=tk.X, padx=15)
        tk.Label(bpm_settings, text="확인된 BPM 허용 범위 (모르면 넓게 설정):", fg="#DDDDDD", bg="#181818").pack(side=tk.LEFT)
        self.accept_min_var = tk.StringVar(value=str(MIX_ACCEPT_MIN_BPM))
        self.accept_max_var = tk.StringVar(value=str(MIX_ACCEPT_MAX_BPM))
        tk.Entry(bpm_settings, textvariable=self.accept_min_var, width=7).pack(side=tk.LEFT, padx=5)
        tk.Label(bpm_settings, text="~", fg="#DDDDDD", bg="#181818").pack(side=tk.LEFT)
        tk.Entry(bpm_settings, textvariable=self.accept_max_var, width=7).pack(side=tk.LEFT, padx=5)
        self.analysis_bpm_bounds = (MIX_ACCEPT_MIN_BPM, MIX_ACCEPT_MAX_BPM)
        self.opening_bpm_var = tk.StringVar(value="")
        self.analysis_opening_bpm = None
        tk.Label(bpm_settings, text="시작 BPM 힌트 (선택):", fg="#DDDDDD", bg="#181818").pack(side=tk.LEFT, padx=8)
        tk.Entry(bpm_settings, textvariable=self.opening_bpm_var, width=7).pack(side=tk.LEFT)

        report_frame = tk.Frame(self.root, bg="#1E1E1E", padx=10, pady=10)
        report_frame.pack(side=tk.TOP, fill=tk.X, padx=15, pady=5)
        self.txt_report = tk.Text(
            report_frame, height=11, font=("Consolas", 10),
            bg="#121212", fg="#00FFCC", insertbackground="white",
            relief="flat", padx=10, pady=10,
        )
        self.txt_report.pack(fill=tk.X)
        self.txt_report.insert(
            tk.END,
            "PRO DJ ANALYTICS ENGINE READY.\n"
            "- Local BPM: direct pulse plus 2x/4x repetition evidence; optional opening hint.\n"
            "- Tempo Detail CSV: raw periodicity / local mix BPM / persistent transition status.\n"
            "- Transition confidence: MFCC + Chroma + 3-Band + BPM-change fusion.\n"
            "- Phrase bars / Bass Swap / Local Key / Mix Energy / Loop type analysis.\n"
            "- PNG + TXT + CSV timeline auto-saved in 'Mix_Analysis_Results'.\n",
        )

        plot_outer_frame = tk.Frame(self.root, bg="#121212")
        plot_outer_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True, padx=15, pady=10)
        self.main_canvas = tk.Canvas(plot_outer_frame, bg="#121212", highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(plot_outer_frame, orient="vertical", command=self.main_canvas.yview)
        self.scrollable_frame = tk.Frame(self.main_canvas, bg="#121212")
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.main_canvas.configure(scrollregion=self.main_canvas.bbox("all")),
        )
        self.main_canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.main_canvas.configure(yscrollcommand=self.scrollbar.set)

        def _on_mousewheel(event):
            if getattr(event, "num", None) == 5 or getattr(event, "delta", 0) < 0:
                self.main_canvas.yview_scroll(1, "units")
            else:
                self.main_canvas.yview_scroll(-1, "units")

        self.root.bind_all("<MouseWheel>", _on_mousewheel)
        self.root.bind_all("<Button-4>", _on_mousewheel)
        self.root.bind_all("<Button-5>", _on_mousewheel)
        self.scrollbar.pack(side="right", fill="y")
        self.main_canvas.pack(side="left", fill="both", expand=True)

    def on_closing(self):
        try:
            plt.close("all")
            gc.collect()
        except Exception:
            pass
        self.root.quit()
        self.root.destroy()
        os._exit(0)

    def start_analysis(self):
        try:
            lo, hi = float(self.accept_min_var.get()), float(self.accept_max_var.get())
            if not (TEMPO_MIN_BPM <= lo < hi <= TEMPO_MAX_BPM):
                raise ValueError
            opening = self.opening_bpm_var.get().strip()
            opening = float(opening) if opening else None
            if opening is not None and not (lo <= opening <= hi):
                raise ValueError
        except ValueError:
            messagebox.showerror("BPM 범위", f"{TEMPO_MIN_BPM:g}~{TEMPO_MAX_BPM:g} 안에서 최저 < 최고로 입력하세요. 시작 힌트는 비우거나 범위 안의 숫자를 입력하세요.")
            return
        self.analysis_bpm_bounds = (lo, hi)
        self.analysis_opening_bpm = opening
        self.analysis_anchors = copy.deepcopy(self.library_anchors)
        file_paths = filedialog.askopenfilenames(
            title="분석할 DJ 믹스 음원들을 선택하세요 (최대 10개)",
            initialdir=self.last_dir,
            filetypes=(("Audio Files", "*.mp3 *.wav *.m4a *.flac"), ("All Files", "*.*")),
        )
        if not file_paths:
            return

        if len(file_paths) > 10:
            messagebox.showwarning("인원 제한", "최대 10개까지 동시 선택 가능합니다. 상위 10개 파일만 진행합니다.")
            file_paths = file_paths[:10]

        self.last_dir = os.path.dirname(file_paths[0])
        self.btn_select.config(state=tk.DISABLED, bg="#444444")
        self.progress.pack(side=tk.LEFT, padx=10)
        self.progress.start(10)

        self.txt_report.delete("1.0", tk.END)
        self.txt_report.insert(tk.END, f"Starting DJ Set Mix-Focus Analysis for {len(file_paths)} file(s)...\n")

        threading.Thread(target=self.process_batch, args=(file_paths,), daemon=True).start()

    def force_decode_audio(self, input_path):
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_exe = "ffmpeg"
        startupinfo = subprocess.STARTUPINFO() if os.name == "nt" else None
        if startupinfo:
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        with tempfile.TemporaryDirectory(prefix='dj-mix-decode-') as temp_dir:
            temp_wav = os.path.join(temp_dir, 'decoded.wav')
            cmd = [ffmpeg_exe, '-nostdin', '-protocol_whitelist', 'file',
                   '-format_whitelist', 'aac,aiff,ape,flac,matroska,mov,mp3,ogg,wav,w64,asf',
                   '-i', os.path.abspath(input_path), '-map', '0:a:0',
                   '-ac', '1', '-ar', '22050', temp_wav]
            result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, startupinfo=startupinfo)
            if result.returncode:
                raise RuntimeError('FFmpeg 디코딩 실패. 손상된 음원이거나 지원되지 않는 인코딩입니다.')
            return librosa.load(temp_wav, sr=22050, mono=True)

    def process_batch(self, file_paths):
        output_dir = os.path.join(os.path.dirname(file_paths[0]), "Mix_Analysis_Results")
        os.makedirs(output_dir, exist_ok=True)
        is_batch = len(file_paths) > 1
        errors = []

        for idx, file_path in enumerate(file_paths, 1):
            filename = os.path.basename(file_path)
            self.root.after(0, self.update_status, f"[{idx}/{len(file_paths)}] Analyzing DJ structure: {filename}")

            try:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        with open(file_path, 'rb') as audio_file:
                            y, sr = librosa.load(audio_file, sr=22050, mono=True)
                except Exception:
                    y, sr = self.force_decode_audio(file_path)

                anchors = [a for a in self.analysis_anchors
                           if os.path.normcase(os.path.abspath(a["mix_path"])) ==
                           os.path.normcase(os.path.abspath(file_path))]
                hop_len = 256
                n_fft_size = 2048
                total_duration = librosa.get_duration(y=y, sr=sr)

                # -----------------------------------------------------------
                # 1) 공통 spectral / band features
                # -----------------------------------------------------------
                D = np.abs(librosa.stft(y, n_fft=n_fft_size, hop_length=hop_len))
                frequencies = librosa.fft_frequencies(sr=sr, n_fft=n_fft_size)
                stft_times = librosa.frames_to_time(np.arange(D.shape[1]), sr=sr, hop_length=hop_len)
                low_band = np.mean(D[frequencies < 250, :], axis=0)
                mid_band = np.mean(D[(frequencies >= 250) & (frequencies < 4000), :], axis=0)
                high_band = np.mean(D[frequencies >= 4000, :], axis=0)
                low_band_norm = low_band / (np.percentile(low_band, 99.5) + 1e-6)
                mid_band_norm = mid_band / (np.percentile(mid_band, 99.5) + 1e-6)
                high_band_norm = high_band / (np.percentile(high_band, 99.5) + 1e-6)
                low_band_norm = np.clip(low_band_norm, 0.0, 1.2)
                mid_band_norm = np.clip(mid_band_norm, 0.0, 1.2)
                high_band_norm = np.clip(high_band_norm, 0.0, 1.2)
                del D

                # -----------------------------------------------------------
                # 2) BPM Journey v27 local tempo-transition engine
                # -----------------------------------------------------------
                bpm_res = analyze_variable_bpm_viterbi(
                    y, sr, hop_length=hop_len, min_bpm=TEMPO_MIN_BPM,
                    max_bpm=TEMPO_MAX_BPM, reference_bpm=self.analysis_opening_bpm,
                    accept_min_bpm=self.analysis_bpm_bounds[0],
                    accept_max_bpm=self.analysis_bpm_bounds[1])
                segments = bpm_res["segments"]
                tempo_transitions = bpm_res.get("tempo_transitions", [])
                bpm_times = bpm_res["times"]
                smoothed_bpm = bpm_res["confirmed"]
                proposed_bpm = bpm_res["proposed"]
                bpm_confidence = bpm_res.get("confidence", np.zeros_like(smoothed_bpm, dtype=float))
                octave_rescued = bpm_res.get("octave_rescued", np.zeros_like(smoothed_bpm, dtype=bool))
                overall_avg_bpm = bpm_res["median_bpm"]
                max_bpm = bpm_res["max_bpm"]
                min_bpm = bpm_res["min_bpm"]
                avg_bpm_A = segments[0]["bpm"] if segments else overall_avg_bpm
                avg_bpm_B = segments[-1]["bpm"] if segments else overall_avg_bpm

                library_rows = reference_rows(bpm_times, bpm_res["measured"],
                                              anchors, total_duration)
                reference_beats = [(a, mapped_beats(a)) for a in anchors]

                # onset은 phrase grid와 구조 분석에서도 재사용한다.
                try:
                    y_perc = librosa.effects.percussive(y, margin=3.0)
                except Exception:
                    y_perc = y
                onset_env = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=hop_len, aggregate=np.median)
                del y_perc

                # -----------------------------------------------------------
                # 3) Energy Journey / Build / Breakdown / Drop
                # -----------------------------------------------------------
                rms = librosa.feature.rms(y=y, hop_length=hop_len)[0]
                rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_len)
                rms_smooth = scipy.ndimage.gaussian_filter1d(rms, sigma=max(1.0, 0.35 * sr / hop_len))
                energy_curve, structure_events = analyze_energy_structure(
                    rms_smooth, low_band_norm, mid_band_norm, high_band_norm,
                    stft_times, sr, hop_len
                )
                drop_times = np.array([e["time"] for e in structure_events if e["kind"] == "DROP"], dtype=float)

                # -----------------------------------------------------------
                # 4) Harmonic / Local Key Journey
                # -----------------------------------------------------------
                chroma_cqt = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_len)
                local_key_segments, overall_key = analyze_local_keys(
                    chroma_cqt, sr, hop_len, total_duration, window_sec=24.0, step_sec=8.0
                )
                camelot_key_str = f"{overall_key['camelot']} ({overall_key['name']})"

                # -----------------------------------------------------------
                # 5) Multi-feature Track Transition + Bass Swap + Bar length
                # -----------------------------------------------------------
                mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=hop_len, n_fft=n_fft_size)
                transition_score, transitions_info = analyze_transitions(
                    mfcc, chroma_cqt, low_band_norm, mid_band_norm, high_band_norm, stft_times,
                    bpm_times, smoothed_bpm, local_key_segments, sr, hop_len, total_duration
                )
                track_switch_times = np.array([e["time"] for e in transitions_info], dtype=float)
                eq_cut_times = np.array([e["bass_swap_time"] for e in transitions_info], dtype=float)

                # -----------------------------------------------------------
                # 6) Variable-BPM phrase grid (8 bars) + Loop type
                # -----------------------------------------------------------
                phrase_grid = build_phrase_grid(
                    bpm_times, smoothed_bpm, total_duration, onset_env=onset_env,
                    sr=sr, hop_length=hop_len, phrase_bars=8
                )
                loop_times, loop_scores, loop_events, loop_threshold = analyze_loops(
                    chroma_cqt, low_band_norm, mid_band_norm, high_band_norm,
                    stft_times, bpm_times, smoothed_bpm, step_sec=0.5
                )
                loop_zones_a = [(e["start"], e["end"], e["duration"]) for e in loop_events if e["start"] < total_duration / 2]
                loop_zones_b = [(e["start"], e["end"], e["duration"]) for e in loop_events if e["start"] >= total_duration / 2]

                res = {
                    "y": y, "sr": sr, "file_path": file_path,
                    "library_rows": library_rows, "library_anchors": anchors,
                    "reference_beats": reference_beats,
                    "overall_avg_bpm": overall_avg_bpm, "avg_bpm_A": avg_bpm_A, "avg_bpm_B": avg_bpm_B,
                    "max_bpm": max_bpm, "min_bpm": min_bpm, "segments": segments,
                    "tempo_transitions": tempo_transitions,
                    "proposed_bpm": proposed_bpm, "smoothed_bpm": smoothed_bpm,
                    "bpm_detail": bpm_res, "bpm_confidence": bpm_confidence, "octave_rescued": octave_rescued, "bpm_times": bpm_times,
                    "camelot_key_str": camelot_key_str, "overall_key": overall_key,
                    "local_key_segments": local_key_segments,
                    "transitions_info": transitions_info, "transition_score": transition_score,
                    "track_switch_times": track_switch_times,
                    "stft_times": stft_times, "low_band_norm": low_band_norm,
                    "mid_band_norm": mid_band_norm, "high_band_norm": high_band_norm,
                    "rms_times": rms_times, "rms_smooth": rms_smooth,
                    "energy_curve": energy_curve, "structure_events": structure_events, "drop_times": drop_times,
                    "phrase_grid": phrase_grid,
                    "beat_sec_times": loop_times, "loop_scores": loop_scores, "loop_threshold": loop_threshold,
                    "loop_events": loop_events, "loop_zones_a": loop_zones_a, "loop_zones_b": loop_zones_b,
                    "eq_cut_times": eq_cut_times, "total_duration": total_duration,
                }

                report_text = self.generate_report_text(filename, res)
                fig = self.render_figure_with_report(filename, res, report_text)

                base_name = os.path.splitext(filename)[0]
                save_path = os.path.join(output_dir, f"{base_name}_Full_Analysis.png")
                txt_path = os.path.join(output_dir, f"{base_name}_Analysis_Report.txt")
                csv_path = os.path.join(output_dir, f"{base_name}_DJ_Timeline.csv")
                fig.savefig(save_path, dpi=130, bbox_inches="tight")
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(report_text)
                export_dj_timeline_csv(csv_path, res)
                export_beat_detail_csv(os.path.join(output_dir, f"{base_name}_Tempo_Detail.csv"), bpm_res)
                if anchors:
                    for row in library_rows:
                        row.pop('library_file', None)
                    export_csv(os.path.join(output_dir, f"{base_name}_Library_Comparison.csv"), library_rows)
                    beat_rows = [{"mix_time_sec": t, "title": a["track"]["title"],
                                  "library": a["track"]["source"],
                                  "alignment": "manual_constant_speed"}
                                 for a, grid in reference_beats for t in grid]
                    export_csv(os.path.join(output_dir, f"{base_name}_Reference_Beats.csv"),
                               beat_rows, ["mix_time_sec", "title", "library", "alignment"])

                if not is_batch:
                    self.root.after(0, self.update_single_ui, res, report_text, fig)
                else:
                    plt.close(fig)
                gc.collect()

            except Exception as e:
                errors.append(f"{filename}: {e}")
                print(f"Error processing {filename}: {e}")

        if is_batch:
            self.root.after(0, self.finish_batch_mode, output_dir, len(file_paths))
        elif errors:
            self.root.after(0, self.show_error, errors[0])

    def generate_report_text(self, filename, res):
        segs = res.get("segments", [])
        tempo_changes = res.get("tempo_transitions", [])
        transitions = res.get("transitions_info", [])
        keys = res.get("local_key_segments", [])
        loops = res.get("loop_events", [])
        structures = res.get("structure_events", [])
        report = ["=" * 88]
        report.append(f" [ DJ SET ANALYSIS v28.0 LIBRARY REFERENCES - {filename} ]")
        report.append("=" * 88)
        report.append(f"• Duration           : {format_time(res['total_duration'])} ({res['total_duration']:.0f}s)")
        report.append(f"• Overall Key        : {res['camelot_key_str']}")
        report.append(f"• BPM span           : {res['min_bpm']:.1f} – {res['max_bpm']:.1f}")
        report.append(f"• Median BPM         : {res['overall_avg_bpm']:.1f}")
        report.append(f"• First / Last BPM   : {res['avg_bpm_A']:.1f} → {res['avg_bpm_B']:.1f}")
        report.append(f"• Tempo zones        : {len(segs)}")
        report.append(f"• Tempo transitions  : {len(tempo_changes)}")
        supported = np.mean(np.isfinite(res["bpm_detail"]["measured"])) * 100
        report.append(f"• Supported coverage : {supported:.1f}% (rhythm/confidence support, not calibrated probability)")
        reference = res["bpm_detail"].get("opening_reference_bpm")
        report.append(f"• Opening hint       : {reference if reference is not None else 'Auto (blank)'}; fades out by 90s")
        report.append("• BPM is a local periodicity estimate, not verified quarter-note timestamps.")
        report.append("• Detail CSV: raw periodicity / local BPM / support / opening hint.")
        report.append("• Tempo zones are persistent local states; tempo transitions are listed separately.")
        report.append(f"• Track transitions  : {len(transitions)}")
        report.append(f"• Local key sections : {len(keys)}")
        report.append(f"• Loop candidates    : {len(loops)}")
        report.append(f"• Major drops        : {sum(1 for e in structures if e['kind'] == 'DROP')}")

        report.append("\n• DJ LIBRARY REFERENCES (manual alignment; constant playback speed)")
        anchors = res.get("library_anchors", [])
        report.append(f"  - Aligned source segments: {len(anchors)}")
        if not anchors:
            report.append("  - No mix/source alignment supplied. Library BPM is not applied to this mix.")
        for a in anchors:
            report.append(f"  - {format_time(a['mix_start'])}–{format_time(a['mix_end'])}: "
                          f"{a['track']['title']} ({a['track']['source']}) "
                          f"source {a['source_start']:.3f}s / speed {a['speed']:.6f}")
        comparisons = res.get("library_rows", [])
        for state in ("agree", "half_double_candidate", "disagree", "no_audio_measurement", "no_library_tempo"):
            count = sum(r["comparison"] == state for r in comparisons)
            if count:
                report.append(f"  - {state}: {count} sample/segment comparisons")
        report.append("  - References do not overwrite audio BPM, key or transition detections.")
        report.append("  - Original key/cues/loops are library metadata, not performance evidence.")
        report.append("  - Phrase lines remain onset-based estimates; downbeats are not verified.")

        report.append("\n• MAJOR TEMPO ZONES (mix-focused)")
        if not segs:
            report.append("  - No stable tempo zones detected.")
        for i, z in enumerate(segs[:16], 1):
            jump = ""
            if z.get("jump_from") is not None and abs(z.get("jump_delta", 0.0)) >= 5.0:
                jump = f"  {z['jump_from']:.1f}→{z['bpm']:.1f} ({z['jump_kind']})"
            report.append(
                f"  [{i:02d}] {format_time(z['start'])}–{format_time(z['end'])}  "
                f"{z['bpm']:.1f} BPM  {z['duration']:.0f}s{jump}"
                + (f"  FAST/OCTAVE {z.get('octave_rescue_ratio', 0.0)*100:.0f}%" if z.get('octave_rescue_ratio', 0.0) >= 0.20 else "")
            )
        if len(segs) > 16:
            report.append(f"  ... {len(segs)-16} more zones omitted from text view")

        report.append("\n• TEMPO TRANSITIONS (persistent local BPM changes)")
        if not tempo_changes:
            report.append("  - No persistent tempo transitions detected.")
        for i, tr in enumerate(tempo_changes[:16], 1):
            span = (f"{format_time(tr['start'])}~{format_time(tr['end'])}"
                    if tr.get("duration", 0.0) > 0 else format_time(tr["time"]))
            report.append(
                f"  [{i:02d}] {span}  {tr['from_bpm']:.1f} → {tr['to_bpm']:.1f} BPM"
                f"  [{tr.get('kind', 'step')}]"
            )

        report.append("\n• TRACK TRANSITIONS / DJ MIX TECHNIQUE")
        if not transitions:
            report.append("  - No high-confidence transition candidates detected.")
        for e in transitions[:24]:
            report.append(
                f"  [{e['id']:02d}] {format_time(e['time'])}  {e['from_track']} -> {e['to_track']}  "
                f"conf {e['confidence']:.2f}  ~{e['bars']} bars ({e['raw_bars']:.1f})"
            )
            report.append(
                f"       blend {format_time(e['start'])}~{format_time(e['end'])} | "
                f"{e['bass_kind']} @ {format_time(e['bass_swap_time'])} | Key {e['key_from']}→{e['key_to']}"
            )

        report.append("\n• LOCAL KEY JOURNEY")
        if not keys:
            report.append("  - Local key unavailable.")
        for i, k in enumerate(keys[:30], 1):
            report.append(
                f"  [{i:02d}] {format_time(k['start'])}–{format_time(k['end'])}  "
                f"{k['key']} ({k['name']})  conf {k['confidence']:.2f}"
            )

        report.append("\n• MIX ENERGY")
        report.append("  - Overall energy envelope retained; BUILD/BREAKDOWN labels suppressed in Mix-Focus mode.")

        report.append("\n• LOOP CANDIDATES")
        for i, lp in enumerate(loops[:20], 1):
            report.append(
                f"  [{i:02d}] {format_time(lp['start'])}–{format_time(lp['end'])}  "
                f"{lp['beats']}-beat loop  conf {lp['confidence']:.2f}"
            )
        if not loops:
            report.append("  - No strong loop candidates detected.")

        report.append("=" * 88)
        return "\n".join(report)

    def generate_graph_summary(self, filename, res):
        """PNG/하단 그래픽용 짧은 요약. 긴 BPM Journey는 의도적으로 넣지 않는다."""
        segs = res.get("segments", [])
        tempo_changes = res.get("tempo_transitions", [])
        transitions = res.get("transitions_info", [])
        keys = res.get("local_key_segments", [])
        loops = res.get("loop_events", [])
        lines = ["=" * 74, f" [ DJ SET MIX-FOCUS SUMMARY - {filename} ]", "=" * 74]
        lines.append(f"Duration      : {format_time(res['total_duration'])}")
        lines.append(f"Tempo         : {res['min_bpm']:.1f}–{res['max_bpm']:.1f} BPM | median {res['overall_avg_bpm']:.1f}")
        lines.append(f"Tempo zones   : {len(segs)} | BPM changes {len(tempo_changes)} | First→Last {res['avg_bpm_A']:.1f}→{res['avg_bpm_B']:.1f}")
        lines.append(f"Transitions   : {len(transitions)} | Local keys {len(keys)} | Loop candidates {len(loops)}")
        if transitions:
            strong = sorted(transitions, key=lambda e: e.get("confidence", 0.0), reverse=True)[:4]
            strong = sorted(strong, key=lambda e: e["time"])
            lines.append("Key mix points: " + " / ".join(f"{format_time(e['time'])} ({e['confidence']:.2f})" for e in strong))
        lines.append("Tempo Detail CSV: measured_bpm is supported; holds/gaps are not measured tempo.")
        lines.append("=" * 74)
        return "\n".join(lines)

    def render_figure_with_report(self, filename, res, report_text):
        fig, ax = plt.subplots(
            8, 1,
            figsize=(13, 29),
            gridspec_kw={"height_ratios": [1.25, 1.0, 0.9, 1.0, 1.0, 1.0, 1.15, 1.0]},
            facecolor="#121212"
        )
        fig.suptitle(f"DJ Set Analysis v28.0 LIBRARY REFERENCES: {filename}", fontsize=14, color="#00E676", fontweight="bold", y=0.998)
        graph_summary = self.generate_graph_summary(filename, res)

        ax[0].set_facecolor("#181818")
        ax[0].axis("off")
        ax[0].text(
            0.01, 0.99, graph_summary, color="#00FFCC", fontfamily="monospace", fontsize=8.0,
            verticalalignment="top", horizontalalignment="left",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#121212", edgecolor="#00E676", alpha=0.9)
        )
        for a in ax[1:]:
            a.set_facecolor("#181818")
            a.tick_params(colors="#AAAAAA")
            a.xaxis.label.set_color("#AAAAAA")
            a.yaxis.label.set_color("#AAAAAA")

        # 1. 3-band waveform + transition blend regions
        ax[1].plot(res["stft_times"], res["low_band_norm"], color="#FF0055", alpha=0.85, linewidth=1.0, label="Bass / Low")
        ax[1].plot(res["stft_times"], res["mid_band_norm"], color="#00E676", alpha=0.55, linewidth=0.9, label="Mid")
        ax[1].plot(res["stft_times"], res["high_band_norm"], color="#00B0FF", alpha=0.45, linewidth=0.8, label="High")
        for e in res.get("transitions_info", []):
            ax[1].axvspan(e["start"], e["end"], color="#FFD700", alpha=0.14)
            ax[1].axvline(e["time"], color="#FFD700", linewidth=1.2)
        ax[1].set_title("1. 3-Band Waveform + Multi-Feature Track Transitions", color="#00E676", fontsize=11, fontweight="bold", loc="left")
        ax[1].legend(loc="upper right", facecolor="#121212", edgecolor="none")
        ax[1].grid(True, color="#252525", linestyle=":")

        # 2. Energy structure
        n_energy = min(len(res.get("energy_curve", [])), len(res["stft_times"]))
        if n_energy:
            ax[2].plot(res["stft_times"][:n_energy], res["energy_curve"][:n_energy], color="#FF3D00", linewidth=1.5, label="Energy Journey")
        ax[2].set_ylim(0, 1.05)
        ax[2].set_title("2. Overall Mix Energy Envelope", color="#00E676", fontsize=11, fontweight="bold", loc="left")
        ax[2].grid(True, color="#252525", linestyle=":")

        # 3. Transition confidence + phrase grid
        ts = np.asarray(res.get("transition_score", []), dtype=float)
        nt = min(len(ts), len(res["stft_times"]))
        if nt:
            ax[3].plot(res["stft_times"][:nt], ts[:nt], color="#FFD740", linewidth=1.3, label="Transition Confidence")
        for t in res.get("phrase_grid", []):
            ax[3].axvline(t, color="#455A64", alpha=0.35, linewidth=0.7)
        for e in res.get("transitions_info", []):
            ax[3].scatter([e["time"]], [e["confidence"]], s=24, color="#FF6D00")
            ax[3].text(e["time"], min(1.0, e["confidence"] + 0.06), f"~{e['bars']} bars", fontsize=7, color="#FFE082")
        ax[3].set_ylim(0, 1.08)
        ax[3].set_title("3. Transition Confidence + Estimated 8-Bar Phrase Grid", color="#00E676", fontsize=11, fontweight="bold", loc="left")
        ax[3].grid(True, color="#252525", linestyle=":")

        # 4. Local key journey as categorical lane
        key_segments = res.get("local_key_segments", [])
        key_order = []
        for k in key_segments:
            if k["key"] not in key_order:
                key_order.append(k["key"])
        key_y = {k: i for i, k in enumerate(key_order)}
        for k in key_segments:
            yv = key_y[k["key"]]
            ax[4].hlines(yv, k["start"], k["end"], linewidth=6, color="#E040FB")
            if k["end"] - k["start"] > 12:
                ax[4].text((k["start"] + k["end"]) / 2, yv + 0.08, k["key"], ha="center", fontsize=8, color="#F3E5F5")
        if key_order:
            ax[4].set_yticks(list(range(len(key_order))))
            ax[4].set_yticklabels(key_order)
            ax[4].set_ylim(-0.6, max(0.6, len(key_order) - 0.4))
        ax[4].set_title("4. Local Camelot Key Journey", color="#00E676", fontsize=11, fontweight="bold", loc="left")
        ax[4].grid(True, axis="x", color="#252525", linestyle=":")

        # 5. Loop periodicity + type labels
        lt = np.asarray(res.get("beat_sec_times", []), dtype=float)
        ls = np.asarray(res.get("loop_scores", []), dtype=float)
        nl = min(len(lt), len(ls))
        if nl:
            ax[5].plot(lt[:nl], ls[:nl], color="#FF9100", linewidth=1.2, label="Loop Similarity")
            ax[5].axhline(res.get("loop_threshold", 0.85), color="#FF1744", linestyle="--", alpha=0.7)
        for lp in res.get("loop_events", []):
            ax[5].axvspan(lp["start"], lp["end"], color="#00E5FF", alpha=0.18)
            ax[5].text(lp["start"], min(1.0, lp["confidence"] + 0.03), f"{lp['beats']} beat", fontsize=7, color="#80DEEA")
        ax[5].set_ylim(0, 1.05)
        ax[5].set_title("5. Loop Periodicity / 4·8·16·32 Beat Candidates", color="#00E676", fontsize=11, fontweight="bold", loc="left")
        ax[5].grid(True, color="#252525", linestyle=":")

        # 6. Supported local tempo, with uncertainty kept visible.
        _plot_local_bpm_axis(ax[6], res["bpm_detail"])

        # 7. EQ/Bass swap
        ax[7].plot(res["stft_times"], res["low_band_norm"], label="Low", color="#00B0FF", linewidth=1.3)
        ax[7].plot(res["stft_times"], res["mid_band_norm"], label="Mid", color="#FF9100", alpha=0.5)
        ax[7].plot(res["stft_times"], res["high_band_norm"], label="High", color="#00E676", alpha=0.5)
        for e in res.get("transitions_info", []):
            ax[7].axvline(e["bass_swap_time"], color="#76FF03", linestyle=":", linewidth=1.4)
            ax[7].text(e["bass_swap_time"], 1.02, e["bass_kind"], rotation=90, fontsize=6.5, color="#B2FF59", va="bottom")
        ax[7].set_title("7. Frequency Band Energy / Bass Swap & EQ Technique", color="#00E676", fontsize=11, fontweight="bold", loc="left")
        ax[7].set_xlabel("Time (seconds)", fontsize=11)
        ax[7].legend(loc="upper right", facecolor="#121212", edgecolor="none")
        ax[7].grid(True, color="#252525", linestyle=":")

        reference_groups = {}
        for row in res.get("library_rows", []):
            reference_groups.setdefault((row["library_file"], row["title"]), []).append(row)
        for (_, title), rows in reference_groups.items():
            valid = [r for r in rows if r["reference_mix_bpm"] is not None]
            if valid:
                ax[6].scatter([r["mix_time_sec"] for r in valid],
                              [r["reference_mix_bpm"] for r in valid], s=4,
                              color="#FF80AB", alpha=.7, label=f"Library ref: {title[:28]}")
        if reference_groups:
            ax[6].legend(loc="upper right", fontsize=7)
        plt.tight_layout(rect=[0, 0, 1, 0.995], pad=2.0)
        return fig

    def update_single_ui(self, res, report_text, fig):
        self.progress.stop()
        self.progress.pack_forget()
        self.btn_select.config(state=tk.NORMAL, bg="#00E676")
        filename = os.path.basename(res["file_path"])
        self.lbl_main_track.config(text=f"🎧 ANALYZED: {filename}", fg="#00E676")
        self.lbl_status.config(text="ANALYSIS COMPLETE & SAVED", fg="#00E676")

        self.txt_report.delete("1.0", tk.END)
        self.txt_report.insert(tk.END, report_text)

        if self.canvas_widget:
            self.canvas_widget.destroy()
        if self.toolbar:
            self.toolbar.destroy()

        canvas = FigureCanvasTkAgg(fig, master=self.scrollable_frame)
        canvas.draw()
        self.canvas_widget = canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.toolbar = NavigationToolbar2Tk(canvas, self.scrollable_frame)
        self.toolbar.update()

    def finish_batch_mode(self, output_dir, total_count):
        self.progress.stop()
        self.progress.pack_forget()
        self.btn_select.config(state=tk.NORMAL, bg="#00E676")
        self.lbl_status.config(text=f"BATCH COMPLETED ({total_count} FILES)", fg="#00E676")

        self.txt_report.delete("1.0", tk.END)
        self.txt_report.insert(
            tk.END,
            f"✅ BATCH ANALYSIS COMPLETED!\n"
            f"- Total files processed: {total_count}\n"
            f"- Output Folder: {output_dir}\n"
            f"- PNG + TXT report + CSV DJ timeline exported.\n"
        )
        messagebox.showinfo("배치 완료", f"총 {total_count}개 파일의 초고해상도 분석이 완료되었습니다.\n\n저장 경로:\n{output_dir}")

    def update_status(self, text):
        self.lbl_status.config(text=text, fg="#00E676")

    def show_error(self, err_msg):
        self.progress.stop()
        self.progress.pack_forget()
        self.btn_select.config(state=tk.NORMAL, bg="#00E676")
        self.lbl_main_track.config(text="ANALYSIS FAILED", fg="#FF1744")
        self.lbl_status.config(text="ERROR OCCURRED", fg="#FF1744")
        self.txt_report.delete("1.0", tk.END)
        self.txt_report.insert(tk.END, f"Error: {err_msg}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == '--library-audit':
        from dj_library import audit, library_summary
        tracks, errors = audit()
        with open(sys.argv[2], 'w', encoding='utf-8') as audit_file:
            json.dump(library_summary(tracks, errors), audit_file, ensure_ascii=False, indent=2)
    else:
        root = tk.Tk()
        app = DJAnalyzerApp(root)
        root.mainloop()
