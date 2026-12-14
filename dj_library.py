"""Read-only DJ library adapters and explicitly anchored mix references.

No database writes, automatic track identity claims, or inferred performance logs.
All times inside this module are seconds; Traktor milliseconds are converted once.
"""
from __future__ import annotations

import bisect
import csv
import json
import math
import os
from pathlib import Path
import struct
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET


def number(value, default=None):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def file_url(value):
    if value.startswith('file:'):
        parsed = urlparse(value)
        value = unquote(parsed.path)
        if parsed.netloc and parsed.netloc.lower() != 'localhost':
            value = '//' + parsed.netloc + value
        elif len(value) > 2 and value[0] == '/' and value[2] == ':':
            value = value[1:]
    return value.replace('/', os.sep)


def read_xml(path):
    # Export files need no DTD/entities. Reject them before parsing untrusted XML.
    data = Path(path).read_bytes()
    declaration_bytes = data.replace(b'\0', b'').upper()
    if b'<!DOCTYPE' in declaration_bytes or b'<!ENTITY' in declaration_bytes:
        raise ValueError('DTD/entity declarations are not supported')
    return ET.fromstring(data)


def read_nml(path):
    root = read_xml(path)
    if root.tag != 'NML':
        raise ValueError('Not a Traktor NML collection/playlist')
    tracks = []
    for i, entry in enumerate(root.findall('./COLLECTION/ENTRY')):
        loc = entry.find('LOCATION')
        if loc is None:
            continue
        folder = loc.get('DIR', '').replace('/:', '/')
        volume = loc.get('VOLUME', '')
        audio = file_url(volume + folder + loc.get('FILE', ''))
        tempo, key = entry.find('TEMPO'), entry.find('INFO')
        markers, cues = [], []
        for cue in entry.findall('CUE_V2'):
            t = number(cue.get('START'))
            if t is None:
                continue
            grid = cue.find('GRID')
            if cue.get('TYPE') == '4' and grid is not None:
                bpm = number(grid.get('BPM'))
                if bpm is not None and bpm > 0:
                    markers.append({'time': t / 1000, 'bpm': bpm})
            cues.append({'time': t / 1000, 'length': (number(cue.get('LEN'), 0) / 1000),
                         'type': cue.get('TYPE'), 'name': cue.get('NAME', '')})
        tracks.append({'id': f'{Path(path).resolve()}#{i}', 'source': 'Traktor NML',
                       'title': entry.get('TITLE', Path(audio).stem), 'artist': entry.get('ARTIST', ''),
                       'path': audio, 'bpm': number(tempo.get('BPM')) if tempo is not None else None,
                       'key': key.get('KEY', '') if key is not None else '',
                       'duration': number(key.get('PLAYTIME_FLOAT', key.get('PLAYTIME'))) if key is not None else None,
                       'grid': sorted(markers, key=lambda x: x['time']), 'beats': [],
                       'cues': cues, 'origin': str(path)})
    return tracks


def read_rekordbox_xml(path):
    root = read_xml(path)
    if root.tag != 'DJ_PLAYLISTS':
        raise ValueError('Not a rekordbox collection XML export')
    tracks = []
    for entry in root.findall('./COLLECTION/TRACK'):
        grid = []
        for tempo in entry.findall('TEMPO'):
            t, bpm = number(tempo.get('Inizio')), number(tempo.get('Bpm'))
            if t is not None and bpm is not None and bpm > 0:
                grid.append({'time': t, 'bpm': bpm, 'beat': number(tempo.get('Battito'))})
        cues = [{'time': number(c.get('Start')), 'end': number(c.get('End')),
                 'name': c.get('Name', ''), 'type': c.get('Type', '')}
                for c in entry.findall('POSITION_MARK') if number(c.get('Start')) is not None]
        audio = file_url(entry.get('Location', ''))
        tracks.append({'id': f'{Path(path).resolve()}#{entry.get("TrackID", len(tracks))}',
                       'source': 'rekordbox XML', 'title': entry.get('Name', Path(audio).stem),
                       'artist': entry.get('Artist', ''), 'path': audio,
                       'bpm': number(entry.get('AverageBpm')), 'key': entry.get('Tonality', ''),
                       'duration': number(entry.get('TotalTime')),
                       'grid': sorted(grid, key=lambda x: x['time']), 'beats': [],
                       'cues': cues, 'origin': str(path)})
    return tracks


def read_anlz(path):
    """Read PPTH/PQTZ from a PMAI .DAT; skip all unknown chunks by length.

    Extended cue/phrase formats are intentionally not guessed here.
    """
    data = Path(path).read_bytes()
    if len(data) < 12 or data[:4] != b'PMAI':
        raise ValueError('Not a PMAI analysis file')
    offset, total = struct.unpack_from('>II', data, 4)
    if not 12 <= offset <= total <= len(data):
        raise ValueError('Invalid PMAI header/length')
    audio, beats = '', []
    while offset < total:
        if offset + 12 > total:
            raise ValueError('Truncated ANLZ chunk')
        tag = data[offset:offset + 4]
        header, size = struct.unpack_from('>II', data, offset + 4)
        if not 12 <= header <= size or offset + size > total:
            raise ValueError('Invalid ANLZ chunk length')
        chunk = data[offset:offset + size]
        if tag == b'PPTH':
            if header < 16:
                raise ValueError('Invalid PPTH header')
            length = struct.unpack_from('>I', chunk, 12)[0]
            if length % 2 or header + length > size:
                raise ValueError('Invalid PPTH path length')
            audio = chunk[header:header + length].decode('utf-16-be').rstrip('\0')
        elif tag == b'PQTZ':
            if header < 24:
                raise ValueError('Invalid PQTZ header')
            count = struct.unpack_from('>I', chunk, 20)[0]
            if header + count * 8 > size:
                raise ValueError('Truncated PQTZ beats')
            for j in range(count):
                beat, tempo, millis = struct.unpack_from('>HHI', chunk, header + j * 8)
                if tempo <= 0 or not 1 <= beat <= 4:
                    raise ValueError('Invalid PQTZ tempo/beat')
                t = millis / 1000
                if beats and t <= beats[-1]['time']:
                    raise ValueError('Nonmonotonic PQTZ beat times')
                beats.append({'time': t, 'bpm': tempo / 100, 'beat': beat})
        offset += size
    if not audio:
        raise ValueError('ANLZ file has no audio path')
    audio = file_url(audio)
    bpms = sorted(b['bpm'] for b in beats)
    return {'id': str(Path(path).resolve()), 'source': 'rekordbox ANLZ',
            'title': Path(audio).stem, 'artist': '', 'path': audio,
            'bpm': bpms[len(bpms)//2] if bpms else None, 'key': '',
            'grid': [], 'beats': beats, 'cues': [], 'origin': str(path)}


def load_library(path):
    path = Path(path)
    errors, tracks = [], []
    if path.is_dir():
        for f in sorted(path.rglob('*.DAT')):
            try:
                tracks.append(read_anlz(f))
            except (OSError, ValueError, UnicodeError, struct.error) as exc:
                errors.append(f'{f}: {exc}')
    elif path.suffix.lower() == '.nml':
        tracks = read_nml(path)
    elif path.suffix.lower() == '.xml':
        tracks = read_rekordbox_xml(path)
    elif path.suffix.lower() == '.dat':
        tracks = [read_anlz(path)]
    else:
        raise ValueError('Choose NML, rekordbox XML, ANLZ DAT, or USBANLZ folder')
    return tracks, errors


def defaults():
    home = Path.home()
    ni = home / 'Documents' / 'Native Instruments'
    collections = sorted(ni.glob('Traktor */collection.nml'), key=lambda p: p.stat().st_mtime,
                         reverse=True) if ni.exists() else []
    rb = home / 'AppData/Roaming/Pioneer/rekordbox/share/PIONEER/USBANLZ'
    return collections[:1] + ([rb] if rb.exists() else [])


def tempo_at(track, source_time):
    points = track.get('beats') or track.get('grid') or []
    if points:
        index = bisect.bisect_right([p['time'] for p in points], source_time) - 1
        # Do not extrapolate recorded beat timestamps outside their coverage.
        if track.get('beats') and (index < 0 or source_time > points[-1]['time']):
            return None
        return points[max(0, index)]['bpm']
    bpm = number(track.get('bpm'))
    return bpm if bpm is not None and bpm > 0 else None


def validate_anchor(anchor):
    for field in ('mix_start', 'mix_end', 'source_start', 'speed'):
        value = number(anchor.get(field))
        if value is None:
            raise ValueError(f'{field}: enter a finite number')
        anchor[field] = value
    if not 0 <= anchor['mix_start'] < anchor['mix_end']:
        raise ValueError('Mix start must be >= 0 and less than mix end')
    if anchor['source_start'] < 0 or not .25 <= anchor['speed'] <= 4:
        raise ValueError('Source position must be >= 0; playback speed must be 0.25–4')
    source_duration = number(anchor.get('track', {}).get('duration'))
    source_end = anchor['source_start'] + (anchor['mix_end'] - anchor['mix_start']) * anchor['speed']
    if source_duration is not None and source_end > source_duration + .05:
        raise ValueError('Reference segment extends beyond the source audio duration')
    return anchor


def reference_rows(times, measured, anchors, duration):
    """Compare all overlapping decks separately; never overwrite audio measurements."""
    rows = []
    for a in anchors:
        validate_anchor(a)
        if a['mix_start'] >= duration or a['mix_end'] > duration + .01:
            raise ValueError('Reference segment extends outside this mix')
        track = a['track']
        for t, observed in zip(times, measured):
            if not a['mix_start'] <= t < a['mix_end']:
                continue
            source = a['source_start'] + (float(t) - a['mix_start']) * a['speed']
            original = tempo_at(track, source)
            expected = original * a['speed'] if original is not None else None
            observed = number(observed)
            delta = observed - expected if observed is not None and expected is not None else None
            state = 'no_audio_measurement' if observed is None else 'no_library_tempo'
            if delta is not None:
                tolerance = max(1.0, expected * .01)
                if abs(delta) <= tolerance:
                    state = 'agree'
                elif min(abs(observed * 2 - expected), abs(observed / 2 - expected)) <= tolerance:
                    state = 'half_double_candidate'
                else:
                    state = 'disagree'
            rows.append({'mix_time_sec': float(t), 'source_time_sec': source,
                         'title': track['title'], 'library': track['source'],
                         'original_bpm': original, 'speed_ratio': a['speed'],
                         'reference_mix_bpm': expected, 'audio_measured_bpm': observed,
                         'delta_bpm': delta, 'comparison': state,
                         'alignment': 'manual_constant_speed', 'original_key': track.get('key', ''),
                         'library_file': track['origin']})
    return rows


def mapped_beats(anchor):
    """Map real RB beat timestamps or locally generated NML/XML beat grids."""
    a = validate_anchor(anchor)
    track = a['track']
    lo = a['source_start']
    hi = lo + (a['mix_end'] - a['mix_start']) * a['speed']
    beats = track.get('beats') or []
    if beats:
        source = [p['time'] for p in beats if lo <= p['time'] < hi]
    else:
        source = []
        grid = track.get('grid') or []
        for i, point in enumerate(grid):
            period = 60 / point['bpm']
            # A first marker supplies phase both before and after its timestamp.
            left = lo if i == 0 else max(lo, point['time'])
            right = min(hi, grid[i + 1]['time'] if i + 1 < len(grid) else hi)
            count = max(0, math.ceil((right - point['time']) / period) -
                        math.ceil((left - point['time']) / period))
            if count > 1000000:
                raise ValueError('Reference grid too large')
            first = math.ceil((left - point['time']) / period)
            source.extend(point['time'] + (first + j) * period for j in range(count))
    return [a['mix_start'] + (t - lo) / a['speed'] for t in source]


def export_csv(path, rows, fields=None):
    fields = fields or (list(rows[0]) if rows else ['mix_time_sec', 'comparison'])
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit(paths=None):
    tracks, errors = [], []
    for path in paths or defaults():
        imported, warnings = load_library(path)
        tracks.extend(imported)
        errors.extend(warnings)
    return tracks, errors


def library_summary(tracks, errors):
    summary = {'version': '28.0.1', 'tracks': len(tracks), 'sources': {}, 'errors': errors}
    for t in tracks:
        counts = summary['sources'].setdefault(t['source'], {'tracks': 0, 'tempo': 0, 'grid': 0,
                                                             'known_duration': 0})
        counts['tracks'] += 1
        counts['tempo'] += int(bool(t['bpm']))
        counts['grid'] += int(bool(t['grid'] or t['beats']))
        counts['known_duration'] += int(number(t.get('duration')) is not None)
    return summary


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='*')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    tracks, errors = audit(args.paths)
    summary = library_summary(tracks, errors)
    Path(args.output).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))
