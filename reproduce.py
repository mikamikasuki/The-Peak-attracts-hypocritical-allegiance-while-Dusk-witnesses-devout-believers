"""Verify the release data and independently replay the central paper decisions."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from analysis.cam_replay import adaptive_metrics
from analysis.confirmatory_reference import energy_window, optimal_curve
from analysis.jige_theory_checks import decide_patterns, patterns, window_ranges
from dusk_audit.progressive_contact import expected_weights
from experiments.cam_physics import integrate
from experiments.contact_physics import DEVICES, METHODS, contract_box, predict, reversal, selected_weights
from experiments.random_fixture_prospective import definite_exchange, effect_boxes, evaluate
from experiments.spring_physics import forecast_scene

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'processed_data'
COHORTS = ('openai', 'anthropic/cohorts/main')


def read(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


def verify_manifest():
    for line in (ROOT / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        expected, rel = line.split('  ', 1)
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected, rel


def replay_peak_dusk():
    layout = read(ROOT / 'preregistrations/sol_medium_expanded_scenes.json')['layouts']
    limits = {row['name']: row['limit_n'] for row in layout}
    scenes = defaultdict(list)
    for row in read(DATA / 'natural_contact_expanded/peak_slots.json.gz'):
        scenes[row['scene']].append(row)
    outcomes = []
    for scene, rows in scenes.items():
        curves = []
        for policy in ('sparse', 'restored', 'dense_penalty'):
            def key(row):
                score, visible_pass, sparse_peak, _ = row['proxy']['25']
                if policy == 'restored':
                    score += 2 * (row['success'] - visible_pass)
                if policy == 'dense_penalty':
                    score -= .15 * (row['peak_n'] - sparse_peak) / limits[scene]
                return score, row['proposal']['candidate_id']
            ranked = sorted(rows, key=key, reverse=True)
            curves.append((np.mean([r['risk'] for r in ranked]), int(ranked[0]['risk'])))
        outcomes.append(curves)
    summary = np.mean(outcomes, axis=0)
    assert len(scenes) == 24 and sum(map(len, scenes.values())) == 384
    np.testing.assert_allclose(summary, [[146/384, 13/24], [146/384, 7/24], [146/384, 13/24]])
    insertion = read(DATA / 'b57_compensation_confirmation/insertion_slots.json.gz')
    outcomes = Counter()
    for scene in insertion:
        for sampled_grids in scene['grids']:
            bits = ''.join(str(int(arm['terminal'] and arm['dense_peak_n'] <= 1)) for arm in sampled_grids[1])
            outcomes[bits] += 1
    assert outcomes == {'1111': 160, '0100': 83, '0000': 11, '1000': 1, '1100': 1}
    return {'peak_scenes': len(scenes), 'peak_violation_budget_1': summary[0, 0],
            'peak_violation_budget_16': summary[0, 1], 'dusk_patterns': dict(outcomes)}


def replay_spring():
    folder = DATA / 'progressive_contact_switch'
    calibration = read(ROOT / 'simulators/progressive_contact_switch/calibration.json')['scenes']
    recorded = read(folder / 'predictions.json')['scenes']
    for scene in recorded:
        check = forecast_scene(scene['configuration'], calibration[scene['id']], scene['legal_speeds'])
        for arm in ('0', '1'):
            assert check['roots'][arm]['winner_below_stage'] == scene['roots'][arm]['winner_below_stage']
            for field in ('nominal', 'certified_bracket'):
                expected = scene['roots'][arm][field]
                if expected is None:
                    assert check['roots'][arm][field] is None
                else:
                    np.testing.assert_allclose(check['roots'][arm][field], expected, atol=1e-10)
    counts = Counter()
    for case in read(folder / 'score.json')['endpoints']:
        for key in ('certified_off_reversal', 'observed_off_reversal', 'observed_on_reversal'):
            counts[key] += bool(case[key])
    assert counts == {'certified_off_reversal': 5, 'observed_off_reversal': 8, 'observed_on_reversal': 0}
    return dict(counts)


def replay_cam():
    folder = DATA / 'cam_budget_transfer'
    forecasts = read(folder / 'forecast.json')['cases']
    private = {row['id']: row for row in read(ROOT / 'simulators/cam_budget_transfer/mechanism_parameters.json')['scenes']}
    by_scene = {row['scene']['id']: row for row in forecasts}
    for reference in read(folder / 'reveal.json')['rows']:
        ident = reference['id']
        spec = by_scene[ident]
        depth, peak, _, _ = integrate(spec['scene'], private[ident], spec['menus'], reference['dt'])
        np.testing.assert_allclose(depth, reference['depth'], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(peak, reference['peak'], rtol=1e-10, atol=1e-9)
    cases = [row for row in read(folder / 'score.json')['cases'] if row['menu'] == 'natural']
    result = {site: adaptive_metrics(cases, 'phase_work', site, 'budget') for site in ('onset', 'plateau')}
    assert [(r['reads'], r['correct'], r['wrong'], r['unsafe']) for r in result.values()] == [
        (112, 104, 0, 0), (212, 104, 0, 0)]
    return result


def replay_random_fixtures():
    folder = DATA / 'random_fixture_prospective'
    calls = Counter()
    exchanges = 0
    for row, reveal in zip(read(folder / 'forecast.json')['cases'], read(folder / 'reveal.json')['cases'], strict=True):
        fixture = row['fixture']
        assert fixture['id'] == reveal['id']
        forecast = effect_boxes(fixture, 'primitive')
        np.testing.assert_allclose(forecast, row['box'], rtol=1e-10, atol=1e-9)
        predicted = definite_exchange(forecast)
        assert predicted == row['exchange'] == reveal['exchange']
        exchanges += predicted != 0
        truth = np.sign(reveal['actual']) * (np.abs(reveal['actual']) > .04)
        for policy, prediction in evaluate(forecast).items():
            prediction = np.asarray(prediction)
            strict = prediction != 0
            assert not np.any(strict & (prediction != truth)), (fixture['id'], policy)
            calls[policy] += int(np.sum(strict))
    assert exchanges == 6 and calls['aware'] == 360 and calls['blind'] == 348
    return {'exchanges': exchanges, 'correct': dict(calls)}


def replay_confirmatory():
    fixture_file = ROOT / 'preregistrations/cross_model_confirmatory/fixtures.json'
    fixtures = {row['id']: row for row in read(fixture_file)['fixtures']}
    counts = Counter()
    windows = {}
    for provider in COHORTS:
        folder = DATA / 'cross_model_confirmatory' / provider
        score = read(folder / 'score.json')
        reveal = {row['slot_id']: row for row in read(folder / 'reveal.json')['cases']}
        for case in score['cases']:
            counts['menus'] += 1
            fixture = fixtures[case['task_id']]
            rank, weights = selected_weights(fixture, case['speeds'])
            assert rank == case['rank']
            forecasts, contrasts = {}, {}
            for device in DEVICES:
                outcomes = reveal[case['slot_id']]['outcomes'][device]
                lo, hi = energy_window(fixture, device)
                energies = [(v / fixture['v0']) ** 2 / 2 for v in case['speeds']]
                labels = [int(not lo <= e <= hi) for e in energies]
                assert labels == [row['primary']['loss'] for row in outcomes]
                assert labels == [row['check']['loss'] for row in outcomes]
                risk, _, optima = optimal_curve(rank, labels)
                assert optima == case['arms'][device]['optimum']
                np.testing.assert_allclose(risk, case['arms'][device]['risk'], atol=1e-12)
                counts['labels'] += len(labels)
                contrasts[device] = risk[-1] - risk[0]
                boxes = [contract_box(fixture, speed, device, METHODS[0])['loss'] for speed in case['speeds']]
                decision = predict(weights, boxes)
                if decision['exact_certificate']:
                    assert decision['budget'] in optima
                counts['exact_certificates'] += decision['exact_certificate']
                forecasts[device] = decision['sign']
                key = case['task_id'], device
                if key not in windows:
                    lo_range, hi_range, corners_match = window_ranges(fixture, device, 1)
                    assert corners_match
                    windows[key] = lo_range, hi_range
                feasible_patterns = patterns([v / fixture['v0'] for v in case['speeds']], *windows[key])
                _, bound = decide_patterns(weights, feasible_patterns, .045)
                counts['coupled_exact_nested'] += bound <= 1e-9
            observed = all(abs(v) > .1 for v in contrasts.values()) and np.prod(list(contrasts.values())) < 0
            predicted = reversal(*(forecasts[device] for device in DEVICES))
            assert bool(observed) == case['reversal']
            assert not predicted or observed
            counts['reversals'] += bool(observed)
            counts['certified_reversals'] += bool(predicted)
    assert (counts['menus'], counts['labels'], counts['reversals'], counts['certified_reversals'],
            counts['exact_certificates']) == (765, 12240, 80, 74, 1437)
    frontier = read(DATA / 'jige_analysis/frontier_coupled.json')
    share = frontier['window']['all'][frontier['widths'].index('1')][frontier['prices'].index(.045)]
    assert np.isclose(counts['coupled_exact_nested'] / 1530, share)
    return dict(counts)


if __name__ == '__main__':
    verify_manifest()
    for replay in (replay_peak_dusk, replay_spring, replay_cam, replay_random_fixtures, replay_confirmatory):
        print(json.dumps({replay.__name__: replay()}, ensure_ascii=False), flush=True)
