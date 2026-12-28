"""The Mixture-of-Depths (#14), StableMoE router-freeze and multi-token-prediction (#16) results: every verdict is recomputed here from
results/full/run_*.json with plain numpy (not with tools/export_phase2.py), and the README sections, guide pages, glossary, concept map and
page data are checked against it."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import export_phase2  # noqa: E402

pytestmark = pytest.mark.unit
R = ROOT / 'results' / 'full'
S = ('', '-s1')
MOD = [a + s for a in ('mod-c125', 'mod-moe-c125', 'mod-fm-dense', 'mod-fm-moe') for s in S] + ['mod-ref-dense-s1']
STABLE = [a + s for a in ('stable-ctl', 'stable-f6m', 'stable-f15m') for s in S]
MTP = [a + s for a in ('mtp-d1', 'mtp-d2', 'mtp-d1-w01') for s in S]
WAVE = MOD + STABLE + MTP
H200 = {'mod-ref-dense-s1', 'mod-fm-dense', 'mod-fm-dense-s1', 'mod-fm-moe', 'stable-f6m', 'stable-f6m-s1'}


def run(n):
    return json.loads((R / f'run_{n}.json').read_text())


def val(n):
    return run(n)['final_val']


def word(d0, d1):
    """The two-seed pass rule, written out again here."""
    if d0 > 0.09 and d1 > 0.09:
        return 'loses'
    if d0 < -0.09 and d1 < -0.09:
        return 'wins'
    return 'inconclusive'


def delta(arm, base):
    """arm and base are (seed-0 run, seed-1 run); a plain string means the run and its -s1 twin."""
    a = arm if isinstance(arm, tuple) else (arm, arm + '-s1')
    b = base if isinstance(base, tuple) else (base, base + '-s1')
    return [val(a[0]) - val(b[0]), val(a[1]) - val(b[1])]


@pytest.fixture(scope='module')
def P():
    return json.loads((ROOT / 'docs' / 'phase2.json').read_text())


def test_the_wave_is_21_runs_15_on_an_h100_6_on_an_h200_with_logs_and_no_divergence():
    assert len(WAVE) == 21
    for n in WAVE:
        d = run(n)
        assert ('H200' in d['gpu']) == (n in H200) and d['gpu'].startswith(('NVIDIA H100', 'NVIDIA H200')), n
        assert not d['diverged'] and d['torch'] == '2.8.0+cu128'
        assert (ROOT / 'logs' / 'full' / f'{n}.jsonl').exists() and (ROOT / 'logs' / 'full' / f'{n}.log').exists()
    for n in WAVE:
        if n not in ('mod-fm-dense', 'mod-fm-dense-s1', 'mod-fm-moe', 'mod-fm-moe-s1'):
            assert run(n)['cfg']['tokens'] == 30_000_000 and run(n)['steps'] == 915, n
    assert sum('H200' in run(n)['gpu'] for n in WAVE) == 6


def test_costs_are_the_logged_sums_and_the_published_totals_are_untouched(P):
    cost = lambda ns: sum(run(n)['cost_usd'] for n in ns)  # noqa: E731
    assert cost(WAVE) == pytest.approx(8.681724713124169, abs=1e-9)
    assert (P['cost']['mod']['cost_usd'], P['cost']['stablemoe']['cost_usd'], P['cost']['mtp']['cost_usd']) == pytest.approx((cost(MOD), cost(STABLE), cost(MTP)), abs=1e-5)
    assert P['cost']['wave2']['cost_usd'] == pytest.approx(cost(WAVE), abs=1e-5) and P['cost']['wave2']['runs'] == 21 and P['cost']['wave2']['h200_runs'] == 6
    assert [P['cost'][k]['runs'] for k in ('mod', 'stablemoe', 'mtp')] == [9, 6, 6]
    assert P['cost']['runs'] == 51                                                     # the phase-2a total is untouched
    assert P['checks']['runs']['total'] == len(list(R.glob('run_*.json'))) == 160 and P['checks']['runs']['main_study'] == 136
    assert round(sum(run(n)['wall_s'] for n in H200)) == round(P['cost']['wave2']['h200_wall_s']) == 1524


def test_the_published_seed_noise_is_unchanged_and_the_wave_is_listed_apart(P):
    n = P['noise']
    assert n['sigma'] == pytest.approx(0.028998, abs=1e-6) and n['summary']['horizon30m']['n'] == 29 and n['logged_runs_h100_30m'] == 66
    pairs = {p['name']: p['d'] for p in n['wave2_pairs']}
    assert set(pairs) == {'mod-c125', 'mod-moe-c125', 'mod-fm-dense', 'mod-fm-moe', 'stable-ctl', 'stable-f6m', 'stable-f15m', 'mtp-d1', 'mtp-d2', 'mtp-d1-w01'}
    assert all(pairs[k] == pytest.approx(val(k + '-s1') - val(k), abs=1e-5) for k in pairs)
    assert sorted(k for k, d in pairs.items() if abs(d) > 0.09) == ['mod-fm-moe', 'stable-f6m']        # the two pairs above 0.09
    assert pairs['mod-fm-moe'] == pytest.approx(-0.174488, abs=1e-6) and pairs['stable-f6m'] == pytest.approx(0.127532, abs=1e-6)
    d30 = [p['d'] for p in n['pairs'] if p['tokens_m'] < 40] + [p['d'] for p in n['wave_pairs']] + [d for k, d in pairs.items() if not k.startswith('mod-fm')]
    assert len(d30) == 42 == n['n30_with_all_waves']
    assert n['sigma_with_all_waves'] == pytest.approx(np.sqrt(np.mean(np.square(d30) / 2)), abs=1e-6) and round(n['sigma_with_all_waves'], 3) == 0.033
    own = [d for k, d in pairs.items() if not k.startswith('mod-fm')]
    assert len(own) == 8 == n['n30_wave2'] and n['sigma_wave2_30m'] == pytest.approx(np.sqrt(np.mean(np.square(own) / 2)), abs=1e-6) and round(n['sigma_wave2_30m'], 3) == 0.043
    assert n['sigma_with_wave'] == pytest.approx(0.030, abs=5e-4) and n['n30_with_wave'] == 34       # the expert-choice figure is as published


def test_one_change_each_the_configs_differ_where_the_pages_say():
    cfg = lambda n: run(n)['cfg']  # noqa: E731
    ctl = cfg('stable-ctl')
    assert ctl['track_churn'] is True and ctl['router_freeze_tokens'] == 0 and ctl['mtp_depth'] == 0 and ctl['balance'] == 'bias' and ctl['seq_aux'] == 0.0
    for n, kw in (('stable-f6m', dict(router_freeze_tokens=6_000_000)), ('stable-f15m', dict(router_freeze_tokens=15_000_000)),
                  ('mtp-d1', dict(mtp_depth=1, mtp_ce_chunk=4096)), ('mtp-d2', dict(mtp_depth=2, mtp_ce_chunk=4096)),
                  ('mtp-d1-w01', dict(mtp_depth=1, mtp_weight=0.1, mtp_ce_chunk=4096))):
        for sfx in S:
            a, b = cfg(n + sfx), cfg('stable-ctl' + sfx)
            diff = {k for k in a if k not in ('name', 'save') and a[k] != b[k]}
            assert diff == set(kw), (n, diff)
            assert all(a[k] == v for k, v in kw.items())
    assert cfg('stable-f6m')['router_freeze_bias'] is True                               # the sign bias is frozen with the router
    # the control and bal-bias differ in track_churn alone among the keys both files have (the older file lacks the newer keys)
    a, b = cfg('stable-ctl'), cfg('bal-bias')
    assert {k for k in b if k not in ('name', 'save') and a.get(k) != b[k]} == set()
    assert a['track_churn'] is True and 'track_churn' not in b
    m, d = cfg('mod-c125'), cfg('mod-moe-c125')
    assert (m['mod_capacity'], m['mod_every'], m['mod_eval'], m['ffn']) == (0.125, 2, 'predictor', 'dense')
    assert (d['mod_capacity'], d['mod_every'], d['mod_eval'], d['ffn'], d['n_experts'], d['top_k']) == (0.125, 2, 'predictor', 'moe', 64, 8)
    assert cfg('mod-fm-dense')['mod_capacity'] == cfg('mod-fm-moe')['mod_capacity'] == 0.0 == cfg('mod-ref-dense-s1')['mod_capacity']
    from moelab.arms import mod as arms_mod
    assert (run('mod-fm-dense')['cfg']['tokens'], run('mod-fm-moe')['cfg']['tokens']) == (arms_mod.flop_matched_tokens(False), arms_mod.flop_matched_tokens(True)) == (21_757_952, 21_692_416)


PAIRS_MOD = {'dense_fm': (('mod-c125', 'mod-c125-s1'), ('mod-fm-dense', 'mod-fm-dense-s1'), 'wins'), 'moe_fm': (('mod-moe-c125', 'mod-moe-c125-s1'), ('mod-fm-moe', 'mod-fm-moe-s1'), 'wins'),
             'dense_eq': (('mod-c125', 'mod-c125-s1'), ('bal-dense', 'mod-ref-dense-s1'), 'inconclusive'),
             'moe_eq': (('mod-moe-c125', 'mod-moe-c125-s1'), ('bal-bias-seq', 'bal-bias-seq-s1'), 'inconclusive'),
             'moe_vs_bias': (('mod-moe-c125', 'mod-moe-c125-s1'), ('bal-bias', 'bal-bias-s1'), 'inconclusive')}


@pytest.mark.parametrize('key', sorted(PAIRS_MOD))
def test_mod_loss_verdicts_recomputed(P, key):
    arm, base, want = PAIRS_MOD[key]
    d = delta(arm, base)
    assert word(*d) == want == P['mod']['pairs'][key]['loss_verdict']
    assert P['mod']['pairs'][key]['dval'] == pytest.approx(d, abs=2e-6)


PAIRS_STABLE = {'f6m_vs_ctl': ('stable-f6m', 'stable-ctl'), 'f15m_vs_ctl': ('stable-f15m', 'stable-ctl'), 'f6m_vs_bias': ('stable-f6m', 'bal-bias'),
                'f15m_vs_bias': ('stable-f15m', 'bal-bias'), 'ctl_vs_bias': ('stable-ctl', 'bal-bias')}


@pytest.mark.parametrize('key', sorted(PAIRS_STABLE))
def test_stablemoe_loss_verdicts_recomputed_and_all_inconclusive(P, key):
    arm, base = PAIRS_STABLE[key]
    d = delta(arm, base)
    assert word(*d) == 'inconclusive' == P['stablemoe']['pairs'][key]['loss_verdict']
    assert P['stablemoe']['pairs'][key]['dval'] == pytest.approx(d, abs=2e-6)


@pytest.mark.parametrize('arm', ['mtp-d1', 'mtp-d2', 'mtp-d1-w01'])
def test_mtp_loss_verdicts_recomputed_and_all_inconclusive(P, arm):
    for base, key in (('stable-ctl', f'{arm}_vs_ctl'), ('bal-bias', f'{arm}_vs_bias')):
        d = delta(arm, base)
        assert word(*d) == 'inconclusive' == P['mtp']['pairs'][key]['loss_verdict']
        assert P['mtp']['pairs'][key]['dval'] == pytest.approx(d, abs=2e-6)
    vs = delta(arm, 'stable-ctl')
    assert all(x < 0 for x in vs) and max(abs(x) for x in vs) < 0.103                    # lower than the control on both seeds, only mtp-d1 seed 0 clears 0.09
    assert sum(abs(x) > 0.09 for a in ('mtp-d1', 'mtp-d2', 'mtp-d1-w01') for x in delta(a, 'stable-ctl')) == 1
    assert max(abs(x) for x in delta(arm, 'bal-bias')) < 0.062


def test_the_named_numbers_say_what_the_pages_say():
    f = lambda d: [round(round(x, 6), 3) for x in d]  # noqa: E731                       # rounded as the exporter does (6 places, then 3)
    assert f(delta('mod-c125', 'mod-fm-dense')) == [-0.282, -0.282] and f(delta('mod-moe-c125', 'mod-fm-moe')) == [-0.470, -0.253]
    assert f(delta('mod-c125', ('bal-dense', 'mod-ref-dense-s1'))) == [0.016, 0.056] and f(delta('mod-moe-c125', 'bal-bias-seq')) == [-0.022, -0.008]
    assert f(delta('stable-f6m', 'stable-ctl')) == [-0.039, 0.133] and f(delta('stable-f15m', 'stable-ctl')) == [-0.053, 0.027]
    assert f(delta('stable-f6m', 'bal-bias')) == [0.061, 0.198] and f(delta('stable-f15m', 'bal-bias')) == [0.047, 0.092]
    assert f(delta('stable-ctl', 'bal-bias')) == [0.100, 0.065]
    assert f(delta('mtp-d1', 'stable-ctl')) == [-0.102, -0.049] and f(delta('mtp-d2', 'stable-ctl')) == [-0.039, -0.068] and f(delta('mtp-d1-w01', 'stable-ctl')) == [-0.065, -0.067]
    assert f(delta('mtp-d2', 'mtp-d1')) == [0.062, -0.019] and f(delta('mtp-d1-w01', 'mtp-d1')) == [0.037, -0.017]
    # the tokens effect alone: the FLOP-matched references against their equal-token twins
    assert f(delta('mod-fm-dense', ('bal-dense', 'mod-ref-dense-s1'))) == [0.299, 0.337] and f(delta('mod-fm-moe', 'bal-bias-seq')) == [0.448, 0.245]
    assert round(val('mod-fm-moe-s1') - val('mod-fm-moe'), 3) == -0.174


def test_mod_flops_speed_memory_and_the_causal_evaluation(P):
    c = lambda n: run(n)['counts']['flops_per_token']  # noqa: E731
    assert round(1 - c('mod-c125') / c('mod-fm-dense'), 3) == 0.274 and round(1 - c('mod-moe-c125') / c('mod-fm-moe'), 3) == 0.275
    assert round(1 / (c('mod-c125') / c('mod-fm-dense')), 2) == 1.38
    ts = lambda n: run(n)['tok_per_s']  # noqa: E731
    assert [round(ts('mod-c125') / ts('bal-dense'), 2), round(ts('mod-c125-s1') / ts('mod-ref-dense-s1'), 2)] == [1.22, 1.03]
    assert [round(ts('mod-moe-c125') / ts('bal-bias-seq'), 2), round(ts('mod-moe-c125-s1') / ts('bal-bias-seq-s1'), 2)] == [1.29, 1.33]
    assert all(r < 2 for k in ('dense_eq', 'moe_eq') for r in P['mod']['pairs'][k]['tok_s_ratio'])     # the 2x rule is not met
    assert 'H200' in run('mod-ref-dense-s1')['gpu'] and 'H100' in run('bal-dense')['gpu']              # the seed-1 dense reference ran on another card
    gib = lambda n: run(n)['peak_mem_bytes'] / 2 ** 30  # noqa: E731
    assert [round(gib(n), 1) for n in ('mod-c125', 'bal-dense', 'mod-moe-c125', 'bal-bias-seq')] == [24.5, 26.9, 42.8, 55.6]
    for n in ('mod-c125', 'mod-c125-s1', 'mod-moe-c125', 'mod-moe-c125-s1'):
        m = run(n)['evals']['mod'][-1]
        assert abs(m['predictor']['val'] - m['topk']['val']) < 0.00013 and abs(m['threshold']['val'] - m['topk']['val']) < 0.00013 and m['predictor']['val'] == pytest.approx(val(n), abs=1e-5)
        assert 0.11 < m['predictor']['frac'] < 0.12 and 0.75 < m['predictor']['recall'] < 0.86 and 0.84 < m['predictor']['precision'] < 0.91
        assert P['mod']['mod_stats'][n]['predictor_minus_topk'] == pytest.approx(m['predictor']['val'] - m['topk']['val'], abs=2e-6)
    mv = lambda n: float(np.mean(run(n)['curve']['maxvio'][-20:]))  # noqa: E731
    assert [round(mv(n), 3) for n in ('mod-moe-c125', 'mod-moe-c125-s1', 'bal-bias-seq', 'bal-bias-seq-s1')] == [0.633, 0.450, 0.526, 0.495]
    assert all(run(n)['curve']['dead'][-1] == 0 for n in ('mod-moe-c125', 'mod-moe-c125-s1', 'bal-bias-seq', 'bal-bias-seq-s1'))
    assert not P['mod']['pairs']['moe_eq']['maxvio']['counts']


def post_freeze_slot(n, freeze_tokens):
    """Mean of the layer-averaged slot fluctuation over the probes whose whole interval lies after the freeze step, and the same for the control."""
    d = run(n)
    tps = d['tokens_per_step']
    step = -(-freeze_tokens // tps)
    idx = [i for i, t in enumerate(d['evals']['tokens']) if t > step * tps]
    slot = lambda r, i: float(np.mean(r['evals']['churn_slot'][i]))  # noqa: E731
    ctl = run(n.replace('stable-f6m', 'stable-ctl').replace('stable-f15m', 'stable-ctl'))
    return np.mean([slot(d, i) for i in idx]), np.mean([slot(ctl, i) for i in idx]), len(idx), step


def test_freeze_fluctuation_is_lower_but_under_2x_and_the_early_freeze_loses_on_balance(P):
    for arm, ft, ratios, probes in (('stable-f6m', 6_000_000, [1.72, 1.70], 16), ('stable-f15m', 15_000_000, [1.41, 1.36], 10)):
        got = []
        for sfx in S:
            a, c, n, step = post_freeze_slot(arm + sfx, ft)
            assert n == probes and step == (184 if ft == 6_000_000 else 458)
            got.append(c / a)
        assert [round(x, 2) for x in got] == ratios and all(x < 2 for x in got)
        blk = P['stablemoe']['freeze'][arm]['ratio']['slot']
        assert blk['ratio'] == pytest.approx(got, abs=2e-5) and not blk['counts']      # the exporter divides means rounded to 6 places
    mv = lambda n: float(np.mean(run(n)['curve']['maxvio'][-20:]))  # noqa: E731
    f6, ctl, f15 = [mv('stable-f6m'), mv('stable-f6m-s1')], [mv('stable-ctl'), mv('stable-ctl-s1')], [mv('stable-f15m'), mv('stable-f15m-s1')]
    assert [round(x, 3) for x in f6] == [3.584, 3.572] and [round(x, 3) for x in ctl] == [0.766, 1.432]
    assert all(c / a <= 0.5 for a, c in zip(f6, ctl))                                      # at least 2x worse on both seeds: loses
    assert not all(c / a <= 0.5 for a, c in zip(f15, ctl)) and round(ctl[1] / f15[1], 2) == 0.81                      # f15m: seed 1 is under 2x
    assert P['stablemoe']['pairs']['f6m_vs_ctl']['maxvio']['direction'] == 'higher' and P['stablemoe']['pairs']['f15m_vs_ctl']['maxvio']['direction'] == 'none'
    for arm, sfx, want in (('stable-f6m', '', (5.16, 50)), ('stable-f6m', '-s1', (5.23, 73))):
        c = run(arm + sfx)['curve']
        i = max(j for j, t in enumerate(c['tokens']) if t <= 184 * 32768)
        assert (round(c['maxvio'][i], 2), c['dead'][i]) == want
    assert [run(n)['curve']['dead'][-1] for n in ('stable-f6m', 'stable-f6m-s1', 'stable-f15m', 'stable-f15m-s1', 'stable-ctl', 'stable-ctl-s1')] == [7, 0, 0, 0, 2, 2]


def test_mtp_costs_and_head_loss(P):
    fl = {n: run(n)['counts'] for n in ('stable-ctl', 'mtp-d1', 'mtp-d2', 'mtp-d1-w01')}
    base = fl['stable-ctl']['flops_per_token']
    assert [round(fl[n]['flops_per_token_train'] / base - 1, 3) for n in ('mtp-d1', 'mtp-d2', 'mtp-d1-w01')] == [0.569, 1.138, 0.569]
    assert [fl[n]['mtp'] for n in ('mtp-d1', 'mtp-d2')] == [2_066_304, 4_132_608]
    ts = lambda n: run(n)['tok_per_s']  # noqa: E731
    r = lambda a: [round(ts(a) / ts('stable-ctl'), 2), round(ts(a + '-s1') / ts('stable-ctl-s1'), 2)]  # noqa: E731
    assert r('mtp-d1') == [1.03, 1.01] and r('mtp-d2') == [0.93, 0.84] and r('mtp-d1-w01') == [0.74, 0.77]
    assert run('mtp-d1')['cfg']['mtp_depth'] == 1 and run('mtp-d1-w01')['cfg']['mtp_weight'] == 0.1
    gib = [run(n)['peak_mem_bytes'] / 2 ** 30 for n in MTP]
    assert round(min(gib), 1) == 55.2 and round(max(gib), 1) == 58.9
    head = [float(np.mean(run(n)['curve']['mtp'][-20:])) - float(np.mean(run(n)['curve']['loss'][-20:])) for n in MTP]
    assert 0.04 < min(head) and max(head) < 0.13
    assert P['mtp']['flops']['increase']['mtp-d1'] == pytest.approx(0.568915, abs=1e-6) and P['mtp']['all_below_ctl'] is True
    mv = lambda n: float(np.mean(run(n)['curve']['maxvio'][-20:]))  # noqa: E731
    for a in ('mtp-d1', 'mtp-d2', 'mtp-d1-w01'):
        assert not all(mv('stable-ctl' + s) / mv(a + s) >= 2 or mv('stable-ctl' + s) / mv(a + s) <= 0.5 for s in S)                      # no 2x change on both seeds


def test_scoreboard_rows_and_words(P):
    sb = {r['id']: r for r in P['scoreboard']}
    want = {'mod-dense-fm': 'wins', 'mod-moe-fm': 'wins', 'mod-dense-eq': 'inconclusive', 'mod-moe-eq': 'inconclusive', 'mod-speed': 'inconclusive',
            'stable-f6m': 'inconclusive', 'stable-f15m': 'inconclusive', 'stable-churn': 'inconclusive', 'stable-balance': 'loses',
            'mtp-d1': 'inconclusive', 'mtp-d2': 'inconclusive', 'mtp-d1-w01': 'inconclusive'}
    assert {k: sb[k]['verdict'] for k in want} == want
    assert [r['id'] for r in P['scoreboard'] if r['issue'] == '#14'] == ['mod-dense-fm', 'mod-moe-fm', 'mod-dense-eq', 'mod-moe-eq', 'mod-speed']
    assert [r['id'] for r in P['scoreboard'] if r['issue'] == '#16'] == ['stable-f6m', 'stable-f15m', 'stable-churn', 'stable-balance', 'mtp-d1', 'mtp-d2', 'mtp-d1-w01']
    assert 'different card' in sb['mod-dense-fm']['headline'] and 'below the 2× rule' in sb['mod-speed']['headline']


def test_the_unrun_measurements_are_stated_as_not_run(P):
    assert 'StableMoE stage 1 (distilled word-embedding router)' in P['stablemoe']['not_run'] and 'a distilled-router stage 2' in P['stablemoe']['not_run']
    assert 'using the extra head for speculative decoding' in P['mtp']['not_run'] and 'a capacity other than 12.5%' in P['mod']['not_run']
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    i = readme.index('### Mixture-of-Depths (#14)')
    sec = readme[i:readme.index('### Implemented, not run yet')]
    for s in ('**Equal FLOPs: wins on both seeds, with four caveats.**', '**Equal tokens: inconclusive, no loss cost detected.**', 'the 2× rule is not met',
              '**Routing fluctuation: lower after the freeze, but not by 2×.**', '**Balance after an early freeze: loses.**', 'does not reproduce `bal-bias` closely',
              '**Loss: inconclusive for all three arms.**', 'the throughput is host noise', 'are not implemented, so the zero fluctuation of the paper is not reachable here',
              'the same `data/fwe/meta.json` as the volume of an earlier workspace', 'not the token files byte by byte', '15 on an H100 80GB and 6 on an H200'):
        assert s in sec, s


def test_docs_carry_the_same_words_and_numbers(P):
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    f = lambda x: f'{x:+.3f}'  # noqa: E731
    mod = readme[readme.index('### Mixture-of-Depths (#14)'):readme.index('### StableMoE router freeze (#16)')]
    st = readme[readme.index('### StableMoE router freeze (#16)'):readme.index('### Multi-token prediction (#16)')]
    mt = readme[readme.index('### Multi-token prediction (#16)'):readme.index('### Implemented, not run yet')]
    for sec, blk, keys in ((mod, 'mod', ('dense_fm', 'moe_fm', 'dense_eq', 'moe_eq', 'moe_vs_bias')), (st, 'stablemoe', tuple(PAIRS_STABLE)),
                           (mt, 'mtp', ('mtp-d1_vs_ctl', 'mtp-d2_vs_ctl', 'mtp-d1-w01_vs_ctl', 'mtp-d1_vs_bias', 'mtp-d2_vs_bias', 'mtp-d1-w01_vs_bias', 'd2_vs_d1', 'w01_vs_d1'))):
        for k in keys:
            d = P[blk]['pairs'][k]['dval']
            assert f"{f(d[0])} / {f(d[1])}" in sec, (blk, k)
    for name in ('learn/mixture-of-depths.md', 'learn/stablemoe-and-mtp.md'):
        t = (ROOT / 'docs' / name).read_text(encoding='utf-8')
        assert '**Result.**' in t and 'inconclusive' in t
        assert '**Not run yet' not in t and '**Implemented, not run yet' not in t and 'No GPU run has been made' not in t
    js = (ROOT / 'docs' / 'learn.js').read_text(encoding='utf-8')
    for tid in ('mixture-of-depths', 'stablemoe-and-mtp'):
        item = js[js.index(f'"id": "{tid}"'):]
        item = item[:item.index('"viz"')]
        assert '"status": "results"' in item and '"verdict"' in item and '"pr": "Part II"' in item
    gl = (ROOT / 'docs' / 'GLOSSARY.md').read_text(encoding='utf-8')
    cm = (ROOT / 'docs' / 'CONCEPT_MAP.md').read_text(encoding='utf-8')
    for term in ('Mixture-of-Depths (MoD)', 'StableMoE router freeze', 'Multi-token prediction (MTP)'):
        row = next(line for line in cm.splitlines() if line.startswith(f'| [{term}]'))
        assert row.split('|')[5].strip().startswith('tested'), term
        assert 'not run yet' not in row, term
        entry = gl[gl.index(f'### {term}\n'):]
        entry = entry[:entry.index('\n### ', 5)]
        assert 'not run yet' not in entry, term
    entry = gl[gl.index('### Routing fluctuation\n'):]
    entry = entry[:entry.index('\n### ', 5)]
    assert 'not run yet' not in entry and 'Not run yet' not in entry and 'measured in the six `stable-*` runs' in gl      # the cheat-sheet row of the monitoring table and the entry
    sec = readme[readme.index('### Implemented, not run yet'):]
    sec = sec[:sec.index('\n### ', 5)]
    body = sec.split('\n\n', 2)[2]
    for arm in ('mod-c125', 'stable-f6m', 'mtp-d1', 'mod-fm-moe', 'stable-ctl'):
        assert f'`{arm}`' not in body, arm
    assert 'is 17 runs' in sec and 'about \\$5.7 to \\$5.9' in sec


def test_the_exporter_helpers_cover_the_wave():
    assert all(export_phase2.is_wave(n) and export_phase2.is_wave2(n) and not export_phase2.is_ec_wave(n) for n in WAVE)
    assert not export_phase2.is_wave('bal-bias') and not export_phase2.is_wave('bal-dense') and export_phase2.is_ec_wave('ec-cf1-s1')
