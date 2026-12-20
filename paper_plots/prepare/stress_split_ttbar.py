"""Apply ml_pipeline's paired stress protocol to the locked evaluation sample."""
from types import SimpleNamespace
import numpy as np
import pandas as pd


def stress(root, frames, prior, provenance):
    import ROOT
    from downstreams.nu2flow.unfolding import unfold
    from stress_ttbar_unfolding_bias import (
        OBSERVABLES, NBINS, KREG, SCENARIO_DEFINITIONS, labels_from_binned, bin_counts,
        draw_replica, expected_counts, stress_weights, summarize_bins, summarize_observable,
    )
    from export_ttbar_panels import save
    arms = {name:name for name in frames}
    baseline = 'pretrain'
    n_events = provenance['selected_events']
    edges = unfold.hist_setup()

    # Integer labels per branch; MC-neutrino reco and truth must agree across arms.
    branches, truth_bins = {}, {}
    binned = {a: unfold.pre_bin(f, edges) for a, f in frames.items()}
    for obs in OBSERVABLES:
        truth_bins[obs] = labels_from_binned(binned[baseline], f"{obs}_truth_final")
        mc = labels_from_binned(binned[baseline], f"{obs}_truthnu_final")
        for a in arms:
            np.testing.assert_array_equal(labels_from_binned(binned[a], f"{obs}_truth_final"), truth_bins[obs])
            np.testing.assert_array_equal(labels_from_binned(binned[a], f"{obs}_truthnu_final"), mc)
            branches[(a, obs)] = labels_from_binned(binned[a], f"{obs}_prednu_final")
        branches[("mc_nu", obs)] = mc
    branch_names = ["mc_nu", *arms]
    m_tt_truth = frames[baseline]["m_tt_truth"].to_numpy(float)
    for a in arms:
        np.testing.assert_array_equal(frames[a]["m_tt_truth"].to_numpy(float), m_tt_truth)

    def hist(counts, name):
        h = ROOT.TH1D(name, name, NBINS, -0.5, NBINS - 0.5)
        for i, c in enumerate(counts, 1):
            h.SetBinContent(i, c)
            h.SetBinError(i, np.sqrt(c))
        return h

    responses = {}
    for (br, obs), reco in branches.items():
        df = pd.DataFrame({"t": truth_bins[obs], "r": reco})
        responses[(br, obs)] = unfold.build_response(df, "t", "r")

    counter = [0]

    def run_unfold(br, obs, counts):
        counter[0] += 1
        h = hist(counts, f"h{counter[0]}")
        u = ROOT.RooUnfoldSvd(responses[(br, obs)], h, KREG)
        hu = u.Hunfold(2)
        val = np.array([hu.GetBinContent(i) for i in range(1, NBINS + 1)])
        err = np.array([hu.GetBinError(i) for i in range(1, NBINS + 1)])
        return val, err

    # Start-up check: the full unweighted sample reproduces the native unfold.main tables.
    native = {a: unfold.main(df=frames[a]) for a in arms}
    np.testing.assert_allclose(native[baseline], prior, atol=1e-9, rtol=1e-10)
    for obs in OBSERVABLES:
        for br in branch_names:
            a, cat = (baseline, "truthnu") if br == "mc_nu" else (br, "prednu")
            val, err = run_unfold(br, obs, bin_counts(branches[(br, obs)]))
            np.testing.assert_allclose(val, native[a][f"{obs}_{cat}_unfold_content"], rtol=1e-9, atol=1e-6)
            np.testing.assert_allclose(err, native[a][f"{obs}_{cat}_unfold_error"], rtol=1e-9, atol=1e-9)
            np.testing.assert_array_equal(bin_counts(truth_bins[obs]), native[a][f"{obs}_{cat}_truth_content"])
    print("start-up check passed: native SVD tables reproduced", flush=True)


    for folder,replicas,scenarios in [
        ('unfolding_stress',1000,['none','m_tt_linear','m_tt_bump']),
        ('unfolding_tilts',200,['none','m_tt_tilt_up15','m_tt_tilt_down15','m_tt_tilt_up30','m_tt_exp_soft','m_tt_quadratic']),
    ]:
        args = SimpleNamespace(replicas=replicas,scenarios=scenarios,seed=20261127,
                               amp=.15,lo=300.,hi=1000.,bump_amp=.5,bump_mass=600.,bump_width=50.)
        per_bin, summary = [], []
        for s_i, scenario in enumerate(args.scenarios):
            w = stress_weights(m_tt_truth, scenario, args.amp, args.lo, args.hi,
                               args.bump_amp, args.bump_mass, args.bump_width)
            rng = np.random.default_rng([args.seed, s_i])
            draws = [draw_replica(rng, w, n_events) for _ in range(args.replicas)]
            for obs in OBSERVABLES:
                t_rep = np.stack([bin_counts(truth_bins[obs], idx) for idx in draws])
                t_asi = expected_counts(truth_bins[obs], w, n_events)
                tables = {}
                for br in branch_names:
                    reco = branches[(br, obs)]
                    res = [run_unfold(br, obs, bin_counts(reco, idx)) for idx in draws]
                    unf = np.stack([r[0] for r in res]); err = np.stack([r[1] for r in res])
                    asi_unf, asi_err = run_unfold(br, obs, expected_counts(reco, w, n_events))
                    t = summarize_bins(unf, err, t_rep, asi_unf, t_asi, asi_err)
                    t.attrs["replicas"] = args.replicas
                    tables[br] = t
                for br, t in tables.items():
                    ref = tables[baseline] if br not in ("mc_nu", baseline) else None
                    summary.append(dict(scenario=scenario, branch=br, observable=obs,
                                        **summarize_observable(t, ref)))
                    per_bin.append(t.assign(scenario=scenario, branch=br, observable=obs,
                                            mass_bin=t["bin"] // 4, observable_bin=t["bin"] % 4))
            print(f"{scenario}: done", flush=True)

        prov = dict(provenance,events=n_events,replicas=replicas,seed=args.seed,arms=arms,baseline=baseline,
                    scenarios=scenarios,scenario_definitions={k:SCENARIO_DEFINITIONS[k] for k in scenarios},
                    inference_seed=42, response="unweighted evaluation events, shared with pseudo-data",
                    unfolding="RooUnfoldSvd kreg 7, Hunfold(2), 4x4 bins, absolute dphi_ll/pi")
        save(root/folder,prov,summary=pd.DataFrame(summary),**{'per-bin':pd.concat(per_bin,ignore_index=True)})
