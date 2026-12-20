"""Paired response bootstrap adapted from the step-6000 K3/K6 analysis."""
import numpy as np
import pandas as pd
import ROOT


def paired(codes,frames,repo,names):
    ROOT.gInterpreter.AddIncludePath(str(repo/'RooUnfold/src'))
    assert ROOT.gInterpreter.Declare(r"""
    #include "RooUnfoldSvd.h"
    #include "RooUnfoldResponse.h"
    #include <TH1D.h>
    #include <memory>
    #include <cmath>
    void ttbar_unfold_errors(const double* counts, double* out) {
        const int n=16;
        RooUnfoldResponse response(n,-0.5,15.5);
        TH1D measured("measured_boot","",n,-0.5,15.5);
        double total=0;
        for(int i=0;i<n;i++){
            double reco=0, truth=0;
            for(int j=0;j<n;j++){
                double cnt=counts[i*n+j];
                response.Hresponse()->SetBinContent(i+1,j+1,cnt);
                response.Hresponse()->SetBinError(i+1,j+1,std::sqrt(cnt));
                reco+=cnt; truth+=counts[j*n+i];
            }
            measured.SetBinContent(i+1,reco); measured.SetBinError(i+1,std::sqrt(reco));
            response.Hmeasured()->SetBinContent(i+1,reco);
            response.Hmeasured()->SetBinError(i+1,std::sqrt(reco));
            response.Htruth()->SetBinContent(i+1,truth);
            response.Htruth()->SetBinError(i+1,std::sqrt(truth));
            total+=reco;
        }
        measured.SetEntries(total);response.Hresponse()->SetEntries(total);
        response.Hmeasured()->SetEntries(total);response.Htruth()->SetEntries(total);
        RooUnfoldSvd svd(&response,&measured,7);
        svd.SetVerbose(0);
        std::unique_ptr<TH1> hu(svd.Hunfold(static_cast<RooUnfolding::ErrorTreatment>(2)));
        for(int i=0;i<n;i++) out[i]=hu->GetBinError(i+1);
    }
    """)

    replicas=1000
    models=['k3','k6']
    n_events=len(next(iter(codes.values())))
    assert n_events==11596
    def evaluate(weights):
        sig=np.empty((len(models),len(names),16))
        for i,m in enumerate(models):
            for j,n in enumerate(names):
                counts=np.ascontiguousarray(np.bincount(codes[m,n],weights=weights,minlength=256),dtype=np.float64)
                assert counts.shape==(256,)
                ROOT.ttbar_unfold_errors(counts,sig[i,j])
        assert np.isfinite(sig).all() and np.all(sig>0)
        return sig
    base=evaluate(None)
    for i,m in enumerate(models):
        native=frames[m]
        for j,n in enumerate(names):
            np.testing.assert_allclose(base[i,j],native[n+'_prednu_unfold_error'],rtol=1e-10,atol=1e-9)

    rng=np.random.default_rng(20261124)
    values=[]
    for _ in range(replicas):
        counts=np.bincount(rng.integers(n_events,size=n_events),minlength=n_events).astype(float)
        sig=evaluate(counts)
        values.append(np.median(100*(1-sig[0]/sig[1]),axis=1))
    lo,hi=np.percentile(values,[2.5,97.5],axis=0)
    return pd.DataFrame(dict(arm='k3',control='k6',observable=names,median_gain_pct=np.median(100*(1-base[0]/base[1]),axis=1),
        improved=(base[0]<base[1]).sum(axis=1),total=16,paired_percentile_lo=lo,paired_percentile_hi=hi))
