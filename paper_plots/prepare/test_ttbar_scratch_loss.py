"""Exercise the 30% loss decision and independent 70% rendering with synthetic numbers."""
import json
import pandas as pd
import pytest

from export_ttbar_scratch_loss import OLD, SPLIT_SHA, SCORE, validate_selection
from figures.ttbar_method_split import OBS, DIST_OBS, scratch_loss


def test_minimum_loss_only(tmp_path):
    epochs = [222,247,271,286,296]
    cks = [dict(epoch=e,sha256=f'ck-{e}',val_loss=0.1 if e==271 else 0.5) for e in epochs]
    scores = [dict(epoch=e,sha256=f'ck-{e}',val_loss_30=0.2 if e in (247,296) else 0.4) for e in epochs]
    lock = dict(criterion='min_val_loss_30pct',split_sha256=SPLIT_SHA,events=16903,seed=42,batch_size=1024,
                training_config_sha256=OLD['identity']['training_config_sha256'],data_sha256=OLD['identity']['sha256'],
                scores=scores,checkpoints=cks,winner=247,score=SCORE,evaluation=39440,evaluation_after_cuts=26789,
                sources=[dict(arm='dgpo0',value=0),dict(arm='scratch',value=247)])
    assert validate_selection(lock)==247
    with pytest.raises(ValueError):
        validate_selection(dict(lock,winner=271))
    with pytest.raises(ValueError):
        validate_selection(dict(lock,scores=scores[:-1]))
    with pytest.raises(ValueError):
        validate_selection(dict(lock,split_sha256='wrong'))
    (tmp_path/'locked-selection.json').write_text(json.dumps(lock))
    pd.DataFrame(scores).to_csv(tmp_path/'selection-loss.csv',index=False)
    pd.DataFrame([dict(arm=a,step=e,fpd=1.,**{'w1_'+k:1. for k in DIST_OBS})
                  for a,e in [('dgpo0',0),('scratch',247)]]).to_csv(tmp_path/'evaluation-distances.csv',index=False)
    pd.DataFrame([dict(arm='scratch',step=247,observable=k,mass_bin=i//4,observable_bin=i%4,
                       epoch115_sigma=100.,dgpo_sigma=103.) for i in range(16) for k in OBS]).to_csv(
                           tmp_path/'evaluation-bins.csv',index=False)
    frame = scratch_loss(tmp_path,SPLIT_SHA)
    assert frame.iloc[0].selection_val_loss==.2 and frame.iloc[0].evaluation_score_pct==pytest.approx(-3.)
    assert 'selection_score_pct' not in frame
    (tmp_path/'locked-selection.json').write_text(json.dumps(dict(lock,winner=271)))
    with pytest.raises(AssertionError):
        scratch_loss(tmp_path,SPLIT_SHA)
