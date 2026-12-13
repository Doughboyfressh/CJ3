"""Freeze weights-only predictions, then audit interventions using a separate command."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from composition import recover_order, run_donor
from nonlinear import propose

HERE = Path(__file__).resolve().parent
P = 11
SEEDS = range(2, 10)


def load_seed(seed):
    with np.load(HERE / "nonlinear-checkpoint.npz", allow_pickle=False) as saved:
        first = saved["first"]
    with np.load(HERE / "intervention-checkpoints.npz", allow_pickle=False) as archive:
        return first, archive[f"seed_{seed}"]


def fingerprint(*weights):
    sha = hashlib.sha256()
    for tensor in weights:
        sha.update(tensor.astype("<f8").tobytes())
    return sha.hexdigest()


def commitment(first, tail):
    # Only weights enter. No donor execution or task-law labels.
    words = propose(first, tail)
    if words is None:
        return None
    (u,v,d),(q,t,w,e) = words
    order = np.array(recover_order(first))
    a,b = np.indices((P,P))
    h,c = np.indices((P,P))
    return dict(
        checkpoint=fingerprint(first,tail),
        words=words,
        physical_labels=order.tolist(),
        natural_h=((u*a+v*b+d)%P).tolist(),
        forced_y=((q*h*h+t*h+w*c+e)%P).tolist(),
    )


def write_json(name,value):
    # The reuse experiment checks the exact bytes across platforms.
    (HERE/name).write_bytes((json.dumps(value,indent=2,sort_keys=True)+"\n").encode())


def freeze():
    records = {str(s):commitment(*load_seed(s)) for s in SEEDS}
    if not all(records.values()):
        raise ValueError("missing weights-only proposal")
    write_json("frozen-interventions.json",records)


def score_patch(first,tail,entry):
    # A matching checkpoint hash alone cannot tie the lookup tables to the
    # claimed words. Rebuild the proposal before observing any donor outputs.
    proposal = commitment(first, tail)
    if proposal is None or json.dumps(entry, sort_keys=True) != json.dumps(proposal, sort_keys=True):
        raise ValueError("frozen intervention disagrees with weights-only proposal")
    order = np.array(entry["physical_labels"])
    observed_first = run_donor(first,*np.indices((P,P)))
    natural_h = np.array(entry["natural_h"])
    if not np.array_equal(order[natural_h],observed_first):
        raise ValueError("upstream donor disagrees with frozen label mapping")
    h,c = np.indices((P,P))
    expected = np.array(entry["forced_y"])
    actual = run_donor(tail,order[h],c)
    # Independent evaluation law in original unpermuted coordinate.
    fixture_perm = np.random.default_rng(200).permutation(P)
    law = (7*fixture_perm[order[h]]**2 + 2*c + 5)%P
    # Each original context keeps its last operand. Exclude self-patches.
    a,b,c,new = np.indices((P,P,P,P))
    old = natural_h[a,b]
    changed = old!=new
    natural_exact = expected[old,c] == actual[old,c]
    new_exact = expected[new,c] == actual[new,c]
    delta_exact = ((expected[new,c]-expected[old,c])%P ==
                   (actual[new,c]-actual[old,c])%P)
    # Wrong wiring control: physically inject a different symbol from the one
    # whose consequence was predicted. Same value distribution, bijective map.
    wrong_actual = actual[(new+1)%P,c]
    return dict(unique_destinations=P**2, exact_destinations=int((expected==actual).sum()),
                law_exact=int((expected==law).sum()), nonself=int(changed.sum()),
                final_exact=int((changed&new_exact).sum()),
                delta_exact=int((changed&delta_exact).sum()),
                starts_on_error=int((changed&~natural_exact).sum()),
                starts_on_error_final_exact=int((changed&~natural_exact&new_exact).sum()),
                starts_on_error_delta_exact=int((changed&~natural_exact&delta_exact).sum()),
                wrong_wiring_exact=int((changed & (wrong_actual==expected[new,c])).sum()),
                mismatches=np.argwhere(expected!=actual).tolist())


def decoy_fixture(tail,mode,seed):
    # h and j normally carry the same hidden label. Orthogonal codebooks
    # give disjoint, dense residual write directions for controlled replacement.
    rng=np.random.default_rng(seed)
    basis,_=np.linalg.qr(rng.standard_normal((2*P,2*P)))
    left,right=basis[:P],basis[P:]
    if mode=="left": coefficients=(1.,0.)
    elif mode=="right": coefficients=(0.,1.)
    else: coefficients=(.5,.5)
    readout=(coefficients[0]*left.T + coefficients[1]*right.T) @ tail[0]
    return (left,right),readout


def nominate(writes,readout):
    effect=[]
    for book in writes:
        projected=book @ readout
        effect.append(float(np.linalg.norm(projected-projected.mean(axis=0))))
    active=[i for i,norm in enumerate(effect) if norm>1e-9*max(effect)]
    return active


def decoy_audit(tail,entry,seed):
    order=np.array(entry["physical_labels"])
    predicted=np.array(entry["forced_y"])
    old,new,c=np.indices((P,P,P))
    output=[]
    for mode in ("left","right","both"):
        books,readout=decoy_fixture(tail,mode,seed)
        active=nominate(books,readout)
        def evaluate(h,j):
            residual=books[0][order[h]]+books[1][order[j]]
            value=(residual @ readout)*tail[1,c]
            return (value @ tail[2].T).argmax(axis=-1)
        baseline=evaluate(old,old)
        original=run_donor(tail,order[old],c)
        if not np.array_equal(baseline,original):
            raise ValueError("decoy changed the unpatched donor")
        effects=[]
        for i in range(2):
            perturbed=evaluate(new,old) if i==0 else evaluate(old,new)
            effects.append(int((perturbed!=baseline).sum()))
        observed=[i for i,count in enumerate(effects) if count>0]
        # Both single-copy hypotheses give the *same* prediction on untouched inputs.
        output.append(dict(mode=mode,weight_nomination=active,observed_sites=observed,
                           nom_matches_observed=active==observed,changes=effects,
                           ordinary_rule_matches=int((predicted[old,c]==baseline).sum()),
                           ordinary_donor_preserved=bool(np.array_equal(original,baseline))))
    return output


def null_audit():
    # Run the full weights-only proposer. A candidate counts as a false accept
    # only if it passes the same complete finite-domain donor fidelity gate.
    tests={"random":[],"shuffle_upstream":[],"shuffle_downstream":[]}
    a,b,c=np.indices((P,P,P))
    for seed in SEEDS:
        first,tail=load_seed(seed)
        for rep in range(8):
            rng=np.random.default_rng(9000+100*seed+rep)
            for case in tests:
                f,s=first.copy(),tail.copy()
                if case=="random":
                    f=rng.standard_normal(f.shape)
                    s=rng.standard_normal(s.shape)
                elif case=="shuffle_upstream":
                    f[2]=f[2,rng.permutation(P)]
                else:
                    s[2]=s[2,rng.permutation(P)]
                words=propose(f,s)
                exact=False
                if words is not None:
                    (u,v,d),(q,t,w,e)=words
                    h=(u*a+v*b+d)%P
                    forecast=(q*h*h+t*h+w*c+e)%P
                    donor=run_donor(s,run_donor(f,a,b),c)
                    exact=bool(np.array_equal(forecast,donor))
                tests[case].append(dict(seed=seed,rep=rep,proposed=words is not None,exact=exact))
    return tests


def audit():
    frozen=(HERE/"frozen-interventions.json").read_bytes()
    records=json.loads(frozen)
    if set(records) != {str(seed) for seed in SEEDS}:
        raise ValueError("expected intervention seeds 2 through 9")
    result={"commit_sha256":hashlib.sha256(frozen).hexdigest(),"donors":{}}
    for s,entry in records.items():
        first,tail=load_seed(int(s))
        result["donors"][s]=dict(patches=score_patch(first,tail,entry),
                                 decoys=decoy_audit(tail,entry,1000+int(s)))
    result["nulls"]=null_audit()
    write_json("intervention-results.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("freeze","audit"))
    stage=parser.parse_args().stage
    if stage=="freeze":
        freeze()
    else:
        audit()
