"""Recover an affine word followed by a quadratic word from a categorical handoff."""
import json
from pathlib import Path

import numpy as np

from composition import recover_order, run_donor
from experiment import train
from extract import gram_shift, extract


def downstream(a,b,c):
    p = len(a)
    c = c - c.mean(axis=0)
    shift_b = gram_shift(a,0)*gram_shift(b,1)
    v = int(np.argmax([np.sum(shift_b*gram_shift(c,t)) for t in range(p)]))
    ids = np.arange(p)
    # Collapse the right input analytically, leaving the class shift for each
    # left token. No pairwise predictions, examples or intermediate labels.
    by_offset = np.stack([np.sum(b*c[(v*ids+s)%p],axis=0) for s in ids])
    phase = (a @ by_offset.T).argmax(axis=1)
    e = int(phase[0])
    q = int(phase[2]-2*phase[1]+phase[0])*pow(2,-1,p)%p
    t = (int(phase[1])-e-q)%p
    if np.any((q*ids**2+t*ids+e)%p != phase):
        return None
    return q,t,v,e


def propose(first,second):
    order = recover_order(first)
    if order is None:
        return None
    first_word = extract("product",first[0],first[1],first[2,order])[:3]
    next_word = downstream(second[0,order],second[1],second[2])
    return (first_word,next_word) if next_word is not None else None


def main():
    p=11
    first,_,_=train("product",p,(2,8,4),2)
    a,b,c=np.indices((p,p,p))
    truth=(7*((2*a+8*b+4)%p)**2+2*c+5)%p
    folder=Path(__file__).resolve().parent
    records=[]
    published=False
    for donor_seed in range(2,10):
        second,_,_=train("product",p,(7,2,5),donor_seed,degree=2)
        for wiring_seed in range(10):
            perm=np.random.default_rng(200+wiring_seed).permutation(p)
            up,down=first.copy(),second.copy()
            up[2]=first[2,perm]
            down[0]=second[0,perm]
            for case,tail in [("matched",down),("one-sided",second)]:
                words=propose(up,tail)
                donor=run_donor(tail,run_donor(up,a,b),c)
                record=dict(donor_seed=donor_seed,wiring_seed=wiring_seed,case=case,
                            words=words,triples=int(truth.size),
                            donor_correct=int((donor==truth).sum()),accepted=False)
                if words is not None:
                    (u,v,d),(q,t,w,e)=words
                    h=(u*a+v*b+d)%p
                    y=(q*h*h+t*h+w*c+e)%p
                    record.update(matches_law=int((y==truth).sum()),
                                  matches_donor=int((y==donor).sum()),
                                  accepted=bool((y==donor).all()))
                    if case=="matched" and record["accepted"] and not published:
                        source=(f"skill intermediate(a, b) -> Any {{ return ({u} * a + {v} * b + {d}) % {p} }}\n"
                                f"skill nonlinear(a, b, c) -> Any {{\n  let h = intermediate(a, b)\n"
                                f"  return ({q} * h * h + {t} * h + {w} * c + {e}) % {p}\n}}\n")
                        (folder/"nonlinear.pi").write_text(source)
                        np.savez(folder/"nonlinear-checkpoint.npz",first=up,second=tail)
                        published=True
                records.append(record)
    (folder/"nonlinear-results.json").write_text(json.dumps(records,indent=2)+"\n")
    for case in ["matched","one-sided"]:
        group=[r for r in records if r["case"]==case]
        print(case,"proposal",sum(r["words"] is not None for r in group),
              "law exact",sum(r.get("matches_law")==p**3 for r in group),
              "donor exact",sum(r["accepted"] for r in group),"/",len(group))
    print([(r["donor_seed"],r["donor_correct"]) for r in records
           if r["case"]=="matched" and r["wiring_seed"]==0])


if __name__=="__main__":
    main()
