"""Numeric lessons shared by the native chat, night and memory tests."""

WEIGH = "weigh {a} beams with {b} struts"
RATE = "rate {a} grams with {b} struts"
INVOICE = "invoice {a} beams with {b} struts"
SOURCES = [(0,0),(1,0),(0,1),(1,1),(2,0),(0,2),(4,3),(3,5)]
FEW = [(1,2),(2,3),(3,1),(4,3),(1,5)]
FRESH = [(5,4),(2,6),(3,3)]


def weight(a,b,u=3):
    return u*a*a+2*a*b+b+7


def rate(a,b,v=1):
    return v*a*a+2*a*b+3*b+11


def invoice(a,b):
    return rate(weight(a,b),b)


def examples(pattern,points,fn):
    return [f"Example: {pattern.format(a=a,b=b)} => {fn(a,b)}" for a,b in points]


def sources(u=3,v=1):
    return [
        *examples(WEIGH,SOURCES,lambda a,b:weight(a,b,u)),
        WEIGH.format(a=5,b=4),
        *examples(RATE,SOURCES,lambda a,b:rate(a,b,v)),
        RATE.format(a=8,b=7),
    ]


def lesson():
    return [*sources(),*examples(INVOICE,FEW,invoice),INVOICE.format(a=5,b=4)]


def competing_rate_lessons():
    """Generate the rate solver from ordinary lessons, one conversation at a time."""
    yield lesson()
    rows = [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]
    quotes = [(1,5),(6,1),(2,7),(5,2),(3,8),(7,3),(1,6),(8,1)]
    for pattern, points, fn in [
        ("price {a} parts with {b} fees", rows, lambda a,b: 19*a+b),
        ("fill {a} bins with {b} layers", rows, lambda a,b: (a+23)*b),
        ("tally {a} beams with {b} struts", rows, lambda a,b: 17*a-11*b),
        ("quote {a} boxes with {b} extras", quotes, lambda a,b: min(17*a+4*b,5*a+13*b)),
    ]:
        yield [*examples(pattern,points,fn), pattern.format(a=9,b=4)]
