from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_drl_retention import exact_return


def test_exact_shop_average_recognizes_floating_ties_and_weights_each_shop_equally():
    def cases(pairs):
        return [dict(completed=n,orders=d) for n,d in pairs]
    first=cases([(1,10),(2,10),(0,10)])
    second=cases([(3,10),(0,10),(0,10)])
    assert np.mean([.1,.2,0.])>np.mean([.3,0.,0.])
    assert exact_return(first)==exact_return(second)==Fraction(1,10)
    assert exact_return(cases([(3,4),(1,8)]))==Fraction(7,16)
    with pytest.raises(ValueError,match="integer order counts"):
        exact_return(cases([(3,0)]))
