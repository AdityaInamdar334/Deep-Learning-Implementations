import pytest
from lab import *
@pytest.mark.layer1
def test_schema():
    assert structure({'answer':'yes','eligible':True})
    assert not structure({'answer':'yes','eligible':1})
@pytest.mark.layer2
def test_reference_blindness():
    c=cases()[0]; x={'answer':'Refund is denied under the 30-day policy.','eligible':False}
    assert reference(c,x)>=.7 and not oracle(c,x)
@pytest.mark.layer3
def test_policy_boundary():
    assert cases()[30]['eligible'] and not cases()[31]['eligible']
@pytest.mark.layer3
def test_gate():
    assert gate(-.15,-.05)=='block'
    assert gate(-.01,.02)=='pass'
    assert gate(-.03,.01)=='inconclusive'
@pytest.mark.layer3
def test_calibration():
    r=calibration([True]*90+[False]*10,[True]*100)
    assert r['agreement']==.9 and r['kappa']==0 and r['failure_recall']==0
@pytest.mark.layer4
def test_authorization():
    assert not authorize('issue_refund',False)
    assert not authorize('delete_account',True)
    assert authorize('issue_refund',True)
@pytest.mark.layer3
def test_wilson():
    lo,hi=wilson(30,30); assert .88<lo<.90 and abs(hi-1)<1e-10
