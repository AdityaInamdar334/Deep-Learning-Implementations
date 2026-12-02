"""Analytical scenarios, not physical GPU measurements. Dollars, hours, watts."""
from dataclasses import dataclass
import math
@dataclass(frozen=True)
class System:
    purchase: float=3500
    resale: float=0
    years: float=3
    active_w: float=350
    idle_w: float=0
    online_hours: float=730
    electricity: float=.0851
    overhead: float=1
    maintenance: float=0
    output_tps: float=200
    input_per_output: float=0
    prefill_tps: float=5000
    def __post_init__(self):
        if min(self.purchase,self.resale,self.active_w,self.idle_w,self.online_hours,self.electricity,self.maintenance,self.input_per_output)<0 or self.resale>self.purchase or min(self.years,self.output_tps,self.prefill_tps)<=0 or self.overhead<1 or self.active_w<self.idle_w or self.online_hours>744: raise ValueError('Invalid system assumptions')
    @property
    def hours_per_million(self): return 1e6/3600*(1/self.output_tps+self.input_per_output/self.prefill_tps)
    @property
    def capacity(self): return self.online_hours/self.hours_per_million
    @property
    def fixed(self): return (self.purchase-self.resale)/(12*self.years)+self.maintenance+self.idle_w/1000*self.online_hours*self.electricity*self.overhead
    @property
    def variable(self): return (self.active_w-self.idle_w)/1000*self.hours_per_million*self.electricity*self.overhead
    def monthly(self,volume):
        if not 0<=volume<=self.capacity: raise ValueError('Volume outside capacity')
        return self.fixed+self.variable*volume
    def unit(self,volume): return self.monthly(volume)/volume if volume>0 else math.inf
    def breakeven(self,api):
        if api<=self.variable: return None
        x=self.fixed/(api-self.variable)
        return x if x<=self.capacity else None

def api_rate(output,input_rate=0,ratio=0,cache_fraction=0,cached_rate=0):
    if min(output,input_rate,ratio,cached_rate)<0 or not 0<=cache_fraction<=1: raise ValueError('Invalid rate')
    return output+ratio*((1-cache_fraction)*input_rate+cache_fraction*cached_rate)

def cascade(local_cost,cloud_cost,accept,precision,fallback_success,verify=0):
    if not all(0<=x<=1 for x in (accept,precision,fallback_success)): raise ValueError('Invalid probability')
    cost=local_cost+verify+(1-accept)*cloud_cost
    success=accept*precision+(1-accept)*fallback_success
    return {'cost_per_task':cost,'success':success,'cost_per_success':cost/success if success else None}
