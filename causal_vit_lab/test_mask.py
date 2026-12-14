import torch
from lab import ViT
# A future patch must not influence earlier causal patch representations.
for causal in [True,False]:
    torch.manual_seed(1); m=ViT(causal).eval(); captured=[]
    hook=m.blocks[-1].register_forward_hook(lambda mod,inp,out:captured.append(out.detach().clone()))
    x=torch.randn(1,3,32,32); y=x.clone(); y[:,:,28:,28:]+=10
    with torch.no_grad(): m(x); m(y)
    delta=(captured[0][:,:63]-captured[1][:,:63]).abs().max().item(); print(causal,delta)
    if causal: assert delta<1e-5
    else: assert delta>1e-5
    hook.remove()
