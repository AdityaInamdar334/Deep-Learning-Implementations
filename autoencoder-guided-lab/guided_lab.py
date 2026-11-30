"""Sequential guided autoencoder tutorial."""
import matplotlib; matplotlib.use("Agg")

# 01. Inspect the data and establish a baseline
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
from pathlib import Path
import json

torch.set_num_threads(1)
torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X = X.astype(np.float32) / 16
train, test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)
A, B = torch.from_numpy(train), torch.from_numpy(test)
noise = torch.randn(B.shape, generator=torch.Generator().manual_seed(99))
def corrupt(x, sigma, eps):
    return (x + sigma * eps).clamp(0, 1)
noisy = corrupt(B, .3, noise)
def mse(a, b):
    return float(np.mean((np.asarray(a)-np.asarray(b))**2))
print('Train/test:', A.shape, B.shape)
print('Identity clean/noisy MSE:', mse(B,B), mse(noisy,B))

# 02. Compress using PCA before training a network
pca = PCA(n_components=8).fit(train)
z = pca.transform(test)
assert z.shape == (len(test), 8)
print('PCA explained variance:', pca.explained_variance_ratio_.sum())
print('PCA clean MSE:', mse(pca.inverse_transform(z), test))
print('PCA noisy MSE:', mse(pca.inverse_transform(pca.transform(noisy.numpy())), test))

# 03. Build an autoencoder from scratch in PyTorch
class AE(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(64,64), nn.Tanh(), nn.Linear(64,width), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(width,64), nn.ReLU(), nn.Linear(64,64), nn.Sigmoid())
    def forward(self, x):
        return self.decoder(self.encoder(x))
model = AE()
assert model.encoder(A[:4]).shape == (4,8)
assert model(A[:4]).shape == (4,64)
print('Parameters:', sum(p.numel() for p in model.parameters()))
loss = (model(A[:16])-A[:16]).square().mean()
loss.backward()
print('Initial batch loss:', float(loss.detach()))

# 04. Change the task, not the architecture
def fit(kind, seed=0, epochs=65):
    torch.manual_seed(seed)
    model = AE()
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    for epoch in range(epochs):
        for idx in torch.randperm(len(A)).split(128):
            x = A[idx]
            u = x
            if kind == 'Denoising AE':
                u = (x + .3*torch.randn_like(x)).clamp(0,1)
            elif kind == 'Masked AE':
                u = x * (torch.rand_like(x) > .3)
            h = model.encoder(u)
            loss = (model.decoder(h)-x).square().mean()
            if kind == 'Sparse AE':
                loss = loss + .005*h.abs().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()
models = {kind:fit(kind) for kind in ['Clean AE','Denoising AE','Sparse AE','Masked AE']}
with torch.no_grad():
    for kind, model in models.items():
        print(kind, 'clean/noisy MSE', mse(model(B),B), mse(model(noisy),B))

# 05. Inspect reconstructions visually
fig, axes = plt.subplots(2+len(models), 8, figsize=(9,6))
with torch.no_grad():
    rows = [('Clean', B[:8]), ('Noisy', noisy[:8])] + [(k,m(noisy[:8])) for k,m in models.items()]
for i,(name,images) in enumerate(rows):
    for j,img in enumerate(images):
        axes[i,j].imshow(img.reshape(8,8), cmap='gray', vmin=0,vmax=1)
        axes[i,j].axis('off')
    axes[i,0].set_title(name,fontsize=8)
fig.tight_layout()
Path('guided_outputs').mkdir(exist_ok=True)
fig.savefig('guided_outputs/reconstructions.png',dpi=180)
plt.show()

# 06. Freeze representations and measure what they know
@torch.no_grad()
def encode(model,x):
    return model.encoder(x).numpy()
encoders = {'Pixels':lambda x:x.numpy(), 'PCA':lambda x:pca.transform(x.numpy())}
encoders.update({k:(lambda x,m=m:encode(m,x)) for k,m in models.items()})
levels=[0,.15,.3,.5]
results={}
for name, fn in encoders.items():
    probe=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000))
    probe.fit(fn(A),y_train)
    results[name]=[float(probe.score(fn(corrupt(B,s,noise)),y_test)) for s in levels]
    print(name, np.round(np.array(results[name])*100,2))
fig,ax=plt.subplots(figsize=(8,4.5))
for name,acc in results.items():
    ax.plot(levels, np.array(acc)*100, marker='o', label=name)
ax.set(xlabel='Gaussian noise standard deviation (before clipping)',ylabel='Accuracy (%)',ylim=(0,100))
ax.legend(); fig.tight_layout(); fig.savefig('guided_outputs/probe_accuracy.png',dpi=180); plt.show()
Path('guided_outputs/results.json').write_text(json.dumps({'seed':0,'noise':levels,'accuracy':results},indent=2))

# 07. Go beyond reconstruction: a small variational autoencoder
class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Linear(64,64),nn.Tanh())
        self.mu=nn.Linear(64,2); self.logvar=nn.Linear(64,2)
        self.decoder=nn.Sequential(nn.Linear(2,64),nn.ReLU(),nn.Linear(64,64),nn.Sigmoid())
    def forward(self,x):
        h=self.features(x); mu=self.mu(h); lv=self.logvar(h)
        z=mu+torch.exp(.5*lv)*torch.randn_like(mu)
        return self.decoder(z),mu,lv

torch.manual_seed(0)
vae=VAE(); opt=torch.optim.Adam(vae.parameters(),lr=.003)
for epoch in range(40):
    for idx in torch.randperm(len(A)).split(128):
        x=A[idx]; r,mu,lv=vae(x)
        distortion=(r-x).square().sum(-1)/(2*.2**2)
        kl=.5*(mu.square()+lv.exp()-1-lv).sum(-1)
        loss=(distortion+kl).mean()
        opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    h=vae.features(B); mu=vae.mu(h); lv=vae.logvar(h)
    print('VAE posterior-mean reconstruction MSE:',mse(vae.decoder(mu),B))
    print('VAE mean KL:',float((.5*(mu.square()+lv.exp()-1-lv).sum(-1)).mean()))
    samples=vae.decoder(torch.randn(16,2))
fig,axes=plt.subplots(2,8,figsize=(9,3))
for ax,img in zip(axes.flat,samples):
    ax.imshow(img.reshape(8,8),cmap='gray',vmin=0,vmax=1); ax.axis('off')
fig.tight_layout(); fig.savefig('guided_outputs/vae_samples.png',dpi=180); plt.show()
