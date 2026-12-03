"""Local educational cryptography lab. No external systems or production keys."""
import json, math, os, subprocess, tempfile, time, statistics, platform, argparse
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes

ROOT=Path(__file__).resolve().parent

def run(*args, check=True):
    return subprocess.run(['openssl',*map(str,args)],capture_output=True,check=check,timeout=30)

def rsa_toy():
    p,q,e,m=61,53,17,65
    n=p*q; phi=(p-1)*(q-1); d=pow(e,-1,phi)
    c=pow(m,e,n)
    return dict(p=p,q=q,n=n,phi=phi,e=e,d=d,message=m,ciphertext=c,recovered=pow(c,d,n))

def lwe_toy():
    # Tiny illustrative equations only; not an implementation of ML-KEM.
    q=17; a=[3,7,11]; s=5; error=[1,-1,0]
    return dict(modulus=q,a=a,secret=s,error=error,clean=[x*s%q for x in a],noisy=[(x*s+y)%q for x,y in zip(a,error)])

def median_ms(xs): return round(statistics.median(xs)*1000,3)

def timed(fn):
    t=time.perf_counter(); v=fn(); return v,time.perf_counter()-t

def kem_round(alg, p):
    sk,pk,ct,ss,rr=[p/x for x in ('sk.pem','pk.pem','ct.bin','ss.bin','rr.bin')]
    _,kg=timed(lambda:run('genpkey','-algorithm',alg,'-out',sk))
    run('pkey','-in',sk,'-pubout','-out',pk)
    _,en=timed(lambda:run('pkeyutl','-encap','-pubin','-inkey',pk,'-out',ct,'-secret',ss))
    _,de=timed(lambda:run('pkeyutl','-decap','-inkey',sk,'-in',ct,'-secret',rr))
    assert ss.read_bytes()==rr.read_bytes()
    secret=ss.read_bytes(); assert len(secret)==32
    # Educational context-bound key derivation; not an authenticated protocol.
    derive=lambda x: HKDF(algorithm=hashes.SHA256(),length=32,salt=None,info=b"pqc-lab-v1 aes-gcm").derive(x)
    nonce=os.urandom(12); aad=b'local educational example'; msg=b'Hello, post-quantum world.'
    cipher=AESGCM(derive(secret)).encrypt(nonce,msg,aad)
    assert AESGCM(derive(rr.read_bytes())).decrypt(nonce,cipher,aad)==msg
    altered=bytearray(ct.read_bytes()); altered[0]^=1; (p/'changed.bin').write_bytes(altered)
    run('pkeyutl','-decap','-inkey',sk,'-in',p/'changed.bin','-secret',p/'changed_secret.bin')
    assert (p/'changed_secret.bin').read_bytes()!=secret
    return dict(keygen=kg,encapsulate=en,decapsulate=de,ciphertext_bytes=ct.stat().st_size,secret_bytes=len(secret))

def signature_round(alg,p):
    sk,pk,msg,sig=[p/x for x in ('sk.pem','pk.pem','msg.txt','sig.bin')]
    message=b'Example software manifest: version 1.0'; msg.write_bytes(message)
    args=['genpkey','-algorithm',alg,'-out',sk]
    if alg=='RSA': args+=['-pkeyopt','rsa_keygen_bits:3072']
    _,kg=timed(lambda:run(*args))
    run('pkey','-in',sk,'-pubout','-out',pk)
    opts=['-digest','sha256','-pkeyopt','rsa_padding_mode:pss','-pkeyopt','rsa_pss_saltlen:digest'] if alg=='RSA' else []
    _,si=timed(lambda:run('pkeyutl','-sign','-rawin','-inkey',sk,'-in',msg,'-out',sig,*opts))
    verify=lambda check=True: run('pkeyutl','-verify','-rawin','-pubin','-inkey',pk,'-in',msg,'-sigfile',sig,*opts,check=check)
    _,ve=timed(verify)
    msg.write_bytes(message+b' modified')
    assert verify(False).returncode!=0
    return dict(keygen=kg,sign=si,verify=ve,signature_bytes=sig.stat().st_size)

def run_lab(repeats=10):
    result={'openssl':run('version').stdout.decode().strip(),'platform':platform.platform(),'repeats':repeats,'rsa_toy':rsa_toy(),'lwe_toy':lwe_toy(),'kem':{},'signatures':{}}
    for alg in ['ML-KEM-512','ML-KEM-768','ML-KEM-1024']:
        with tempfile.TemporaryDirectory() as tmp:
            rows=[kem_round(alg,Path(tmp)) for _ in range(repeats)]
        result['kem'][alg]={'median_ms':{k:median_ms([r[k] for r in rows]) for k in ['keygen','encapsulate','decapsulate']},'ciphertext_bytes':rows[0]['ciphertext_bytes'],'secret_bytes':32,'roundtrips':len(rows),'raw_seconds':rows}
    for alg in ['RSA','ML-DSA-44','ML-DSA-65','ML-DSA-87','SLH-DSA-SHA2-128s']:
        with tempfile.TemporaryDirectory() as tmp:
            rows=[signature_round(alg,Path(tmp)) for _ in range(repeats)]
        result['signatures'][alg]={'median_ms':{k:median_ms([r[k] for r in rows]) for k in ['keygen','sign','verify']},'signature_bytes':rows[0]['signature_bytes'],'roundtrips':len(rows),'raw_seconds':rows}
    (ROOT/'results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:{a:{b:c for b,c in v.items() if b!='raw_seconds'} for a,v in result[k].items()} for k in ['kem','signatures']},indent=2))
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--repeats',type=int,default=10); args=parser.parse_args()
    if args.repeats<1: parser.error('repeats must be positive')
    run_lab(args.repeats)
