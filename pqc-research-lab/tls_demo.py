"""Loopback-only TLS 1.3 interoperability smoke test. Temporary self-signed RSA certificate, explicitly trusted by test client."""
from pathlib import Path
import subprocess, tempfile, socket, time, json, re
from lab import run, ROOT

def demo():
    results={}
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp); cert=p/'cert.pem'; key=p/'key.pem'
        run('req','-x509','-newkey','rsa:2048','-noenc','-keyout',key,'-out',cert,'-days','1','-subj','/CN=localhost','-addext','subjectAltName=DNS:localhost')
        for group in ('X25519','X25519MLKEM768'):
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
            with subprocess.Popen(['openssl','s_server','-accept',f'127.0.0.1:{port}','-cert',str(cert),'-key',str(key),'-tls1_3','-groups',group,'-www'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL) as server:
                try:
                    for i in range(25):
                        try:
                            with socket.create_connection(('127.0.0.1',port),timeout=.2): pass
                            break
                        except OSError: time.sleep(.05)
                    else: raise RuntimeError('server not listening')
                    client=subprocess.run(['openssl','s_client','-connect',f'127.0.0.1:{port}','-servername','localhost','-verify_hostname','localhost','-CAfile',str(cert),'-verify_return_error','-tls1_3','-groups',group,'-brief'],input=b'GET / HTTP/1.0\r\n\r\n',capture_output=True,timeout=10,check=True)
                    output=client.stderr.decode()+client.stdout.decode()
                    assert 'Verification: OK' in output,output
                    assert group.lower() in output.lower(),output
                    results[group]={'verified':True,'transcript':output[:4000]}
                finally:
                    server.terminate(); server.wait(timeout=5)
    (ROOT/'tls_results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
    return results
if __name__=='__main__': demo()
