# Eight of the World's Biggest Tech Companies Are Asking Us to Change How We Encrypt the Internet. Why Now?

*From the mathematics of RSA and Shor's quantum algorithm to AI-assisted cryptographic discoveries, the science behind post-quantum cryptography and one of the most consequential security migrations in computing history.*

Imagine that you send a confidential medical report across the internet today. Your browser establishes an encrypted connection. A padlock appears. The server receives the report, and you close the tab.

Now imagine that someone has recorded the encrypted network traffic from a connection using quantum-vulnerable key establishment. They cannot read it today, so they simply keep it. Ten years later, they acquire a computer capable of solving the mathematical problem that protected your connection.

The report has not changed. The encryption has not changed. But what a computer can calculate has changed.

On December 2, 2026, Amazon, Anthropic, Apple, Cloudflare, Google, Microsoft, OpenAI and Oracle jointly endorsed accelerated adoption of the National Institute of Standards and Technology's post-quantum cryptography standards. The announcement followed US government guidance concerning both quantum threats and recent discoveries made with frontier AI (Reuters, 2026; ONCD, NSA & CISA, 2026).

Only two days earlier, Anthropic had published four mathematical papers, together with machine-checkable formalizations, concerning problems underlying lattice-based cryptography. The researchers' results deserve serious attention, but they do not constitute a practical break of today's standardized post-quantum algorithms. The UK's National Cyber Security Centre confirmed that distinction on December 1 (NCSC, 2026).

Why, then, are the companies recommending a migration to the very class of cryptography that has just received renewed mathematical scrutiny?

The answer takes us from prime numbers to quantum interference, noisy linear equations, authenticated network protocols and the economics of protecting information for decades.

The internet does not need to wait for a quantum computer to become a security problem. It needs to become ready before one exists.

## What this article covers

1. The announcement and what the new AI research actually means.
2. Symmetric and asymmetric cryptography, from first principles.
3. RSA, modular arithmetic and a complete worked example.
4. Why Shor's algorithm changes the computational assumptions behind public-key security.
5. Post-quantum cryptography and the mathematics of learning with errors.
6. NIST's new algorithms: ML-KEM, ML-DSA and SLH-DSA.
7. Hybrid TLS and the distinction between confidentiality and authentication.
8. A real OpenSSL laboratory, with measured output sizes and local TLS handshakes.
9. Migration timelines and a practical plan for engineers.
10. What remains uncertain, and why cryptographic agility matters.

## 1. What actually happened this week?

The chronology matters. This is not an isolated product announcement or a newly discovered operational compromise of the internet.

On November 30, Anthropic released research on lattice problems and formalized statements of the results in Lean 4. Its repository attributes the mathematical discoveries to an internal Claude research model and the formalization work to AI models (Anthropic, 2026). The prominent result concerns asymptotically improved quantum algorithms for certain structured-lattice problems.

On the same date, the Cryptography Incident Review Group (CIRG) issued an initial independent assessment. It concluded that the proposed algorithm would require much more computation against current standardized parameter sets than established attacks already considered infeasible. The group recommended continuing post-quantum migration and improving the diversity and replaceability of cryptographic mechanisms (CIRG, 2026).

On December 1, the NCSC maintained its existing migration advice. Cloudflare separately affirmed that its deployed post-quantum cryptography remained appropriate and reported that 73% of human traffic to its network was already post-quantum encrypted. That is a provider-specific traffic statistic, not a percentage of the entire internet (Cloudflare, 2026).

On December 2, the Office of the National Cyber Director, NSA and CISA published a joint assessment. They acknowledged recent discoveries affecting some existing cryptographic systems, but did not assess the new AI developments as an immediate widespread threat. The NSA separately called on national security system owners to accelerate their modernization.

The eight-company statement supported the migration that was already in progress. It did not announce a successful decryption of production traffic, an operational quantum attack, or a date on which RSA would suddenly stop working.

The most important distinction is between a mathematical advance, a practical attack, and an attack that has actually been carried out. Each requires different evidence. We should not infer the third simply because the first exists.

## 2. The problem cryptography had to solve

Suppose Alice wants to send Bob a message without an observer learning what it says. They could agree on a secret key and use a symmetric cipher. Both use the same secret, although implementations can derive separate keys for different directions and purposes.

AES is a familiar symmetric cipher. Given a key and plaintext block, it produces a ciphertext block. A mode such as AES-GCM turns that primitive into authenticated encryption: it protects confidentiality and checks that the ciphertext and associated data have not been modified.

This approach is fast, but it creates a bootstrap problem. Alice and Bob must possess a suitable shared key before they can protect their conversation. How can they arrange one over a network that an attacker may be observing or modifying?

Public-key cryptography changed this problem. Diffie and Hellman (1976) introduced a way of thinking about key agreement and authentication without requiring every pair of users to share a secret in advance. RSA, described by Rivest, Shamir and Adleman in 1978, provided an influential concrete construction for encryption and digital signatures.

The idea of asymmetric cryptography is that the public information can be distributed while the private information remains secret. A public key does not have to be hidden, but it must be associated with the correct identity when used for authenticated communication.

Three concepts that often get conflated are worth separating:

- Encryption conceals the contents of a message.
- Key establishment lets participants obtain secret keying material.
- Digital signatures allow someone with a public verification key to check authenticity and integrity of signed data.

A hash function is another primitive. It maps a message to a fixed-length digest. A hash alone does not encrypt a message or prove who wrote it. A MAC, such as HMAC, uses a shared secret to authenticate a message. A signature instead enables public verification.

Modern protocols combine these tools because none solves every problem alone. HTTPS does not generally encrypt an entire download directly with RSA. It establishes session keys and authenticates the server, then uses symmetric authenticated encryption to handle application data efficiently.

## 3. RSA: the trapdoor hidden inside multiplication

RSA gets its name from Rivest, Shamir and Adleman. Its mathematical core uses the asymmetry between multiplying two large primes and recovering those primes from their product.

Take two deliberately tiny primes:

```text
p = 61
q = 53
n = p × q = 3233
```

Multiplication is straightforward. If I give you only 3233, recovering its two prime factors is still easy at this scale, but at cryptographic sizes the problem becomes very different. RSA-2048 refers to a modulus approximately 2,048 bits long, rather than a 2,048-digit decimal integer.

The public modulus is n. The secret factors allow us to calculate Euler's totient:

```text
φ(n) = (p - 1)(q - 1)
     = 60 × 52
     = 3120
```

The totient counts the positive integers below n that are relatively prime to n. Choose a public exponent e relatively prime to φ(n), then compute the private exponent d as its modular inverse.

```text
e = 17
d = 2753
(e × d) mod 3120 = 1

Public key:  (3233, 17)
Private exponent: 2753
```

Real RSA implementations frequently use 65537 as the public exponent, generate large random primes with a secure random number generator, and may use Carmichael's function λ(n) instead of φ(n) for the inverse. Private-key representations commonly include the factors and Chinese remainder theorem parameters to accelerate private operations.

Now encode a small integer message m = 65. Textbook RSA encrypts it with modular exponentiation.

```text
c = m^e mod n
  = 65^17 mod 3233
  = 2790
```

The private exponent reverses the operation.

```text
m = c^d mod n
  = 2790^2753 mod 3233
  = 65
```

Here is the entire mathematical example in Python:

```python
p, q = 61, 53
n = p * q
phi = (p - 1) * (q - 1)
e = 17
d = pow(e, -1, phi)

message = 65
ciphertext = pow(message, e, n)
recovered = pow(ciphertext, d, n)

assert recovered == message
```

**This is textbook RSA for education only. Never use this code for real encryption.** Bare RSA is deterministic and malleable. Production systems use established schemes with appropriate padding, such as RSA-OAEP for encryption where RSA encryption is still needed, and RSA-PSS for signatures (Moriarty et al., 2016). The small key in this example offers no meaningful security.

### Why does the mathematics work?

Since e and d are modular inverses, there is an integer k such that:

```text
e × d = 1 + kφ(n)
```

Euler's theorem says that for a message relatively prime to n:

```text
m^φ(n) ≡ 1 (mod n)
```

Substituting the inverse relationship:

```text
(m^e)^d = m^(ed)
        = m × (m^φ(n))^k
        ≡ m (mod n)
```

For messages not relatively prime to n, correctness follows by considering the congruences modulo p and q separately and applying the Chinese remainder theorem. We have built a function that is easy to compute in either direction when the appropriate exponent is available, while the private exponent is difficult to derive from public information at recommended sizes.

The security intuition is computational rather than unconditional. Knowing the prime factors is sufficient to reconstruct the secret exponent. That does not mean every possible way of attacking RSA has been proven equivalent to integer factorization, nor that factoring is mathematically proven to require exponential time on every classical computer. We rely on the known difficulty of the problem and careful cryptographic constructions.

Classical factoring algorithms are much more sophisticated than trying every possible prime. The general number field sieve is subexponential in the bit length of the integer, but still prohibitively expensive for appropriately generated RSA-2048 keys with publicly known classical techniques. Increasing RSA key size raises that cost. It does not eliminate the quantum vulnerability.

## 4. Why quantum computers change the problem

Quantum computers do not simply run conventional programs faster. They manipulate quantum states using operations that can produce interference, making some computational structures accessible in fundamentally different ways.

A qubit can be described by complex amplitudes a and b associated with basis states 0 and 1. The normalization condition is |a|² + |b|² = 1. Measurement returns a classical outcome according to the corresponding probabilities. With many qubits, the state space grows rapidly, but measuring does not reveal every amplitude. The useful work of a quantum algorithm is in arranging interference so that measurement reveals information relevant to the desired answer.

This is why the claim that quantum computers try every possible password simultaneously is misleading. A usable algorithm must exploit the mathematical structure of the problem.

### Shor's insight: transform factoring into period finding

In 1994, Peter Shor presented polynomial-time quantum algorithms for integer factoring and discrete logarithms (Shor, 1994). Rather than trying candidate factors, the factoring approach reduces the problem to discovering the period of modular exponentiation.

For a number a coprime to n, consider the sequence a^x mod n. It eventually repeats. The order r is the smallest positive exponent for which a^r is congruent to 1 modulo n.

A tiny illustration makes the idea concrete. For n = 15 and a = 2, the sequence cycles through 1, 2, 4, 8 and then 1 again. The order is four. The quantum portion uses superposition, modular arithmetic and Fourier/phase-estimation techniques to extract periodic structure. Classical post-processing then uses suitable periods to derive factors. This illustration is not a quantum implementation or an attack on a real key.

The profound point is that the computational growth rate changes. RSA was engineered under assumptions about the cost of classical arithmetic. An adequately fault-tolerant quantum computer running Shor's algorithm could make the underlying problem tractable in principle.

Discrete logarithms are also vulnerable. That matters for Diffie-Hellman, elliptic-curve Diffie-Hellman, ECDSA and EdDSA. Moving from RSA to an elliptic curve gives substantial advantages against today's classical attacks, but it is not by itself a post-quantum migration.

### How close are we to breaking RSA-2048?

A theoretical complexity result does not imply a practical machine exists. Physical qubits are noisy, and error correction uses physical resources to create sufficiently reliable logical computation. The relevant quantities include logical circuit size, gate depth, physical error rate, cycle time, connectivity, magic-state resources and total runtime.

Gidney and Ekerå's 2019 preprint, later published in 2021, estimated a possible RSA-2048 factoring computation using roughly 20 million noisy qubits over eight hours. Gidney's 2025 preprint, revised in 2026, reduced the estimated hardware requirement below one million noisy qubits, while allowing a runtime of less than a week under stated assumptions (Gidney & Ekerå, 2019/2021; Gidney, 2025/2026).

These are conditional engineering estimates, not demonstrated computations, and not a prediction that a particular year will mark RSA's demise. Notice the distinction between a lower physical-qubit estimate and a faster attack: the newer design trades runtime against resources. A single advertised qubit count is not sufficient to tell us whether a device can run the required computation.

### What about AES and SHA?

Grover's algorithm gives a quadratic query-complexity improvement for ideal unstructured search. In a simplified model, exhaustive search of a k-bit key uses on the order of 2^(k/2) quantum queries instead of 2^k classical trials. Quantum circuit cost, sequential depth, parallelization and error correction complicate that calculation.

Unlike Shor's effect on RSA and elliptic curves, this does not automatically turn appropriately chosen symmetric cryptography into an easy problem. AES-256 is widely considered to provide a substantial security margin in this context. Hash functions also have distinct preimage, second-preimage and collision security properties, so applying the same key-search rule to every hash-based use case would be incorrect.

Post-quantum migration is therefore primarily a replacement of vulnerable public-key mechanisms, coupled with assessment of symmetric primitives, hash functions and protocol parameters. We do not need to replace every cryptographic operation with lattice mathematics.

## 5. Why waiting for the quantum computer is already too late

A passive observer can collect encrypted communications today and store them for future analysis. If the key establishment used in a recorded session can later be broken, the observer may be able to reconstruct the traffic keys and decrypt the archived session. This is commonly called harvest now, decrypt later.

A secret with a long confidentiality lifetime creates a present-day exposure even if a cryptographically relevant quantum computer remains years away.

Consider medical records, genomic information, intellectual property, diplomatic communications and commercially sensitive engineering designs. Some remain valuable long after the systems that originally processed them have been retired.

Michele Mosca (2018) proposed a useful way of thinking about the timing problem. Let X be the information's security lifetime, Y the time needed to migrate, and Z the time until the relevant quantum threat becomes feasible.

```text
Risk of being too late: X + Y > Z
```

Suppose migration requires five years, and information must remain confidential for twelve years. Even a hypothetical nine-year threat horizon would put the organization behind the risk curve. That scenario is illustrative, not a forecast. In particular, migrating today cannot retroactively protect ciphertext an adversary already collected under vulnerable mechanisms.

![Figure 1. Illustrative migration risk](figures/04_migration_risk.png)

*Figure: The confidentiality lifetime of information extends beyond the time required to upgrade the systems protecting it. The hypothetical threat date is not a quantum-computing prediction.*

Signatures have a different timing problem. An adversary may not need to archive encrypted traffic at all. If the signing key or underlying signing mechanism can later be compromised, they may forge a new signature accepted by old verification software. Devices with immutable boot ROMs and long-lived firmware trust anchors are particularly difficult to migrate. Authentication at the time of communication and long-term authenticity of signed artifacts need different transition plans.

That is why the migration is not simply a decision to change the encryption setting in a web server.

## 6. What is post-quantum cryptography?

Post-quantum cryptography, abbreviated PQC, is the study and deployment of cryptographic mechanisms designed to resist known classical and quantum attacks. The important word is *designed*. Security remains conditional on hardness assumptions, correct implementations and the absence of sufficiently effective future attacks.

A common misunderstanding is that PQC requires quantum computers. It does not. ML-KEM and ML-DSA execute on ordinary processors. The attacker is the party assumed to potentially have a quantum computer.

Another misconception is that post-quantum cryptography is the same as quantum key distribution (QKD). QKD uses quantum physical communication to distribute key material under particular physical and protocol assumptions. PQC instead uses mathematical algorithms on conventional infrastructure. The approaches have different hardware requirements, deployment costs and threat models.

The goal is to replace the vulnerable mathematical foundation, rather than increasing the difficulty of a problem that already has a powerful known quantum algorithm.

Several candidate families have been investigated: lattice-based, code-based, hash-based and multivariate approaches, among others. Their different mathematical foundations offer useful diversity. Not every proposed family has survived cryptanalysis. Standardization involves years of analysis, implementation testing and public scrutiny.

## 7. Lattices and learning with errors: the intuition behind ML-KEM

A lattice is a discrete collection of points formed by integer combinations of basis vectors. In two dimensions, imagine a grid that can be tilted or stretched. In a high-dimensional space, tasks such as finding a sufficiently short nonzero lattice vector or a lattice point close to a target can be difficult for certain classes of inputs.

A crucial idea in modern lattice cryptography is learning with errors (LWE). Regev (2005/2009) showed deep connections between recovering secrets from noisy modular linear equations and computational hardness assumptions involving lattices.

Consider a simple modular equation:

```text
b = A × s + e (mod q)
```

A is public, s is a secret vector, e is a small error vector, and q is the modulus. If there were no error and enough independent equations, standard modular linear algebra could recover the secret. Adding carefully distributed noise changes the inference problem.

A tiny scalar illustration uses q = 17 and secret s = 5:

```text
A:          [3, 7, 11]
A × s:      [15, 1, 4]  modulo 17
Error:      [1, -1, 0]
Noisy b:    [16, 0, 4]  modulo 17
```

The noisy observations do not satisfy a single exact linear system in the ordinary way. The example is intentionally tiny and trivially solvable. Real cryptographic difficulty depends on dimensions, parameter distributions, algebraic structure and the best known algorithms. Adding arbitrary noise to a matrix is not a secure encryption system.

There is a useful connection for machine learning readers: we often try to learn a hidden parameter from noisy measurements. In a cryptographic construction, we deliberately choose the measurements, noise and algebraic setting so that recovering the hidden parameter is believed to be prohibitively expensive for an adversary, while authorized operations remain efficient. This is an analogy, not a claim that ordinary regression or gradient descent breaks ML-KEM.

### Why module lattices?

Unstructured LWE instances can require large keys and expensive matrix operations. Structured variants allow arithmetic on polynomials and vectors of polynomials. ML-KEM uses a polynomial ring with degree 256 and modulus 3329; the module rank differs among its parameter sets (NIST, 2024a).

That structure gives engineers efficient multiplication techniques, compact representations and practical key sizes. It also creates additional mathematical structure that cryptanalysts can study. Efficiency and confidence in security assumptions are related but separate design objectives.

ML-KEM builds on a public-key encryption component and transforms it into a key-encapsulation mechanism with stronger security goals. Its real algorithms include careful noise sampling, encoding, compression, hashing and a decapsulation procedure that handles invalid ciphertexts without exposing an obvious validity signal. These are not incidental implementation details. They are part of the security design.

## 8. Why the Anthropic research is important without being a practical break

The new research is particularly interesting because it concerns the class of assumptions we have been adopting as replacements for RSA and ECC.

Anthropic's published repository describes a family of quantum algorithms for structured-lattice problems, including variants of search Module-LWE, with quasi-polynomial asymptotic complexity in certain regimes. Lean formalization helps researchers examine the mathematical statements and proof dependencies. Formal verification does not automatically establish that the chosen definitions capture every aspect of a deployed cryptosystem, or that an asymptotic bound implies a feasible implementation.

To understand the distinction, consider a running time of the illustrative form:

```text
T(n) = exp(C × (log n)^2)
```

For a constant C this is quasi-polynomial. It grows more slowly than exp(n) asymptotically, but if C and other factors are enormous, its practical runtime can exceed an older algorithm at every input size engineers actually use. Such a theoretical improvement is sometimes called a galactic algorithm.

The CIRG assessment also identifies a parameter-scaling distinction. For the structured-lattice problem examined, the new asymptotic behavior emerges as the polynomial degree grows. Standardized ML-KEM and ML-DSA keep that degree fixed at 256 and vary other parameters, including module rank. A theorem about one scaling regime does not necessarily give the same security improvement for the standardized family. This is a reminder to inspect the exact domain of a theorem rather than simply applying a complexity label to every algorithm with a related name.

According to the initial review, the new attack remains vastly more expensive at deployed parameter sets than prior known attacks. The NCSC, AWS and Cloudflare independently maintained their migration positions in statements dated December 1 and 2. Their assessments are contemporary expert judgments rather than an unconditional guarantee against all future discoveries.

The research does matter for long-term confidence. A promising mathematical technique may lead to further research. Security estimates may need to change if a later result affects practical parameter choices. The appropriate response is continued cryptanalysis, diversified standardized alternatives and systems capable of replacing primitives when necessary.

AI can assist both the discovery of new attacks and the design, formal verification and review of defenses. It can accelerate research without changing the distinction between a proof of an asymptotic result and evidence of a practical compromise.

## 9. The NIST standards that organizations are being asked to adopt

In August 2024, NIST finalized its first three principal PQC standards after a public selection process begun in 2016. They solve different problems (NIST, 2024a, 2024b, 2024c).

### FIPS 203: ML-KEM

ML-KEM stands for Module-Lattice-Based Key-Encapsulation Mechanism. It is derived from the CRYSTALS-Kyber submission. It allows a party with a public encapsulation key to establish a shared secret with the holder of the corresponding private decapsulation key.

Its standardized variants are ML-KEM-512, ML-KEM-768 and ML-KEM-1024. The numeric names are parameter-set labels, not literal bits of security. All three generate a 32-byte shared secret. The standardized encapsulation keys are 800, 1,184 and 1,568 bytes respectively; ciphertexts are 768, 1,088 and 1,568 bytes. The respective NIST security categories are 1, 3 and 5. These are comparative attack-cost categories, not an assurance that every attack costs exactly a stated number of operations.

A KEM interface has three operations:

```text
(ek, dk) = KeyGen()
(ct, K)  = Encaps(ek)
K'       = Decaps(dk, ct)

For a valid exchange: K = K'
```

The sender does not submit an arbitrary file to Encaps. It obtains a fresh secret and an encapsulation ciphertext. The recipient reconstructs the secret using its private key. A protocol can feed this material into a key derivation function and then use authenticated symmetric encryption for the file or network traffic.

![Figure 2. ML-KEM and symmetric encryption](figures/03_kem_flow.png)

*Figure: Key establishment and bulk-data encryption serve separate functions. A secure deployed protocol must also authenticate the parties and bind the negotiated context.*

### FIPS 204: ML-DSA

ML-DSA is the Module-Lattice-Based Digital Signature Algorithm, derived from CRYSTALS-Dilithium. It replaces vulnerable signing functions rather than encrypting application data.

A signer generates a private signing key and public verification key, computes a signature over a message, and allows other parties to verify it. ML-DSA-44, ML-DSA-65 and ML-DSA-87 correspond to NIST categories 2, 3 and 5. Their raw signatures are 2,420, 3,309 and 4,627 bytes respectively.

The algorithm's security analysis relies on structured-lattice hardness assumptions. The practical signing procedure must carefully control the statistical information revealed through its outputs. Side-channel resistance, random number handling and correct key storage remain essential.

### FIPS 205: SLH-DSA

SLH-DSA is a stateless hash-based signature algorithm derived from SPHINCS+. It provides a distinct mathematical foundation for authentication, rather than relying on module lattices. Its construction combines hash-based one-time and few-time signatures with trees and hypertrees. Stateless operation avoids the need to coordinate a persistent signing counter as required by certain stateful hash-based schemes.

The trade-off is significant signature size and, depending on the variant, computation time. The small-signature and fast-signing parameter variants represent different engineering choices. A hash-based scheme is not a substitute for a key agreement mechanism; SLH-DSA cannot simply replace ML-KEM in a TLS key exchange.

### What about future alternatives?

NIST selected the code-based HQC mechanism for additional standardization in March 2025 and continues work on the Falcon-derived signature mechanism and additional signatures. The NIST project describes these efforts as ongoing as of this article's date. Selection for standardization is not the same as a final published FIPS specification (NIST, 2026a).

This diversity matters in view of the recent lattice research. A system designed around one permanently hard-coded mathematical assumption would be much more expensive to change if confidence in that assumption were to decline.

## 10. How the internet actually migrates: TLS 1.3 and hybrid key agreement

HTTPS uses HTTP over an authenticated encrypted transport. A modern TLS 1.3 handshake establishes secrets, authenticates the server, and binds the negotiated parameters and handshake transcript to the resulting traffic keys.

TLS 1.3 removed static RSA key transport. An RSA certificate can still be used for signatures during authentication; the key agreement may instead use ephemeral elliptic-curve Diffie-Hellman, such as X25519. A certificate containing an RSA key therefore does not imply the session secret was encrypted with RSA (Rescorla, 2018; IETF, 2026a).

Ephemeral key exchange gives forward secrecy against subsequent theft of the long-term signing key under conventional assumptions. However, an attacker with a sufficiently capable quantum computer could potentially solve the mathematical problem represented by the public ephemeral exchange in recorded traffic. Forward secrecy does not imply quantum resistance.

Hybrid key establishment combines a classical mechanism with a post-quantum one. RFC 10024, published in August 2026, specifies X25519MLKEM768 and other ECDHE-ML-KEM combinations for TLS 1.3 (IETF, 2026b). The protocol combines component secrets in the defined key schedule. The intended hedging property is that if one component is compromised, the other can still protect the session under the relevant combiner and protocol security assumptions.

This is not equivalent to arbitrarily concatenating or XORing two passwords. Authentication, transcript binding, downgrade resistance, key confirmation and the KDF construction matter. Use interoperable standardized implementations instead of inventing a new hybrid protocol.

The network cost changes. An ordinary X25519 public share contains 32 bytes. X25519MLKEM768 sends a 1,216-byte client share and a 1,120-byte server share. The two raw shares together grow from 64 to 2,336 bytes, an increase of 2,272 bytes. This excludes framing, certificates, other TLS messages, TCP/IP and retransmissions.

![Figure 3. Hybrid key share sizes](figures/02_tls_key_shares.png)

*Figure: Standardized public key share sizes from RFC 10024. Larger shares do not directly establish a particular handshake latency increase.*

On a fast network this extra traffic may be unimportant. On lossy links, constrained devices or systems with restrictive middleboxes, additional packetization or fragmentation may matter. This is why deployment tests must measure actual connections instead of extrapolating from algorithm runtime alone.

Hybrid key agreement is also not full post-quantum authentication. A connection that combines X25519 and ML-KEM but uses an RSA certificate retains a classical signing dependency. It may protect recorded sessions against future passive quantum decryption while leaving the authentication migration incomplete. Upgrading the certificate ecosystem, trust anchors, certificate-chain policies and signature verification is another workstream.

## 11. Companion lab: execute the real algorithms on a classical computer

I wanted to make this article useful beyond theoretical explanations, so I built a small laboratory using OpenSSL 3.5.5 and Python. It executes real standardized algorithms locally. No quantum hardware, production keys, cloud endpoint or remote scanning is required.

The lab runs 10 independent key-generation and encapsulation/decapsulation trials for each ML-KEM parameter set. Every trial checks agreement, then derives an AES-256-GCM key using HKDF and encrypts and decrypts an example message. It also modifies the encapsulation ciphertext and checks that the original shared secret is not recovered. For signatures it runs 10 trials each of RSA-3072-PSS, three ML-DSA variants, and SLH-DSA-SHA2-128s. A changed message must fail verification.

There are 30 KEM trials, 50 signature trials and two separate loopback TLS smoke tests. Five automated unit tests also passed. Temporary private keys and secrets are not included in the downloadable results.

### Generate an ML-KEM-768 key pair and exchange a secret

Use OpenSSL 3.5 or later with the required algorithm support. Run the commands in a private temporary directory for the tutorial, and do not use the resulting keys in production.

```bash
openssl genpkey -algorithm ML-KEM-768 -out sk.pem
openssl pkey -in sk.pem -pubout -out pk.pem

openssl pkeyutl -encap -pubin -inkey pk.pem \
  -out ct.bin -secret sender.bin

openssl pkeyutl -decap -inkey sk.pem \
  -in ct.bin -secret receiver.bin

cmp sender.bin receiver.bin
wc -c ct.bin sender.bin
```

The expected output sizes are 1,088 bytes for the ciphertext and 32 bytes for the secret. Successful `cmp` produces no output. The sender and recipient establish matching secrets without transmitting the secret itself over the channel. This isolated demonstration does not authenticate the public key. A real protocol must do so.

The lab's corrupted-ciphertext experiment illustrates implicit rejection. For the tested same-length modified ciphertexts, decapsulation returned a different 32-byte value rather than reporting a simple validity error. The purpose is to avoid revealing whether the candidate ciphertext passed internal validation. A higher-level authenticated exchange must still detect the failure to establish matching keys. Do not write an application that treats the return of any 32-byte value as evidence of a successful authenticated session.

### Generate and verify an ML-DSA signature

```bash
printf 'Example software manifest: version 1.0' > msg.txt
openssl genpkey -algorithm ML-DSA-65 -out sign.pem
openssl pkey -in sign.pem -pubout -out verify.pem

openssl pkeyutl -sign -rawin -inkey sign.pem \
  -in msg.txt -out signature.bin

openssl pkeyutl -verify -rawin -pubin -inkey verify.pem \
  -in msg.txt -sigfile signature.bin
```

A modified manifest must fail verification with the original signature. This is not a substitute for a production update framework, which should also establish trust in the public key, validate version and rollback policies, and manage key compromise and rotation.

### The measured size results

The actual raw signature sizes observed in our runs were:

- RSA-3072-PSS: 384 bytes.
- ML-DSA-44: 2,420 bytes.
- ML-DSA-65: 3,309 bytes.
- ML-DSA-87: 4,627 bytes.
- SLH-DSA-SHA2-128s: 7,856 bytes.

![Figure 4. Measured signature sizes](figures/01_signature_sizes.png)

*Figure: Measured raw signatures produced by OpenSSL 3.5.5. These are not complete certificate sizes or equal-security comparisons.*

An ML-DSA-65 signature is about 8.62 times larger than the tested RSA-3072 signature. The comparison is about bytes, not equal security strength: the schemes target different security categories and respond differently to quantum attacks. A certificate or signed application artifact contains additional metadata, so you cannot directly apply this ratio to the complete TLS handshake or software package.

The measurements expose a concrete migration task. A database column or binary protocol that assumes all signatures fit in 512 bytes cannot accept a 3,309-byte signature. A firmware slot sized for one certificate chain may need to be redesigned. Fixed-width structures become cryptographic dependencies even if they do not contain any cryptographic mathematics themselves.

### Why we should not overinterpret microbenchmarks

The laboratory also records wall-clock times for each OpenSSL subprocess. In this environment, ML-KEM-768 median key generation, encapsulation and decapsulation times were about 5.289 ms, 5.205 ms and 4.804 ms respectively. RSA-3072-PSS signing took a median 7.089 ms, ML-DSA-65 signing 6.530 ms and SLH-DSA-SHA2-128s signing 316.247 ms.

These are end-to-end CLI timings, including process launch, file reads/writes, provider initialization and the cryptographic operation. They are not isolated native primitive performance or server request latency. The small differences between two fast algorithms may be overwhelmed by subprocess overhead. The sample count of ten is insufficient for reliable P99 claims. For production evaluation use native in-process benchmarks, report warm-up, CPU model and implementation, measure concurrency and tails, and profile the actual application.

### Local TLS: inspect the negotiated group, not just the certificate

The second part of the lab starts an OpenSSL server bound to loopback, using an ephemeral self-signed RSA certificate explicitly trusted by the client. It forces one classical and one hybrid TLS group in separate runs, with hostname verification enabled.

The classical run reported:

```text
Protocol version: TLSv1.3
Ciphersuite: TLS_AES_256_GCM_SHA384
Verification: OK
Peer Temp Key: X25519, 253 bits
```

The hybrid run reported:

```text
Protocol version: TLSv1.3
Ciphersuite: TLS_AES_256_GCM_SHA384
Signature type: rsa_pss_rsae_sha256
Verification: OK
Negotiated TLS1.3 group: X25519MLKEM768
```

Notice that the application-data cipher suite did not change and that the RSA signature was still present. The change was the key agreement. This is the architectural distinction the migration depends on, observed in a real protocol rather than inferred from a diagram.

To reproduce the lab:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python lab.py --repeats 10
python tls_demo.py
python figures.py
```

The README explains dependencies, the mathematical toy examples, test procedures, experimental limits and how to inspect the raw timing data. The TLS demo requires permission to bind to a local loopback port. The lab is educational and is not a production cryptographic module, a security audit, or FIPS validation.

## 12. How the migration timelines have changed

NIST published its initial three final PQC standards on August 13, 2024. Its finalized transition report, NIST IR 8547, was released October 27, 2026. This is the current final report, not the earlier November 2024 draft.

The report describes a phased transition away from quantum-vulnerable algorithms in NIST standards. NIST's October 2026 guidance also explains accelerated deadlines for certain high-impact US federal systems: migration for key establishment by the end of 2030 and for digital signatures by the end of 2031, with 2035 remaining the broader target for the transition (NIST, 2026b). The applicability of detailed requirements depends on the system and use case; these are not universal legal deadlines imposed on every private website or individual worldwide.

The NSA's December 2 advisory specifically concerns National Security Systems. It emphasizes understanding cryptographic dependencies, updating hard-to-replace trust anchors and firmware, vendor readiness and the ability to change algorithms. Treat the relevant organization-specific policies and procurement requirements as authoritative for your system rather than copying a government deadline into an unrelated environment.

For many private organizations the takeaway is not a mandatory date on a calendar, but a risk-based engineering program that should already be underway.

## 13. What should software engineers do now?

### Start with cryptographic inventory, not algorithm substitution

Most large applications do not have a single RSA function waiting to be replaced. They depend on cryptography throughout their supply chains: TLS terminators, API gateways, service meshes, identity tokens, SSH, VPNs, certificate authorities, KMS services, hardware security modules, package signing, firmware verification, backup systems and third-party libraries.

An inventory should record the cryptographic purpose, protocol and algorithm, library and version, responsible owner, data sensitivity, confidentiality lifetime, certificate or key lifecycle, vendor upgrade path and applicable requirements. A cryptographic bill of materials can complement a software bill of materials. Static dependency analysis alone is insufficient, because deployed behavior can differ from what a library supports. A library with ML-KEM support does not prove that a connection negotiated ML-KEM.

For a machine learning platform, include dataset transfers, training checkpoint signatures, container registries, model deployment credentials, experiment tracking, telemetry, internal RPC and inference API connections. The neural network's weight matrix usually does not require a post-quantum replacement. Its distribution and execution infrastructure might.

### Prioritize by confidentiality and lifecycle

Data that must remain private for many years over an untrusted network is a natural candidate for early key-establishment upgrades. Long-lived firmware trust anchors need early design decisions because they may remain in service beyond the threat horizon. A short-lived development environment with nonsensitive information has a different risk profile.

For existing stored data, find the actual encryption architecture. A database encrypted with AES under a KMS-managed key may have a vulnerable public-key wrapping or transport dependency elsewhere. Re-encrypting terabytes unnecessarily wastes time, but rewrapping an affected key may be useful where the protocol and threat model allow it. Remember that rewrapping current copies cannot change previously stolen ciphertext and key-wrapping artifacts.

### Upgrade at supported protocol boundaries

Use supported versions of TLS libraries, VPN software and cryptographic providers. Consult the relevant product documentation for supported hybrid groups and signature algorithms. Check actual negotiations in a staging environment and across each network leg. A post-quantum connection between a browser and CDN does not automatically protect a classical connection between the CDN and your origin.

Map all compatibility assumptions. Some devices reject unfamiliar groups, some proxies mishandle larger ClientHello messages, and some certificate parsers impose unexpectedly small limits. Roll out gradually with explicit failure monitoring, interoperability tests, rollback procedures and documented treatment of classical fallback. For high-risk paths a silent fallback can defeat the security objective; decide in advance when it is acceptable and when a connection must fail closed.

### Test the right things

A migration is successful when the protocol behaves correctly, not just when a unit test confirms that a new algorithm is available.

Test successful negotiation and authenticated data transfer; verification failure on tampered input; invalid ciphertext processing; certificate chain and hostname validation; mismatched capabilities; key rotation and revocation; load and latency; constrained clients; packet loss; and compatibility with observability and incident-response systems. Assess memory requirements and handshake size, as well as the cryptographic operation's CPU time. Use independent security review and appropriate module validation where required.

### Make algorithm replacement a supported system operation

Cryptographic agility means being able to update algorithms and parameters without rebuilding every system around them. It should not mean allowing any caller to select any primitive or disable security checks. The supported algorithms need explicit policy, authenticated negotiation, structured versioning, key and certificate migration procedures, and well-tested rejection of unapproved alternatives.

For new services, avoid hard-coded signature sizes, single-algorithm database schemas and protocols that conflate key agreement with identity. Prefer supported standard libraries over custom implementations. Maintain a documented path to rotate keys, revoke compromised credentials, deploy new formats and observe negotiated mechanisms.

## 14. A 90-day starting plan

During the first month, assign an owner and build the inventory. Identify data with the longest confidentiality lifetime, long-lived signing roots, infrastructure you cannot upgrade without vendor assistance, and external regulatory or contractual obligations. Record actual algorithms in use rather than only advertised capabilities.

During the second month, establish a staging environment for hybrid TLS where the supported product stack permits it. Verify negotiated groups, authentication behavior and fallback policy. Run tests through real network boundaries, including any CDN and origin connection. Measure application-level latency, failure rates, bandwidth, memory and compatibility. Begin discussions with KMS, HSM, firmware and certificate providers.

During the third month, select a pilot using the risk assessment. Define success and rollback conditions. Document how remaining dependencies will migrate, including authentication and long-lived signed artifacts. Track exceptions with owners and dates. For organizations subject to specific standards or regulatory controls, review the plan with the responsible security and compliance teams.

This is a suggested starting sequence, not an official deadline or a promise that a 90-day migration is feasible. A complex enterprise transition can take years.

## 15. What we still do not know

There is no dependable public date for the first machine capable of breaking RSA-2048. There is no proof that every future classical or quantum algorithm will leave the current lattice parameter sets secure. The new AI-assisted research is a reminder that our best estimates can change. It also demonstrates why publishing and independently reviewing cryptographic research is valuable.

The laboratory validates functional behavior and observes output sizes in a particular software environment. It does not prove the security of the underlying cryptographic algorithms, audit the OpenSSL provider, perform constant-time or side-channel testing, execute Shor's algorithm, or establish production performance. The comparison of raw signature sizes is not a comparison at matched security strengths. The TLS test intentionally uses a classical certificate and is not a fully post-quantum authenticated service.

For actual deployments, security depends on the combination of mathematical assumptions, correct protocol design, implementation quality, key management and operational practices. Quantum resistance does not repair SQL injection, credential theft, compromised endpoints, vulnerable libraries or poor access controls. These existing threats still deserve attention.

## Conclusion

Almost fifty years ago, RSA showed that mathematics could make confidential communication and digital signatures possible between people who had never shared a secret in advance. The power of that discovery depended on the computational difficulty of reversing a particular mathematical operation.

Shor's algorithm showed that changing the computational model could change that difficulty. Lattice-based cryptography offered a way to construct new mechanisms around different assumptions. The recent AI-assisted discoveries are a reminder that those assumptions, too, deserve continuous scrutiny.

That is why the joint statement from eight major technology companies matters. It calls for a transition already supported by standardized algorithms and deployed implementations, not for panic over a demonstrated universal break of encryption.

The practical objective is not to find an algorithm that will remain unquestionable forever. It is to protect information using the best-supported mechanisms available now and build infrastructure that can adapt before new knowledge becomes an operational threat.

We may never know exactly when the next breakthrough in cryptography will arrive. We can decide whether the software we build today will be ready to respond to it.

## References

- Anthropic. (2026, November 30). [Four papers on lattices: a Lean 4 formalization](https://github.com/anthropics/formal-math/blob/main/lattices/README.md). Research repository.
- AWS. (2024, updated December 2, 2026). [AWS post-quantum cryptography migration plan](https://aws.amazon.com/blogs/security/aws-post-quantum-cryptography-migration-plan/).
- CIRG. (2026, November 30). [Initial assessment of Anthropic's findings on lattice cryptography](https://cirg.org/statements/1/).
- Cloudflare. (2026, December 1). [Post-quantum cryptography is still safe](https://blog.cloudflare.com/pq-is-still-safe/).
- Diffie, W., & Hellman, M. (1976). [New directions in cryptography](https://doi.org/10.1109/TIT.1976.1055638). IEEE Transactions on Information Theory, 22(6), 644–654.
- Gidney, C., & Ekerå, M. (2019/2021). [How to factor 2048 bit RSA integers in 8 hours using 20 million noisy qubits](https://arxiv.org/abs/1905.09749). Quantum, 5, 433.
- Gidney, C. (2025, revised 2026). [How to factor 2048 bit RSA integers with less than a million noisy qubits](https://arxiv.org/abs/2505.15917).
- Grover, L. K. (1996). [A fast quantum mechanical algorithm for database search](https://arxiv.org/abs/quant-ph/9605043). STOC.
- IETF. (2026a). [The Transport Layer Security (TLS) Protocol Version 1.3. RFC 9846](https://www.rfc-editor.org/info/rfc9846/).
- IETF. (2026b). [Post-Quantum Traditional (PQ/T) Hybrid Key Agreement Mechanisms for TLS 1.3. RFC 10024](https://datatracker.ietf.org/doc/html/rfc10024).
- IETF. (2026c). [Post-Quantum Cryptography for Engineers. RFC 9958](https://www.rfc-editor.org/rfc/rfc9958.html).
- Moriarty, K., et al. (2016). [PKCS #1: RSA Cryptography Specifications Version 2.2. RFC 8017](https://www.rfc-editor.org/info/rfc8017/).
- Mosca, M. (2018). [Cybersecurity in an era with quantum computers: Will we be ready?](https://ieeexplore.ieee.org/document/8490169). IEEE Security & Privacy, 16(5).
- NCSC. (2026, December 1). [NCSC statement on recent post-quantum cryptography research](https://www.ncsc.gov.uk/news/ncsc-statement-on-recent-post-quantum-cryptography-research).
- NIST. (2024a). [FIPS 203: Module-Lattice-Based Key-Encapsulation Mechanism Standard](https://csrc.nist.gov/pubs/fips/203/final).
- NIST. (2024b). [FIPS 204: Module-Lattice-Based Digital Signature Standard](https://csrc.nist.gov/pubs/fips/204/final).
- NIST. (2024c). [FIPS 205: Stateless Hash-Based Digital Signature Standard](https://csrc.nist.gov/pubs/fips/205/final).
- NIST. (2026a). [Post-Quantum Cryptography Project](https://csrc.nist.gov/Projects/Post-Quantum-Cryptography). Status checked December 3, 2026.
- NIST. (2026b). [Transition to Post-Quantum Cryptography Standards. NIST IR 8547 (final)](https://csrc.nist.gov/pubs/ir/8547/final); [October 27 release and migration summary](https://www.nist.gov/news-events/news/2026/10/nist-report-provides-guidelines-transition-post-quantum-cryptography).
- NSA. (2026, December 2). [NSA advises immediate transition to post-quantum cryptography to protect national security systems](https://www.nsa.gov/Press-Room/Press-Releases-Statements/Press-Release-View/Article/4662430/nsa-advises-immediate-transition-to-post-quantum-cryptography-to-protect-nation/).
- ONCD, NSA & CISA. (2026, December 2). [Joint statement on recent advances in cryptographic and cybersecurity capabilities](https://www.nsa.gov/Press-Room/Press-Releases-Statements/Press-Release-View/Article/4662453/joint-statement-from-oncd-nsa-and-cisa-on-recent-advances-in-cryptographic-and/).
- OpenSSL. (2026). [Post-quantum readiness](https://www.openssl-corporation.org/post-quantum.html).
- Regev, O. (2005/2009). [On lattices, learning with errors, random linear codes, and cryptography](https://doi.org/10.1145/1060590.1060603). STOC; extended journal version, JACM 56(6).
- Rescorla, E. (2018). [The Transport Layer Security (TLS) Protocol Version 1.3. RFC 8446](https://www.rfc-editor.org/info/rfc8446/).
- Reuters. (2026, December 3). [Anthropic, others support US post-quantum encryption guidance](https://www.reuters.com/legal/government/anthropic-others-support-us-post-quantum-encryption-guidance-2026-12-03/).
- Rivest, R. L., Shamir, A., & Adleman, L. (1978). [A method for obtaining digital signatures and public-key cryptosystems](https://doi.org/10.1145/359340.359342). Communications of the ACM, 21(2), 120–126.
- Shor, P. W. (1994). [Algorithms for quantum computation: Discrete logarithms and factoring](https://doi.org/10.1109/SFCS.1994.365700). FOCS.

*Research and implementation note: This article reflects publicly available information as of December 3, 2026. The reported mathematical findings are attributed to their authors and contemporary expert assessments; the four full Anthropic papers and Lean proofs were not independently audited. The OpenSSL experiments were executed locally. The figures distinguish measured outputs, published protocol dimensions and illustrative models.*
