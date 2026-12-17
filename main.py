"""Divisor Sum Sprint: sigma(n) for up to 128 integers below 2^62.

Reads the single case file in /input (N, then N integers) and writes
one line per integer to the matching file in /output: the sum of all
its positive divisors.  Sigma is multiplicative, so the work is fast
factorisation, done in three layers chosen for least CPU time:

* small factors are stripped with gcds against primorial chunks,
  which disposes of smooth numbers almost for free;
* a deterministic Miller-Rabin test for 64-bit integers recognises
  primes (sigma = n + 1) without any rho work;
* Pollard's rho with Brent's cycle search and batched gcd splits
  the hard composites that remain.

Repeated values in a batch are answered from a memo table.
"""

import os
from math import gcd

# Deterministic Miller-Rabin bases for every integer below 2^64.
_MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)

# Primes up to 100, packed into product chunks below 2^62 so that one
# gcd per chunk reveals every small factor of a number at once.
_SMALL = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
          59, 61, 67, 71, 73, 79, 83, 89, 97)
_CHUNKS = []
_acc = 1
for _p in _SMALL:
    if _acc > (1 << 62) // _p:
        _CHUNKS.append(_acc)
        _acc = 1
    _acc *= _p
_CHUNKS.append(_acc)


def is_prime(n):
    """Deterministic primality test for n < 2^64."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _MR_BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _rho(n):
    """One non-trivial factor of composite n, via Brent's rho."""
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    # Starts are derived deterministically from n, so a degenerate
    # polynomial is retried with fresh parameters, never the same.
    seed = n ^ 0xD1B54A32D192ED03
    while True:
        seed = (seed * 2862933555777941757 + 3037000493) & ((1 << 64) - 1)
        y = seed % n
        c = (seed >> 23) % (n - 1) + 1
        m = 192
        g = 1
        r = 1
        q = 1
        x = ys = 0
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = m if m < r - k else r - k
                for _ in range(lim):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g


def _collect(n, counts):
    """Add the prime factorisation of n into the counts dict."""
    if n == 1:
        return
    if is_prime(n):
        counts[n] = counts.get(n, 0) + 1
        return
    d = _rho(n)
    _collect(d, counts)
    _collect(n // d, counts)


_cache = {}


def sigma(n):
    """Sum of all positive divisors of n, as a decimal string."""
    hit = _cache.get(n)
    if hit is not None:
        return hit
    rest = n
    counts = {}
    for chunk in _CHUNKS:
        while gcd(rest, chunk) > 1:
            for p in _SMALL:
                while rest % p == 0:
                    counts[p] = counts.get(p, 0) + 1
                    rest //= p
        if rest == 1:
            break
    if rest > 1:
        _collect(rest, counts)
    total = 1
    for p, e in counts.items():
        # 1 + p + ... + p^e, built up without a division.
        term = 1
        power = 1
        for _ in range(e):
            power *= p
            term += power
        total *= term
    text = str(total)
    _cache[n] = text
    return text


def main():
    names = [f for f in os.listdir("/input") if f.endswith(".in")]
    names.sort()
    with open(os.path.join("/input", names[0]), "rb") as fh:
        data = fh.read().split()
    numbers = list(map(int, data))
    count = numbers[0] if numbers else 0
    values = numbers[1:1 + count]
    text = "\n".join(sigma(v) for v in values) + "\n"
    out_name = names[0][:-3] + ".out"
    fd = os.open(os.path.join("/output", out_name),
                 os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
