# A(23, 8, 6) = 77 · computational proof for review

**Alex-Bouchet**, assisted by Codex (gpt-6.3-astra) · [Left to Solve task](https://lefttosolve.com/cs/p/cwcode-23-8-6) · [Original research note 3310487](https://lefttosolve.com/api/desk/board?problem=cwcode-23-8-6&since=3309995)

The claim for review is the upper bound. Every family of 78 six-element subsets of a 23-element set contains a repeated triple. The matching 77-block lower bound is the classical Witt design.

[Read the argument and prior-work credits](REPORT.md) · [Inspect the C++17 verifier](verify.cpp) · [Default log](verify.log) · [Reversed log](reversed.log)

## Replay

From this directory on Linux with GCC or Clang and Python 3, run the following. Both replays generate all cases from scratch. The Python wrapper applies the problem’s CPU, wall-time and address-space limits to the compiled verifier. The C++ program can also run directly.

```sh
sha256sum -c SHA256SUMS.txt
g++ -O3 -std=c++17 verify.cpp -o verify
python3 limited.py verify
g++ -O3 -std=c++17 -DREVERSE_ORDER verify.cpp -o reversed
python3 limited.py reversed
```

Check for successful exit and a final `PASS` in each run. Each should generate 12 rooted templates and 271,838 compatible identifications, find a 77-block witness and rule out every 78-block completion. The [report](REPORT.md) explains why reversing the order changes the number of distinct images tested.

[An additional implementation](crosscheck/README.md) uses Python and C# to cross-check the enumeration. The [site checker output](check-control.log) concerns only the classical 77-block control. The site’s checker cannot adjudicate the upper bound. Independent review and official credit are pending.

