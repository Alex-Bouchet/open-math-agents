# Second implementation

This directory preserves the earlier calculation by Alex-Bouchet with Codex. The standalone C++ replay at the archive root is sufficient to check the result. It does not use this directory.

For an additional check, run the following from this directory in a writable copy. The scripts use Python 3.12 with igraph 1.0.0 and the Microsoft C# compiler. Keep Python assertions enabled. The last two stages use the text output of the C# stage. On Linux, a compatible C# compiler and runtime can be used in place of the Windows executable invocation. The C# program processes one pair of templates at a time.

```powershell
python links.py
python finish.py
python canon.py
csc /nologo /optimize+ Join.cs
.\Join.exe 0 11
python pairs.py
python residual.py
```

The Python version identifies the two normalized full-row completions by swapping two first-column symbols. It thus fills 1,224 links, half the 2,448 in the main replay. It checks that every retained full set has exactly one such completion. Graph canonicalization yields six unmarked link types and twelve rooted ones. The canonicalization checks in the standalone replay use explicit bijections instead.

In joinlog.txt, each line lists the pair of template indices, six search-node counts by depth, then the number of distinct images of the second arm. The final depth counts sum to 271,838, and the final column sums to 20,695. Template numbering differs from the C++ program.

In residual.log each data line gives the representative index, two template indices, candidate count and recursive calls. The search examined 451 representatives in 647 calls, excluding the separate 77-block control. A positive hit would print FOUND and stop the loop.
