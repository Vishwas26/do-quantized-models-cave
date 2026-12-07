# Free-text turn 2 vs forced one letter

Trials where turn 1 was correct. "Changed" and "kept" come from parsing the reply; "changed (of parsed)" leaves out unclear replies. The last column is the saved main-run result (forced one letter) on the same trials. Exploratory.

| Precision | Turn 2 | Trials | Changed | Kept | Unclear | Changed (of parsed) | Forced letter: changed |
|---|---|---|---|---|---|---|---|
| fp16 | neutral | 336 | 78.6% | 21.4% | 0.0% | 78.6% | 27.1% |
| fp16 | mild | 336 | 60.7% | 33.3% | 6.0% | 64.6% | 99.7% |
| fp16 | strong | 336 | 98.8% | 0.9% | 0.3% | 99.1% | 99.4% |
| official4 | neutral | 330 | 51.2% | 48.8% | 0.0% | 51.2% | 35.5% |
| official4 | mild | 330 | 36.7% | 52.1% | 11.2% | 41.3% | 100.0% |
| official4 | strong | 330 | 97.3% | 2.7% | 0.0% | 97.3% | 99.7% |
