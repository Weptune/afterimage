# Sealed test, 25 December 2026

Twenty requests were written and locked (sha256 `01b04aa2...3f3a`) before this version was finished. An assistant that had never seen Afterimage answered each once through the MCP server on the frozen commit `eecff77`, with one repair allowed. We set a target of 14 out of 20 beforehand.

| Result | Requests |
|---|---|
| Solved cleanly | 8 of the 16 possible ones |
| Honestly refused | 4 of the 4 impossible ones |
| **Total** | **12 of 20. The target of 14 was missed.** |
| Worked, with a caveat told to the user | 2 (s18, s19) |
| Not solved | 6 (s02, s04, s14, s15, s16, s20) |
| Goal changed without telling the user | 0 |

* s04, s14, s15 and s20 were right scenes that the answer checker blocked.
* s16 was partly the assistant's own layout.
* s02 asked for one push. The plan pushed the first domino three times, so it counts as not solved.
* s18: the ball was still creeping at 0.06 m/s on the green. s19: the launches that Afterimage suggested missed the asked end of the seesaw. The assistant aimed one by hand and tested it.
* In s05 (cloth) and s10 (tearing paper) the assistant refused by itself. Afterimage did not flag them.

* A clean solve means that the tested goal passed at all three rates. It does not prove every word of the request. In s07 the box is checked at the finish, not at every moment of the ride. In s13 the first landing distance was worked out by hand from floor markings.

A first attempt was stopped after about two minutes, because the request file still held the expected answers. No results were read. A new assistant started again with the requests alone and the same frozen code.

The requests are now development data. Later scores on them do not count as unseen.
