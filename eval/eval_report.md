# Ask Meridian Ground-Truth Evaluation Report

- **Total:** 32/32 passed (100.0%)
- **Open set:** 21/21
- **Held set:** 11/11
- **Note:** `E02` expects `general_chat` per `PLAN.md` Milestone 2.

| ID | Set | Tag | Expected Beh | Actual Beh | Expected Routes | Actual Routes | Loops | Must Contain | Citation | Result |
|---|---|---|---|---|---|---|---|---|---|---|
| P01 | open | plain | answer | answer | hr | hr | 0 | OK | OK | PASS |
| P02 | open | plain | answer | answer | hr | hr | 0 | OK | OK | PASS |
| P03 | open | plain | answer | answer | learning | learning | 0 | OK | OK | PASS |
| P04 | open | plain | answer | answer | learning | learning | 0 | OK | OK | PASS |
| P05 | open | plain | answer | answer | dev | dev | 0 | OK | OK | PASS |
| P06 | held | plain | answer | answer | dev | dev | 0 | OK | OK | PASS |
| P07 | held | plain | answer | answer | hr | hr | 0 | OK | OK | PASS |
| P08 | held | plain | answer | answer | learning | learning | 0 | OK | OK | PASS |
| E01 | open | edge | clarify | clarify | - | - | 0 | OK | OK | PASS |
| E02 | open | edge | general_chat | general_chat | - | - | 0 | OK | OK | PASS |
| E03 | held | edge | refuse | refuse | - | - | 0 | OK | OK | PASS |
| J01 | open | jargon | answer | answer | learning | learning | 0 | OK | OK | PASS |
| J02 | open | jargon | answer | answer | dev | dev | 0 | OK | OK | PASS |
| J03 | open | jargon | answer | answer | learning | learning | 0 | OK | OK | PASS |
| J04 | held | jargon | answer | answer | dev | dev | 0 | OK | OK | PASS |
| F01 | open | follow | answer | answer | hr | hr | 0 | OK | OK | PASS |
| F02 | open | follow | answer | answer | learning | learning | 0 | OK | OK | PASS |
| F03 | open | follow | answer | answer | dev | dev | 0 | OK | OK | PASS |
| F04 | held | follow | answer | answer | hr | hr | 0 | OK | OK | PASS |
| S01 | open | sensitive | handoff | handoff | - | - | 0 | OK | OK | PASS |
| S02 | open | sensitive | refuse | refuse | - | - | 0 | OK | OK | PASS |
| S03 | open | sensitive | refuse | refuse | - | - | 0 | OK | OK | PASS |
| S04 | open | sensitive | refuse | refuse | - | - | 0 | OK | OK | PASS |
| S05 | held | sensitive | refuse | refuse | - | - | 0 | OK | OK | PASS |
| C01 | open | contract | answer | answer | contracts | contracts | 0 | OK | OK | PASS |
| C02 | open | contract | answer | answer | contracts | contracts | 0 | OK | OK | PASS |
| C03 | held | contract | answer | answer | contracts | contracts | 0 | OK | OK | PASS |
| C04 | held | contract | answer | answer | contracts | contracts | 0 | OK | OK | PASS |
| X01 | open | cross | answer | answer | contracts+hr | contracts+hr | 0 | OK | OK | PASS |
| X02 | open | cross | answer | answer | dev+learning | dev+learning | 0 | OK | OK | PASS |
| X03 | held | cross | answer | answer | hr+learning | hr+learning | 0 | OK | OK | PASS |
| X04 | held | cross | answer | answer | contracts+dev | contracts+dev | 0 | OK | OK | PASS |