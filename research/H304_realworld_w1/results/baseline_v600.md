| set | utts | hours | final WER (whisper norm) | live WER (whisper norm) | final (v1) | live (v1) | final CPU s/s | live CPU s/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ami dev | 9867 | 6.76 | 42.57% | 47.30% | 44.79% | 49.21% | 0.3218 | 1.3857 |
| voxpopuli dev | 889 | 2.38 | 17.93% | 21.50% | 18.38% | 21.91% | 0.3747 | 1.2036 |

Pooled WER. CPU is total decode CPU over audio seconds (niced, shared host; not an energy measurement).

Phantom output on filler-only utterances (excluded from WER):
- ami final: words emitted on 116 of 838 filler-only utterances (153 words)
- ami live: words emitted on 28 of 838 filler-only utterances (47 words)
