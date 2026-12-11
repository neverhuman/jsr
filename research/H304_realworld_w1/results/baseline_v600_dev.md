| set | utts | hours | final WER (whisper norm) | live WER (whisper norm) | final (v1) | live (v1) | final CPU s/s | live CPU s/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ami dev | 13098 | 8.94 | 40.18% | 44.81% | 42.24% | 46.49% | nan | nan |
| voxpopuli dev | 1753 | 4.98 | 17.63% | 20.80% | 18.58% | 21.68% | nan | nan |

Pooled WER. CPU is total decode CPU over audio seconds (niced, shared host; not an energy measurement).

Phantom output on filler-only utterances (excluded from WER):
- ami final: words emitted on 225 of 891 filler-only utterances (302 words)
- ami live: words emitted on 52 of 891 filler-only utterances (79 words)
