# Capture overhead on the supported configurations

`run.py` runs `sdk/examples/overhead_harness.py` once for each configuration and writes one summary: the default
capture against capture off, judged against 3% of step time.

| Configuration | Model | What trains |
| --- | --- | --- |
| `dense` | SmolLM2-360M | every weight |
| `lora` | SmolLM2-360M with a rank-16 `peft` adapter | the adapter only |
| `moe` | Granite, routers read | every weight |
| `rl` | not built: no RL setup is recorded | |

```sh
python experiments/overhead/run.py --out runs/overhead                 # on one CUDA GPU nothing else uses
python experiments/overhead/run.py --out runs/overhead --resume        # finish a run that stopped
python experiments/overhead/run.py --out runs/overhead-toy --toy -- --rounds 1 --steps 50 --compile none
```

It needs `torch`, `transformers` and, for `lora`, `peft`; the two real models are downloaded on first use.
Options after `--` go to every harness run. The top of `run.py` says what each file in `--out` holds and what each
exit status means; the top of the harness says how a round is timed and when no verdict is given.

## Results

None on a GPU yet. The toy run (`--toy`) passed on Dec 10, 2026 on an Apple M-series CPU with PyTorch 2.15.0; a toy
run is a dry run and gives no figure for the overhead.
