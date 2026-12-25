# Echo State Networks for Chua’s Circuit

A genetic algorithm evolves reservoir topology and dynamics to forecast voltage from noisy measurements of Chua’s circuit. The [report](report/main.typ) compares the evolved networks with random search, a fixed configuration, and a last-value forecast.

```sh
julia --project=. experiments/diode.jl
julia --project=. experiments/chua.jl
julia --project=. experiments/reservoir.jl
julia --project=. -t auto experiments/search.jl
julia --project=. -t auto experiments/evaluate.jl
typst compile --root . report/main.typ
```
