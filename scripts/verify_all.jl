#!/usr/bin/env julia
push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using DensityPile

verify_all(normpath(joinpath(@__DIR__, ".."));
           check_dag_drift=!("--no-dag-drift" in ARGS),
           check_reverse_ad=!("--fast" in ARGS))
