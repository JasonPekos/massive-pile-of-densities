module DensityPile

using JSON
using Random
using LinearAlgebra
using ForwardDiff
using Wren
using Wren: WrenCore
using Wren.WrenCore: Model, VecModel, OriginalSpace, UnconstrainedSpace, FromPrior, FromValues,
    logjoint, logprior, loglikelihood, logjoint_transformed, simulate, parameters,
    lp, lp_and_grad

export ModelEntry,
    discover_problems,
    discover_models,
    load_problem_entries,
    load_model_entry,
    extract_dag,
    dag_to_mermaid,
    dag_to_dict,
    verify_dag_layout,
    verify_model,
    verify_all,
    run_smoke_benchmarks

include("dag.jl")
include("dag_layout.jl")
include("verify.jl")
include("bench.jl")

end # module
