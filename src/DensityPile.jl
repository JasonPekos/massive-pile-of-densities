module DensityPile

using JSON
using Random
using LinearAlgebra
using ForwardDiff
using FiniteDiff
using LogExpFunctions: logistic
using MCMCDiagnosticTools
using Mooncake
using Enzyme
using LogDensityProblems
using Wren
using Wren.Dists
using Wren: WrenCore
using Wren.WrenCore: Model, VecModel, OriginalSpace, UnconstrainedSpace, FromPrior, FromValues,
    logjoint, logprior, loglikelihood, logjoint_transformed, simulate, parameters,
    lp, lp_and_grad, vector_parameters, condition, decondition, conditioned, VarName, VarNames

export ModelEntry,
    DensityTarget,
    CountingLogDensity,
    SamplerResult,
    SamplerPlugin,
    discover_problems,
    discover_models,
    load_problem_entries,
    load_model_entry,
    generated_ir_dir,
    generated_bench_path,
    dag_path,
    extract_dag,
    dag_to_mermaid,
    dag_to_dict,
    verify_dag_layout,
    verify_model,
    verify_all,
    build_density_target,
    discover_samplers,
    is_compatible,
    run_sampler_plugin,
    verify_sampler,
    run_smoke_benchmarks

include("dag.jl")
include("dag_layout.jl")
include("models.jl")
include("calibration.jl")
include("verify.jl")
include("samplers.jl")
include("bench.jl")

end # module
