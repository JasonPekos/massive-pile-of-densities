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
using Wren
using Wren.Dists
using Wren: WrenCore
using Wren.WrenCore: Model, VecModel, OriginalSpace, UnconstrainedSpace, FromPrior, FromValues,
    logjoint, logprior, loglikelihood, logjoint_transformed, simulate, parameters,
    lp, lp_and_grad, vector_parameters, condition, decondition, conditioned, VarName, VarNames

export ModelEntry, discover_problems, load_problem_entries, discover_models, load_model_entry
export generated_ir_dir, generated_bench_path, dag_path
export extract_dag, dag_to_mermaid, dag_to_dict, verify_dag_layout
export verify_model, verify_all, verify_sampler
export DensityTarget, CountingLogDensity, SamplerResult, SamplerPlugin, build_density_target
export discover_samplers, is_compatible, run_sampler_plugin, run_smoke_benchmarks, benchmark!

include("dag.jl")
include("dag_layout.jl")
include("verify.jl")
include("samplers.jl")
include("verify_samplers.jl")
include("bench.jl")

end # module
