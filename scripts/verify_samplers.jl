#!/usr/bin/env julia
push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using DensityPile, Test

@testset verbose=true "Samplers" begin
    plugins = discover_samplers(joinpath(@__DIR__, ".."))
    @test !isempty(plugins)
    for plugin in plugins
        verify_sampler(plugin)
    end
end
