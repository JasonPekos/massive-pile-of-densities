using Test, Wren, Wren.Dists

@wren function history(T)
    a ~ Normal()
    state = a
    x = Vector{Float64}(undef, T)
    for i in 1:T
        x[i] ~ Normal(state, 1.0)
        state += x[i]
    end
    y ~ Normal(state, 1.0)
end

@wren function reset_each_step(T)
    a ~ Normal()
    x = Vector{Float64}(undef, T)
    for i in 1:T
        state = a
        x[i] ~ Normal(state, 1.0)
        state = state + x[i]
    end
end

@testset "Loop dependencies" begin
    parents = extract_dag(history(3)).stochastic_parents
    @test parents["x"] == ["a", "x"]
    @test parents["y"] == ["a", "x"]
    @test extract_dag(reset_each_step(3)).stochastic_parents["x"] == ["a"]
end

@wren function observed_state(f)
    a ~ Normal()
    state = a
    state, other = f(state)
    @observe other ~ Normal()
end

@testset "Assignment and observation reads" begin
    dag = extract_dag(observed_state(sincos))
    @test ("f", "other") in dag.edges
    @test ("state", "other") in dag.edges
    @test ("state_2", "other") ∉ dag.edges
    @test dag.stochastic_parents["obs_other"] == ["a"]
end
