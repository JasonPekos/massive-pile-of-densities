using Statistics: mean, std

# Choose step sizes on independent draws so each proposal remains symmetric.
# Wren also stores discrete counts as floats.
function _proposal_scales(model, rng)
    vm = VecModel(model, nothing; latent_source=FromPrior(rng), reduce_copies=false)
    pilot = stack(vector_parameters(vm, rng) for _ in 1:32)
    return map(eachrow(pilot)) do row
        all(isinteger, row) ? nothing : std(row) / 2
    end
end

function _observations(p, names)
    values = map(names) do name
        x = p[VarName{name}()]
        x isa AbstractArray ? collect(x) : x
    end
    return NamedTuple{names}(values)
end

"""
Given y and an unordered pair, the two orderings have probabilities 1-r and r,
where r = logistic(lp₁ - lp₀). Swapping the pair replaces r with 1-r, so
E[r(1 - 2r)] = 0 if simulation and scoring agree.
"""
function _check_calibration(model, rng; n=400)
    joint = decondition(model)
    names = keys(conditioned(model))
    scales = _proposal_scales(model, rng)
    r = zeros(n)
    for i in 1:n
        draw = simulate(joint, rng)
        p = parameters(draw)
        observed = model | _observations(p, names)
        isfinite(logjoint(draw)) || error("Non-finite log joint at simulated draw $i")
        if !isempty(names)
            @test logjoint(observed, p) ≈ logjoint(draw)
        end

        vm = VecModel(observed, nothing; latent_source=FromValues(p), reduce_copies=false)
        x = vm.sample
        proposal = copy(x)
        j = rand(rng, eachindex(x))
        scale = scales[j]
        proposal[j] += isnothing(scale) ? rand(rng, (-1, 1)) : scale * randn(rng)
        r[i] = logistic(lp(vm, proposal) - lp(vm, x))
    end

    # Demand some overlap. Otherwise even a broken scorer can pass with r ≡ 0.
    @test mean(r .* (1 .- r)) >= 0.005
    residual = r .* (1 .- 2r)
    @test abs(mean(residual)) <= 4 * std(residual) / sqrt(n)
end
