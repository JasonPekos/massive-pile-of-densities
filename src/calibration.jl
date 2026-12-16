using Statistics: cov, mean, std, var

# Fit the proposal on independent prior draws. Its scale must stay fixed during
# the test so that the forward and reverse proposal probabilities cancel.
function _continuous_proposal(model, sample, rng)
    vm = VecModel(model, nothing; latent_source=FromValues(sample), reduce_copies=false)
    d = vm.dimension
    pilot = [Float64.(vector_parameters(vm, rng)) for _ in 1:max(64, 2d + 16)]
    Σ = cov(reduce(hcat, pilot); dims=2)
    for j in 1:d
        Σ[j, j] += 1e-4 * max(Σ[j, j], 1e-6) + 1e-6
    end
    L = cholesky(Symmetric(Σ)).L

    function propose(p)
        x = Float64.(vector_parameters(vm, p))
        scale = (rand(rng) < 0.5 ? 0.05 : 0.35) / sqrt(d)
        return x, x + scale * (L * randn(rng, d))
    end

    # Reuse the vector layout, replacing the observed data on each trial.
    function score(x, y)
        source = WrenCore.FromVector(x, vm.vecinfo)
        _, accs = WrenCore.evaluate(model, source, vm.parameter_space, vm.accs,
                                    WrenCore.EvalContext{false}(), y)
        return logjoint_transformed(accs), loglikelihood(accs)
    end
    return propose, score
end

function _mixed_proposal(model, sample, rng)
    names = collect(keys(sample))
    pilot = [parameters(simulate(model, rng)) for _ in 1:64]
    steps = Dict()
    for name in names
        xs = [Float64(p[name]) for p in pilot]
        steps[name] = all(isinteger, xs) ? nothing : max(0.25 * std(xs), 0.01)
    end

    function propose(p)
        name = rand(rng, names)
        step = steps[name]
        delta = if isnothing(step)
            rand(rng) < 0.5 ? -1.0 : 1.0
        else
            step * randn(rng)
        end
        return p, VarNames.setindex!!(deepcopy(p), p[name] + delta, name)
    end

    function score(p, y)
        result = simulate(condition(model, y), p)
        return logjoint(result), loglikelihood(result)
    end
    return propose, score
end

function _observations(p, names)
    values = map(names) do name
        x = p[VarName{name}()]
        x isa AbstractArray ? collect(x) : x
    end
    return NamedTuple{names}(values)
end

"""
Compare forward draws to the log joint using a symmetric perturbation.
For a fixed pair and y, the two orderings have probabilities 1-r and r,
where r = logistic(lp₁ - lp₀). Reversing the pair replaces r with 1-r,
so E[r(1 - 2r)] = 0. The z-test of this identity is approximate.
"""
function _barker_calibration(model, sample, rng, differentiable; n_trials=400)
    joint = decondition(model)
    names = keys(conditioned(model))
    setup = differentiable ? _continuous_proposal : _mixed_proposal
    propose, score = setup(model, sample, rng)
    r = zeros(n_trials)
    likelihoods = zeros(n_trials)

    for i in 1:n_trials
        p = parameters(simulate(joint, rng))
        y = _observations(p, names)
        x, proposal = propose(p)
        lp0, likelihoods[i] = score(x, y)
        lp1 = try
            first(score(proposal, y))
        catch err
            # An invalid discrete transition can put downstream factors out of support.
            err isa DomainError || rethrow()
            -Inf
        end
        r[i] = isfinite(lp1) ? logistic(lp1 - lp0) : 0.0
    end

    residual = r .* (1 .- 2 .* r)
    z = mean(residual) / sqrt(max(var(residual), 1e-16) / n_trials)
    info = mean(r .* (1 .- r))
    active = isempty(names) || maximum(likelihoods) - minimum(likelihoods) > 1e-12
    return (; z, info, active)
end
