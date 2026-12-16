using Test
using Statistics: mean, var

@wren function _test_corr_gaussian()
    x1 ~ Normal(1.5, 1.0)
    x2 ~ Normal(-0.5 + 0.6 * (x1 - 1.5), 0.8)
    x3 ~ Normal(0.2 - 0.5 * (x2 + 0.5), 0.6)
    return (x1=x1, x2=x2, x3=x3)
end

@wren function _test_positive_param()
    s ~ Gamma(2.0, 1.0)
    x ~ Normal(s, 1.0)
    return (s=s, x=x)
end

@wren function _test_mixed_beta_binom(y, n)
    p ~ Beta(2.0, 2.0)
    k ~ Binomial(8, p)
    @observe y ~ Binomial(n, p)
    return (p=p, k=k)
end

function _test_draws(plugin, target; n_warmup, n_samples, seed)
    draws = run_sampler_plugin(plugin, target; n_warmup, n_samples, seed).draws
    @test size(draws) == (n_samples, target.dim)
    @test all(isfinite, draws)
    return draws
end

function verify_sampler(plugin; seed=2026)
    @testset "$(plugin.id)" begin
        meta = plugin.meta
        @test meta["id"] == plugin.id
        @test !isempty(meta["sources"])
        @test all(haskey(meta, k) for k in ("name", "short_name", "family", "tier", "requires"))

        gaussian = build_density_target(_test_corr_gaussian(); seed)
        if first(is_compatible(plugin, gaussian))
            @testset "Gaussian" begin
                x = _test_draws(plugin, gaussian; n_warmup=500, n_samples=1500, seed=seed + 100)
                @test maximum(abs, mean.(eachcol(x)) - [1.5, -0.5, 0.2]) <= 0.35
                @test maximum(abs, var.(eachcol(x)) - [1.0, 1.0, 0.61]) <= 0.45
            end
            @testset "Jacobian" begin
                target = build_density_target(_test_positive_param(); seed)
                x = _test_draws(plugin, target; n_warmup=500, n_samples=20_000, seed=seed + 300)
                # x is unchanged by the transform. Omitting its parent's Jacobian gives E[x] = 1.
                @test abs(mean(x[:, 2]) - 2) < 0.5
            end
        end
        if "mixed" in get(meta["requires"], "support", [])
            @testset "Beta-Binomial" begin
                target = build_density_target(_test_mixed_beta_binom(7, 10); support="mixed",
                                              differentiable=false, seed)
                x = _test_draws(plugin, target; n_warmup=300, n_samples=1000, seed=seed + 200)
                # p | y ~ Beta(9, 5), k | p ~ Binomial(8, p).
                @test abs(mean(x[:, 1]) - 9/14) <= 0.08
                @test abs(mean(x[:, 2]) - 8 * 9/14) <= 0.7
            end
        end
    end
end
