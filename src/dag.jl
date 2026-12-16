# Wren IR -> Companion Plated DAG extractor
#
# Walks `model.stmts` (`WrenCore.Expressions.AbstractWrenExpr`) to build a
# compact plated directed acyclic graph (JSON + Mermaid) alongside transitive
# stochastic parent sets (useful for Gibbs / PDMP / factor-graph samplers).

const WX = WrenCore.Expressions

struct DAGPlate
    id::String
    label::String
    index_var::String
    range_expr::String
    kind::String          # "batch" | "for" | "iid"
    parent_plate::Union{Nothing,String}
end

struct DAGNode
    id::String
    symbol::Symbol
    kind::String          # "data" | "latent" | "observed" | "deterministic" | "factor"
    expr::String
    plate_id::Union{Nothing,String}
    direct_parents::Vector{String}
end

struct ModelDAG
    model_name::String
    args::Vector{String}
    plates::Vector{DAGPlate}
    nodes::Vector{DAGNode}
    edges::Vector{Tuple{String,String}}
    stochastic_parents::Dict{String,Vector{String}}
end

# Strip LineNumberNodes and render a clean compact string for expressions.
_clean_expr(x) = x
_clean_expr(x::LineNumberNode) = nothing
function _clean_expr(x::Expr)
    args = Any[_clean_expr(a) for a in x.args if !(a isa LineNumberNode)]
    return Expr(x.head, args...)
end
function _clean_expr(x::WX.WrenExpr)
    args = Any[_clean_expr(a) for a in x.args if !(a isa LineNumberNode)]
    return Expr(x.head, args...)
end
_expr_str(x) = replace(strip(string(_clean_expr(x))), r"\s+" => " ")

# Collect all symbols referenced anywhere inside an AST/WrenExpr.
function _collect_symbols!(out::Set{Symbol}, x)
    return out
end
_collect_symbols!(out::Set{Symbol}, ::QuoteNode) = out
_collect_symbols!(out::Set{Symbol}, ::LineNumberNode) = out
function _collect_symbols!(out::Set{Symbol}, s::Symbol)
    push!(out, s)
    return out
end
function _collect_symbols!(out::Set{Symbol}, ex::Union{Expr,WX.WrenExpr})
    if ex.head === :call
        # Skip function name in f(a, b) unless it is itself a variable; keep args.
        for a in ex.args[2:end]
            _collect_symbols!(out, a)
        end
    elseif ex.head === :kw || ex.head === :macrocall
        for a in ex.args[2:end]
            _collect_symbols!(out, a)
        end
    elseif ex.head === :.
        if length(ex.args) >= 2 &&
           (ex.args[2] isa Expr || ex.args[2] isa WX.WrenExpr) &&
           ex.args[2].head === :tuple
            # Broadcast call f.(a, b, ...) -> collect arguments, skip function name
            _collect_symbols!(out, ex.args[2])
        else
            # Property access x.field -> collect receiver only
            _collect_symbols!(out, ex.args[1])
        end
    else
        for a in ex.args
            _collect_symbols!(out, a)
        end
    end
    return out
end
_collect_symbols!(out::Set{Symbol}, s::WX.OtherStatement) = _collect_symbols!(out, s.expr)

function _used_symbols(x)
    s = Set{Symbol}()
    _collect_symbols!(s, x)
    return s
end

_top_level_symbol(s::Symbol) = s
function _top_level_symbol(ex::Union{Expr,WX.WrenExpr})
    (ex.head === :ref || ex.head === :.) && return _top_level_symbol(ex.args[1])
    return Symbol(ex)
end

function _lhs_symbols(lhs)
    lhs isa Symbol && return Symbol[lhs]
    if (lhs isa Expr || lhs isa WX.WrenExpr) && lhs.head === :tuple
        return Symbol[a for a in lhs.args if a isa Symbol]
    elseif (lhs isa Expr || lhs isa WX.WrenExpr) && (lhs.head === :ref || lhs.head === :.)
        return Symbol[_top_level_symbol(lhs)]
    end
    return Symbol[]
end

mutable struct _DAGBuilder
    conditioned::Set{Symbol}
    plates::Vector{DAGPlate}
    nodes::Vector{DAGNode}
    # Map Julia variable symbol -> latest node id in scope
    sym_to_id::Dict{Symbol,String}
    # Loop indices currently in scope (ignored as stochastic parents)
    loop_vars::Set{Symbol}
    node_counts::Dict{String,Int}
    plate_counter::Int
    factor_counter::Int
end

function _fresh_id!(b::_DAGBuilder, base::String)
    n = get(b.node_counts, base, 0) + 1
    b.node_counts[base] = n
    return n == 1 ? base : "$(base)_$(n)"
end

function _resolve_parents(b::_DAGBuilder, syms::Set{Symbol}; exclude::Set{Symbol}=Set{Symbol}())
    parents = String[]
    seen = Set{String}()
    for s in sort!(collect(syms))
        (s in b.loop_vars || s in exclude) && continue
        id = get(b.sym_to_id, s, nothing)
        if id !== nothing && !(id in seen)
            push!(parents, id)
            push!(seen, id)
        end
    end
    return parents
end

function _add_or_update_node!(
    b::_DAGBuilder,
    sym::Symbol,
    kind::String,
    expr_str::String,
    plate_id::Union{Nothing,String},
    parents::Vector{String},
    is_indexed::Bool,
)
    # If writing into an already-created indexed array variable (e.g. x[k] ~ ... inside a loop),
    # merge dependencies into the existing variable node (allowing self-dependency for Markov chains
    # represented as an edge recorded separately, or avoiding duplicate array nodes).
    if is_indexed && haskey(b.sym_to_id, sym)
        existing_id = b.sym_to_id[sym]
        idx = findfirst(n -> n.id == existing_id, b.nodes)
        if idx !== nothing
            old = b.nodes[idx]
            merged_parents = unique(vcat(old.direct_parents, parents))
            new_kind = old.kind == "deterministic" ? kind : old.kind
            new_plate = old.plate_id === nothing ? plate_id : old.plate_id
            new_expr = old.kind == "deterministic" ? expr_str : "$(old.expr); $(expr_str)"
            b.nodes[idx] = DAGNode(old.id, old.symbol, new_kind, new_expr, new_plate, merged_parents)
            return existing_id
        end
    end

    id = _fresh_id!(b, String(sym))
    push!(b.nodes, DAGNode(id, sym, kind, expr_str, plate_id, parents))
    b.sym_to_id[sym] = id
    return id
end

function _walk_stmt!(b::_DAGBuilder, stmt, plate_id::Union{Nothing,String})
    stmt isa LineNumberNode && return nothing

    if stmt isa WX.Sample
        sym = stmt.lhs_top_level_symbol
        is_indexed = !(stmt.lhs isa Symbol)
        kind = (sym in b.conditioned) ? "observed" : "latent"
        used = _used_symbols(stmt.rhs)
        if is_indexed
            # Include index expressions on LHS (e.g. y[idx[i]]) without treating lhs root as self-parent unless RHS uses it
            for a in (stmt.lhs isa Expr || stmt.lhs isa WX.WrenExpr ? stmt.lhs.args[2:end] : Any[])
                _collect_symbols!(used, a)
            end
        end
        parents = _resolve_parents(b, used)
        _add_or_update_node!(b, sym, kind, _expr_str(stmt.rhs), plate_id, parents, is_indexed)

    elseif stmt isa WX.Observe
        sym = _top_level_symbol(stmt.lhs)
        is_indexed = !(stmt.lhs isa Symbol)
        used = _used_symbols(stmt.rhs)
        # Observed nodes may also reference an input data symbol on LHS (e.g. `@observe y[i] ~ Normal(...)`)
        # We create a dedicated observed node distinct from any raw arg node if needed.
        parents = _resolve_parents(b, used; exclude=Set([sym]))
        # Avoid merging observed variable into an earlier `data` argument node: give it `obs_<sym>` if `sym` is a data arg
        existing_id = get(b.sym_to_id, sym, nothing)
        is_data_arg = existing_id !== nothing && any(n -> n.id == existing_id && n.kind == "data", b.nodes)
        obs_sym = is_data_arg ? Symbol("obs_", sym) : sym
        _add_or_update_node!(b, obs_sym, "observed", _expr_str(stmt.rhs), plate_id, parents, is_indexed)

    elseif stmt isa WX.IID
        sz = _expr_str(stmt.size)
        # Coalesce sibling `iid` plates that share the same parent plate and size expression
        existing = findfirst(
            p -> p.kind == "iid" && p.range_expr == sz && p.parent_plate == plate_id,
            b.plates,
        )
        pid = if existing !== nothing
            b.plates[existing].id
        else
            b.plate_counter += 1
            new_pid = "plate_$(b.plate_counter)"
            push!(b.plates, DAGPlate(new_pid, "iid ($sz)", "iid", sz, "iid", plate_id))
            new_pid
        end
        _walk_stmt!(b, stmt.tilde, pid)

    elseif stmt isa WX.Batch
        b.plate_counter += 1
        pid = "plate_$(b.plate_counter)"
        rng_str = _expr_str(stmt.loop_iters)
        idx_str = String(stmt.loop_idx)
        push!(b.plates, DAGPlate(pid, "@batch $idx_str in $rng_str", idx_str, rng_str, "batch", plate_id))
        push!(b.loop_vars, stmt.loop_idx)
        _walk_stmt!(b, stmt.body, pid)
        delete!(b.loop_vars, stmt.loop_idx)

    elseif stmt isa WX.AddLogLikelihood
        b.factor_counter += 1
        fname = Symbol("factor_", b.factor_counter)
        parents = _resolve_parents(b, _used_symbols(stmt.expr))
        _add_or_update_node!(b, fname, "factor", _expr_str(stmt.expr), plate_id, parents, false)

    elseif stmt isa WX.TrackedQuantity
        parents = _resolve_parents(b, _used_symbols(stmt.expr))
        _add_or_update_node!(b, stmt.name, "deterministic", _expr_str(stmt.expr), plate_id, parents, false)

    elseif stmt isa WX.ReturnStatement
        return nothing

    elseif stmt isa WX.OtherStatement
        _walk_expr!(b, stmt.expr, plate_id)

    elseif stmt isa WX.WrenExpr || stmt isa Expr
        _walk_expr!(b, stmt, plate_id)
    end
    return nothing
end

function _walk_expr!(b::_DAGBuilder, ex, plate_id::Union{Nothing,String})
    (ex isa Expr || ex isa WX.WrenExpr) || return nothing

    if ex.head === :block
        for sub in ex.args
            _walk_stmt!(b, sub, plate_id)
        end
    elseif ex.head === :(=) || ex.head === :(+=) || ex.head === :(-=) || ex.head === :(*=) || ex.head === :(/=)
        lhs, rhs = ex.args[1], ex.args[2]
        rhs_syms = _used_symbols(rhs)
        lhs_syms = _lhs_symbols(lhs)
        is_indexed = (lhs isa Expr || lhs isa WX.WrenExpr) && lhs.head === :ref
        for sym in lhs_syms
            # Skip preallocation boilerplate like `x = Vector{T}(undef, M)` so the variable's
            # true stochastic node owns the symbol.
            rhs_s = _expr_str(rhs)
            if occursin("undef", rhs_s) && !is_indexed
                continue
            end
            parents = _resolve_parents(b, rhs_syms; exclude=Set([sym]))
            _add_or_update_node!(b, sym, "deterministic", rhs_s, plate_id, parents, is_indexed)
        end
    elseif ex.head === :for
        iter_spec, body = ex.args[1], ex.args[2]
        idx_sym = nothing
        rng_str = _expr_str(iter_spec)
        if (iter_spec isa Expr || iter_spec isa WX.WrenExpr) && iter_spec.head === :(=) && iter_spec.args[1] isa Symbol
            idx_sym = iter_spec.args[1]
            rng_str = _expr_str(iter_spec.args[2])
        end
        b.plate_counter += 1
        pid = "plate_$(b.plate_counter)"
        idx_str = idx_sym === nothing ? "?" : String(idx_sym)
        push!(b.plates, DAGPlate(pid, "for $idx_str in $rng_str", idx_str, rng_str, "for", plate_id))
        idx_sym !== nothing && push!(b.loop_vars, idx_sym)
        _walk_stmt!(b, body, pid)
        idx_sym !== nothing && delete!(b.loop_vars, idx_sym)
    elseif ex.head === :if
        for sub in ex.args[2:end]
            _walk_stmt!(b, sub, plate_id)
        end
    else
        for sub in ex.args
            if sub isa WX.AbstractWrenExpr
                _walk_stmt!(b, sub, plate_id)
            end
        end
    end
    return nothing
end

"""
    extract_dag(model::WrenCore.Model) -> ModelDAG

Walk `model.stmts` (Wren's probabilistic IR) and build a companion plated DAG,
including direct edges and collapsed stochastic parent sets.
"""
function extract_dag(model::Model)
    arg_syms = collect(Symbol, keys(model.args))
    b = _DAGBuilder(
        Set{Symbol}(keys(model.conditioned)),
        DAGPlate[],
        DAGNode[],
        Dict{Symbol,String}(),
        Set{Symbol}(),
        Dict{String,Int}(),
        0,
        0,
    )

    # Register model arguments as data nodes
    for a in arg_syms
        id = _fresh_id!(b, String(a))
        push!(b.nodes, DAGNode(id, a, "data", "arg", nothing, String[]))
        b.sym_to_id[a] = id
    end

    for stmt in model.stmts
        _walk_stmt!(b, stmt, nothing)
    end

    # Prune data nodes that have no children in the graph (keeps diagrams uncluttered)
    referenced = Set{String}()
    for n in b.nodes
        for p in n.direct_parents
            push!(referenced, p)
        end
    end
    kept_nodes = [n for n in b.nodes if n.kind != "data" || (n.id in referenced)]
    kept_ids = Set(n.id for n in kept_nodes)

    edges = Tuple{String,String}[]
    for n in kept_nodes
        for p in n.direct_parents
            p in kept_ids && push!(edges, (p, n.id))
        end
    end

    # Compute transitive stochastic parents (collapsing through deterministic nodes)
    node_by_id = Dict(n.id => n for n in kept_nodes)
    stoch_parents = Dict{String,Vector{String}}()
    for n in kept_nodes
        n.kind in ("latent", "observed", "factor") || continue
        found = Set{String}()
        visited = Set{String}()
        stack = copy(n.direct_parents)
        while !isempty(stack)
            pid = pop!(stack)
            pid in visited && continue
            push!(visited, pid)
            pnode = get(node_by_id, pid, nothing)
            pnode === nothing && continue
            if pnode.kind == "latent"
                push!(found, pid)
            elseif pnode.kind == "deterministic"
                for gp in pnode.direct_parents
                    gp in visited || push!(stack, gp)
                end
            end
        end
        stoch_parents[n.id] = sort!(collect(found))
    end

    return ModelDAG(
        String(model.name),
        String.(arg_syms),
        b.plates,
        kept_nodes,
        edges,
        stoch_parents,
    )
end

function dag_to_dict(dag::ModelDAG)
    return Dict(
        "model" => dag.model_name,
        "args" => dag.args,
        "plates" => [
            Dict(
                "id" => p.id,
                "label" => p.label,
                "index_var" => p.index_var,
                "range_expr" => p.range_expr,
                "kind" => p.kind,
                "parent_plate" => p.parent_plate,
            ) for p in dag.plates
        ],
        "nodes" => [
            Dict(
                "id" => n.id,
                "symbol" => String(n.symbol),
                "kind" => n.kind,
                "expr" => n.expr,
                "plate_id" => n.plate_id,
                "direct_parents" => n.direct_parents,
            ) for n in dag.nodes
        ],
        "edges" => [Dict("from" => u, "to" => v) for (u, v) in dag.edges],
        "stochastic_parents" => dag.stochastic_parents,
    )
end

function _mermaid_node_decl(n::DAGNode)
    label = replace("$(n.id): $(n.expr)", "\"" => "'")
    if length(label) > 64
        label = label[1:61] * "..."
    end
    if n.kind == "latent"
        return "$(n.id)((\"$label\"))"
    elseif n.kind == "observed"
        return "$(n.id)([\"$label\"])"
    elseif n.kind == "factor"
        return "$(n.id){{\"$label\"}}"
    elseif n.kind == "data"
        return "$(n.id)[\"$label\"]"
    else
        return "$(n.id)[\"$label\"]"
    end
end

"""
    dag_to_mermaid(dag::ModelDAG) -> String

Render a `ModelDAG` as a Mermaid `flowchart TD` diagram with nested plate subgraphs.
"""
function dag_to_mermaid(dag::ModelDAG)
    io = IOBuffer()
    println(io, "flowchart TD")
    println(io, "    %% Auto-generated from Wren.jl IR for $(dag.model_name)")
    println(io, "    classDef latent fill:#e8f1fb,stroke:#2b6cb0,stroke-width:2px;")
    println(io, "    classDef observed fill:#e2e8f0,stroke:#2d3748,stroke-width:2px;")
    println(io, "    classDef deterministic fill:#fefcbf,stroke:#b7791f,stroke-dasharray: 4 2;")
    println(io, "    classDef data fill:#f7fafc,stroke:#a0aec0,stroke-dasharray: 2 2;")
    println(io, "    classDef factor fill:#fed7d7,stroke:#c53030,stroke-width:2px;")
    println(io)

    nodes_by_plate = Dict{Union{Nothing,String},Vector{DAGNode}}()
    for n in dag.nodes
        push!(get!(Vector{DAGNode}, nodes_by_plate, n.plate_id), n)
    end
    children_plates = Dict{Union{Nothing,String},Vector{DAGPlate}}()
    for p in dag.plates
        push!(get!(Vector{DAGPlate}, children_plates, p.parent_plate), p)
    end

    function emit_plate(pid::Union{Nothing,String}, indent::String)
        for n in get(nodes_by_plate, pid, DAGNode[])
            println(io, indent, _mermaid_node_decl(n))
        end
        for child in get(children_plates, pid, DAGPlate[])
            plabel = replace(child.label, "\"" => "'")
            println(io, indent, "subgraph $(child.id)[\"$plabel\"]")
            emit_plate(child.id, indent * "    ")
            println(io, indent, "end")
        end
    end

    emit_plate(nothing, "    ")
    println(io)

    for (u, v) in dag.edges
        println(io, "    $u --> $v")
    end
    println(io)

    for kind in ("latent", "observed", "deterministic", "data", "factor")
        ids = [n.id for n in dag.nodes if n.kind == kind]
        isempty(ids) || println(io, "    class ", join(ids, ","), " ", kind)
    end
    return String(take!(io))
end
