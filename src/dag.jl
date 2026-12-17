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

const ExprLike = Union{Expr,WX.WrenExpr}

_clean_expr(x) = x
_clean_expr(x::ExprLike) = Expr(x.head, (_clean_expr(a) for a in x.args if !(a isa LineNumberNode))...)
_expr_str(x) = replace(strip(string(_clean_expr(x))), r"\s+" => " ")

function _assigned_symbols(lhs)
    lhs isa Symbol && return (lhs,)
    lhs isa ExprLike || return ()
    lhs.head == :tuple && return filter(x -> x isa Symbol, lhs.args)
    lhs.head in (:ref, :.) && return (WX.get_top_level_symbol(_clean_expr(lhs)),)
    return ()
end

Base.@kwdef struct _DAGBuilder
    conditioned::Tuple
    nodes::Vector{DAGNode} = DAGNode[]
    plates::Vector{DAGPlate} = DAGPlate[]
    latest::Dict{Symbol,Int} = Dict()
    counts::Dict{Symbol,Int} = Dict()
    loop_vars::Vector{Symbol} = []
    reads::Vector{Tuple{Int,Symbol,Int}} = []  # reader, name, binding
end

function _record!(b, sym, kind, expr, plate, used; indexed=false, bindings=b.latest)
    # Indexed writes share one node.
    next = length(b.nodes) + 1
    i = indexed ? get(b.latest, sym, next) : next
    parents = String[]
    for name in sort!(collect(used))
        name in b.loop_vars && continue
        source = get(bindings, name, 0)
        source != 0 && push!(parents, b.nodes[source].id)
        isempty(b.loop_vars) || push!(b.reads, (i, name, source))
    end

    if i != next
        old = b.nodes[i]
        if old.kind != "deterministic"
            kind = old.kind
            expr = "$(old.expr); $expr"
        end
        plate = isnothing(old.plate_id) ? plate : old.plate_id
        parents = union(old.direct_parents, parents)
        b.nodes[i] = DAGNode(old.id, sym, kind, expr, plate, parents)
    else
        n = b.counts[sym] = get(b.counts, sym, 0) + 1
        id = n == 1 ? string(sym) : "$(sym)_$n"
        push!(b.nodes, DAGNode(id, sym, kind, expr, plate, parents))
        b.latest[sym] = length(b.nodes)
    end
end

function _plate!(b, kind, index, range, parent)
    if kind == "iid"
        for p in b.plates
            p.kind == "iid" && p.parent_plate == parent && p.range_expr == range && return p.id
        end
        label = "iid ($range)"
    else
        prefix = kind == "batch" ? "@batch" : "for"
        label = "$prefix $index in $range"
    end
    id = "plate_$(length(b.plates) + 1)"
    push!(b.plates, DAGPlate(id, label, string(index), range, kind, parent))
    return id
end

function _loop!(b, kind, index, range, body, parent)
    plate = _plate!(b, kind, index, _expr_str(range), parent)
    first_node = length(b.nodes) + 1
    first_read = length(b.reads) + 1
    push!(b.loop_vars, index)
    _walk!(b, body, plate)
    pop!(b.loop_vars)

    # A read before the first write sees the initial value on the first
    # iteration and the loop's final assignment on subsequent iterations.
    if kind == "for"
        for (reader, name, source) in @view b.reads[first_read:end]
            last = get(b.latest, name, 0)
            source < first_node <= last || continue
            parents = b.nodes[reader].direct_parents
            id = b.nodes[last].id
            id in parents || push!(parents, id)
        end
    end
    isempty(b.loop_vars) && empty!(b.reads)
end

function _walk!(b, stmt, plate)
    if stmt isa WX.Sample || stmt isa WX.Observe
        lhs = stmt.lhs
        indexed = !(lhs isa Symbol)
        used = WrenCore.get_used_symbols(stmt.rhs)
        if stmt isa WX.Sample
            sym = stmt.lhs_top_level_symbol
            kind = sym in b.conditioned ? "observed" : "latent"
            union!(used, WrenCore.get_lhs_index_symbols(lhs))
        else
            # @observe reads both sides and never assigns to the observed value.
            sym = Symbol("obs_", WX.get_top_level_symbol(lhs))
            kind = "observed"
            union!(used, WrenCore.get_used_symbols(lhs))
        end
        _record!(b, sym, kind, _expr_str(stmt.rhs), plate, used; indexed)
    elseif stmt isa WX.IID
        id = _plate!(b, "iid", "iid", _expr_str(stmt.size), plate)
        _walk!(b, stmt.tilde, id)
    elseif stmt isa WX.Batch
        _loop!(b, "batch", stmt.loop_idx, stmt.loop_iters, stmt.body, plate)
    elseif stmt isa WX.AddLogLikelihood || stmt isa WX.TrackedQuantity
        factor = stmt isa WX.AddLogLikelihood
        sym = factor ? Symbol("factor_", 1 + count(n -> n.kind == "factor", b.nodes)) : stmt.name
        kind = factor ? "factor" : "deterministic"
        _record!(b, sym, kind, _expr_str(stmt.expr), plate, WrenCore.get_used_symbols(stmt.expr))
    elseif stmt isa WX.OtherStatement
        _walk!(b, stmt.expr, plate)
    elseif stmt isa ExprLike
        _walk_expr!(b, stmt, plate)
    end
end

function _walk_expr!(b, ex, plate)
    if ex.head in (:(=), :(+=), :(-=), :(*=), :(/=))
        lhs, rhs = ex.args
        indexed = lhs isa ExprLike && lhs.head == :ref
        used = WrenCore.get_used_symbols(rhs)
        !indexed && :undef in used && return  # Skip array preallocation.
        symbols = _assigned_symbols(lhs)
        indexed && union!(used, WrenCore.get_lhs_index_symbols(_clean_expr(lhs)))
        ex.head != :(=) && !indexed && union!(used, symbols)
        # Destructuring reads every input before writing any output.
        bindings = length(symbols) > 1 ? copy(b.latest) : b.latest
        for sym in symbols
            _record!(b, sym, "deterministic", _expr_str(rhs), plate, used; indexed, bindings)
        end
    elseif ex.head == :for
        iter, body = ex.args
        simple = iter isa ExprLike && iter.head == :(=) && iter.args[1] isa Symbol
        index, range = simple ? iter.args : (:?, iter)
        _loop!(b, "for", index, range, body, plate)
    else
        args = ex.head == :if ? ex.args[2:end] : ex.args
        for arg in args
            (ex.head in (:block, :if) || arg isa WX.AbstractWrenExpr) && _walk!(b, arg, plate)
        end
    end
end

function _ancestors(parents, id; through=Returns(true))
    seen = Set{String}()
    stack = copy(parents[id])
    while !isempty(stack)
        p = pop!(stack)
        p in seen && continue
        push!(seen, p)
        through(p) && append!(stack, parents[p])
    end
    return seen
end

function _latent_parents(parents, kinds, id)
    upstream = _ancestors(parents, id; through=p -> kinds[p] == "deterministic")
    return sort!([p for p in upstream if kinds[p] == "latent"])
end

"""Extract the plated graph and collapse deterministic paths between stochastic nodes."""
function extract_dag(model)
    args = keys(model.args)
    b = _DAGBuilder(conditioned=keys(model.conditioned))
    for arg in args
        _record!(b, arg, "data", "arg", nothing, Symbol[])
    end
    for stmt in model.stmts
        _walk!(b, stmt, nothing)
    end

    referenced = Set(p for n in b.nodes for p in n.direct_parents)
    nodes = filter(n -> n.kind != "data" || n.id in referenced, b.nodes)
    edges = [(p, n.id) for n in nodes for p in n.direct_parents]
    parents = Dict(n.id => n.direct_parents for n in nodes)
    kinds = Dict(n.id => n.kind for n in nodes)
    stochastic = Dict(n.id => _latent_parents(parents, kinds, n.id) for n in nodes
                      if n.kind in ("latent", "observed", "factor"))
    return ModelDAG(string(model.name), collect(string.(args)), b.plates, nodes, edges, stochastic)
end

function dag_to_dict(dag)
    return Dict(
        "model" => dag.model_name, "args" => dag.args,
        "plates" => [Dict("id" => p.id, "label" => p.label, "index_var" => p.index_var,
                          "range_expr" => p.range_expr, "kind" => p.kind, "parent_plate" => p.parent_plate)
                     for p in dag.plates],
        "nodes" => [Dict("id" => n.id, "symbol" => string(n.symbol), "kind" => n.kind, "expr" => n.expr,
                         "plate_id" => n.plate_id, "direct_parents" => n.direct_parents)
                    for n in dag.nodes],
        "edges" => [Dict("from" => u, "to" => v) for (u, v) in dag.edges],
        "stochastic_parents" => dag.stochastic_parents,
    )
end

function _mermaid_node(n)
    label = replace("$(n.id): $(n.expr)", '"' => '\'')
    length(label) > 64 && (label = first(label, 61) * "...")
    n.kind == "latent"   && return "$(n.id)((\"$label\"))"
    n.kind == "observed" && return "$(n.id)([\"$label\"])"
    n.kind == "factor"   && return "$(n.id){{\"$label\"}}"
    return "$(n.id)[\"$label\"]"
end

function dag_to_mermaid(dag)
    io = IOBuffer()
    println(io, """
    flowchart TD
        %% Auto-generated from Wren.jl IR for $(dag.model_name)
        classDef latent fill:#e8f1fb,stroke:#2b6cb0,stroke-width:2px;
        classDef observed fill:#e2e8f0,stroke:#2d3748,stroke-width:2px;
        classDef deterministic fill:#fefcbf,stroke:#b7791f,stroke-dasharray: 4 2;
        classDef data fill:#f7fafc,stroke:#a0aec0,stroke-dasharray: 2 2;
        classDef factor fill:#fed7d7,stroke:#c53030,stroke-width:2px;
    """)

    function emit(parent, indent)
        for n in dag.nodes
            n.plate_id == parent && println(io, indent, _mermaid_node(n))
        end
        for p in dag.plates
            p.parent_plate == parent || continue
            label = replace(p.label, '"' => '\'')
            println(io, indent, "subgraph $(p.id)[\"$label\"]")
            emit(p.id, indent * "    ")
            println(io, indent, "end")
        end
    end

    emit(nothing, "    ")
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
