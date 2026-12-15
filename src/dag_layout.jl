# Verified Bishop-Style DAG Layout Equivalence Checker
#
# Separates probabilistic SEMANTICS (`generated/dags/.../dag.json`, owned by Wren IR) from
# pictorial PRESENTATION (`pretty_dag.json`, LLM-authored & CI-verified).
#
# Guarantees checked in CI:
#   1. Bijection on stochastic/observed/factor nodes (allowing unrolling ONLY for
#      loop-carried Markov IR nodes where `id in stochastic_parents[id]`).
#   2. Strict kind preservation (latent/observed/factor/deterministic/constant).
#   3. Exact transitive stochastic parent equivalence after contracting shown
#      deterministic intermediates: Pa_layout(v) == Pa_IR(v) for all v ∈ V_L ∪ V_O.
#   4. Constant/covariate edge soundness against IR transitive data dependencies.
#   5. Plate membership soundness (for batch/iid plates) & geometric containment.
#   6. Minimum pairwise node spacing (no overlapping Bishop circles).

const _LAYOUT_KINDS = ("latent", "observed", "deterministic", "constant", "factor")

function _ir_transitive_ancestors(dag::ModelDAG)
    parents_map = Dict{String,Vector{String}}()
    for n in dag.nodes
        parents_map[n.id] = copy(n.direct_parents)
    end
    ancestors = Dict{String,Set{String}}()
    for n in dag.nodes
        seen = Set{String}()
        stack = copy(n.direct_parents)
        while !isempty(stack)
            p = pop!(stack)
            p in seen && continue
            push!(seen, p)
            for gp in get(parents_map, p, String[])
                gp in seen || push!(stack, gp)
            end
        end
        ancestors[n.id] = seen
    end
    return ancestors
end

"""
    verify_dag_layout(dag::ModelDAG, layout::AbstractDict) -> (ok::Bool, messages::Vector{String})

Prove that a presentation-layer `pretty_dag.json` is graphically equivalent to the
ground-truth Wren IR `ModelDAG`, and satisfies plate & non-overlap invariants.
"""
function verify_dag_layout(dag::ModelDAG, layout::AbstractDict)
    msgs = String[]
    ok = true

    ir_nodes = Dict(n.id => n for n in dag.nodes)
    ir_plates = Dict(p.id => p for p in dag.plates)
    ir_ancestors = _ir_transitive_ancestors(dag)

    lnodes_raw = get(layout, "nodes", Any[])
    ledges_raw = get(layout, "edges", Any[])
    lplates_raw = get(layout, "plates", Any[])

    lnode_by_id = Dict{String,Dict{String,Any}}()
    ir_to_layout_ids = Dict{String,Vector{String}}()

    # 1. Node existence, unique IDs, valid IR mapping, kind preservation
    for raw in lnodes_raw
        nid = String(raw["id"])
        ir_id = String(raw["ir_id"])
        kind = String(raw["kind"])
        if haskey(lnode_by_id, nid)
            push!(msgs, "dag_layout: duplicate layout node id '$nid'")
            ok = false
            continue
        end
        lnode_by_id[nid] = raw
        push!(get!(Vector{String}, ir_to_layout_ids, ir_id), nid)

        if !(kind in _LAYOUT_KINDS)
            push!(msgs, "dag_layout: node '$nid' has invalid kind '$kind'")
            ok = false
            continue
        end
        if !haskey(ir_nodes, ir_id)
            push!(msgs, "dag_layout: node '$nid' references unknown IR node '$ir_id'")
            ok = false
            continue
        end

        ir_kind = ir_nodes[ir_id].kind
        kind_ok = if kind == "constant"
            ir_kind == "data" || ir_kind == "deterministic"
        else
            kind == ir_kind
        end
        if !kind_ok
            push!(msgs, "dag_layout: node '$nid' kind '$kind' mismatches IR node '$ir_id' kind '$ir_kind'")
            ok = false
        end
    end

    # 2. Complete coverage of stochastic/observed/factor IR nodes + Markov unrolling rule
    stoch_ir_ids = [n.id for n in dag.nodes if n.kind in ("latent", "observed", "factor")]
    for ir_id in stoch_ir_ids
        copies = get(ir_to_layout_ids, ir_id, String[])
        if isempty(copies)
            push!(msgs, "dag_layout: missing required IR stochastic/observed node '$ir_id'")
            ok = false
        elseif length(copies) > 1
            is_markov = ir_id in get(dag.stochastic_parents, ir_id, String[])
            if !is_markov
                push!(msgs, "dag_layout: non-Markov IR node '$ir_id' cannot be duplicated ($copies)")
                ok = false
            end
        end
    end

    # 3. Edge validity & exact transitive stochastic parent equivalence Pa_layout(v) == Pa_IR(v)
    layout_parents = Dict{String,Vector{String}}(nid => String[] for nid in keys(lnode_by_id))
    for e in ledges_raw
        u = String(e["from"])
        v = String(e["to"])
        if !haskey(lnode_by_id, u) || !haskey(lnode_by_id, v)
            push!(msgs, "dag_layout: edge $u -> $v references unknown layout node")
            ok = false
            continue
        end
        push!(layout_parents[v], u)

        # If edge starts from a constant/data node, verify it is a genuine IR ancestor of target
        u_node = lnode_by_id[u]
        v_node = lnode_by_id[v]
        if String(u_node["kind"]) == "constant"
            u_ir = String(u_node["ir_id"])
            v_ir = String(v_node["ir_id"])
            if !(u_ir in get(ir_ancestors, v_ir, Set{String}()))
                push!(msgs, "dag_layout: hallucinated constant edge $u ($u_ir) -> $v ($v_ir) not supported by IR")
                ok = false
            end
        end
    end

    # Compute projected stochastic parent sets by contracting any shown deterministic nodes
    proj_parents = Dict{String,Set{String}}(ir_id => Set{String}() for ir_id in stoch_ir_ids)
    for (nid, node) in lnode_by_id
        kind = String(node["kind"])
        kind in ("latent", "observed", "factor") || continue
        target_ir = String(node["ir_id"])

        visited = Set{String}()
        stack = copy(layout_parents[nid])
        while !isempty(stack)
            pid = pop!(stack)
            pid in visited && continue
            push!(visited, pid)
            pnode = lnode_by_id[pid]
            pkind = String(pnode["kind"])
            if pkind == "latent"
                push!(proj_parents[target_ir], String(pnode["ir_id"]))
            elseif pkind == "deterministic"
                for gp in layout_parents[pid]
                    gp in visited || push!(stack, gp)
                end
            end
        end
    end

    for ir_id in stoch_ir_ids
        expected = sort!(copy(get(dag.stochastic_parents, ir_id, String[])))
        actual = sort!(collect(get(proj_parents, ir_id, Set{String}())))
        if expected != actual
            push!(
                msgs,
                "dag_layout: stochastic parent mismatch for '$ir_id': IR=$expected vs layout=$actual",
            )
            ok = false
        end
    end

    # 4. Plate soundness (batch & iid plates) and geometric bounding-box containment
    lplate_by_id = Dict{String,Dict{String,Any}}()
    ir_plate_to_lplate = Dict{String,String}()
    for lp in lplates_raw
        pid = String(lp["id"])
        lplate_by_id[pid] = lp
        ir_pid = get(lp, "ir_plate_id", nothing)
        if ir_pid !== nothing
            ir_plate_to_lplate[String(ir_pid)] = pid
        end
        for ir_pid_item in get(lp, "ir_plate_ids", Any[])
            ir_plate_to_lplate[String(ir_pid_item)] = pid
        end
    end

    for p in dag.plates
        p.kind in ("batch", "iid") || continue
        if !haskey(ir_plate_to_lplate, p.id)
            push!(msgs, "dag_layout: missing layout plate for IR $(p.kind) plate '$(p.id)' ($(p.label))")
            ok = false
        end
    end

    for (nid, node) in lnode_by_id
        ir_id = String(node["ir_id"])
        ir_node = get(ir_nodes, ir_id, nothing)
        ir_node === nothing && continue
        lpid = get(node, "plate", nothing)
        lpid_str = lpid === nothing ? nothing : String(lpid)

        # Check batch/iid plate membership for stochastic/observed nodes
        if ir_node.kind in ("latent", "observed", "factor")
            ir_pid = ir_node.plate_id
            if ir_pid !== nothing && haskey(ir_plates, ir_pid) && ir_plates[ir_pid].kind in ("batch", "iid")
                expected_lpid = get(ir_plate_to_lplate, ir_pid, nothing)
                if lpid_str != expected_lpid
                    push!(msgs, "dag_layout: node '$nid' must belong to plate '$expected_lpid' (got $(repr(lpid_str)))")
                    ok = false
                end
            elseif ir_pid === nothing && lpid_str !== nothing
                push!(msgs, "dag_layout: unplated IR node '$nid' placed inside plate '$lpid_str'")
                ok = false
            end
        end

        # Geometric containment inside declared plate rectangle
        if lpid_str !== nothing
            if !haskey(lplate_by_id, lpid_str)
                push!(msgs, "dag_layout: node '$nid' references unknown plate '$lpid_str'")
                ok = false
            else
                pl = lplate_by_id[lpid_str]
                x, y = Float64(node["x"]), Float64(node["y"])
                px, py, pw, ph = Float64(pl["x"]), Float64(pl["y"]), Float64(pl["w"]), Float64(pl["h"])
                if !(px <= x <= px + pw && py <= y <= py + ph)
                    push!(msgs, "dag_layout: node '$nid' at ($x, $y) lies outside plate '$lpid_str' box [$px..$(px+pw), $py..$(py+ph)]")
                    ok = false
                end
            end
        end
    end

    # 5. Pairwise non-overlap check (aesthetic anti-slop)
    circle_nodes = [(nid, Float64(n["x"]), Float64(n["y"]), String(n["kind"])) for (nid, n) in lnode_by_id]
    for i in 1:length(circle_nodes)
        for j in (i + 1):length(circle_nodes)
            id1, x1, y1, k1 = circle_nodes[i]
            id2, x2, y2, k2 = circle_nodes[j]
            min_dist = (k1 == "constant" && k2 == "constant") ? 18.0 :
                       (k1 == "constant" || k2 == "constant") ? 28.0 : 38.0
            dist = hypot(x1 - x2, y1 - y2)
            if dist < min_dist
                push!(msgs, "dag_layout: nodes '$id1' and '$id2' overlap (dist=$(round(dist; digits=1)) < $min_dist)")
                ok = false
            end
        end
    end

    return ok, msgs
end
