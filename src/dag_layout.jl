"""Check a hand-drawn layout against the stochastic dependencies in the Wren graph."""
function verify_dag_layout(dag, layout)
    errors = String[]
    ir = Dict(n.id => n for n in dag.nodes)
    nodes = Dict(n["id"] => n for n in layout["nodes"])
    length(nodes) == length(layout["nodes"]) || push!(errors, "Duplicate layout node ID")
    copies = Dict(id => String[] for id in keys(dag.stochastic_parents))

    for (id, node) in nodes
        ref = node["ir_id"]
        if !haskey(ir, ref)
            push!(errors, "$id refers to unknown IR node $ref")
            continue
        end
        kind = node["kind"]
        expected = ir[ref].kind
        if kind == "constant"
            expected in ("data", "deterministic") || push!(errors, "$id cannot be constant")
        elseif kind != expected || kind == "data"
            push!(errors, "$id has kind $kind, expected $expected")
        end
        haskey(copies, ref) && push!(copies[ref], id)
    end
    isempty(errors) || return false, errors

    parents = Dict(id => String[] for id in keys(nodes))
    kinds = Dict(id => node["kind"] for (id, node) in nodes)
    ir_parents = Dict(n.id => n.direct_parents for n in dag.nodes)
    for edge in get(layout, "edges", [])
        u, v = edge["from"], edge["to"]
        if !haskey(nodes, u) || !haskey(nodes, v)
            push!(errors, "Unknown endpoint in $u -> $v")
            continue
        end
        push!(parents[v], u)
        if kinds[u] == "constant" && nodes[u]["ir_id"] ∉ _ancestors(ir_parents, nodes[v]["ir_id"])
            push!(errors, "No IR dependency for $u -> $v")
        end
    end

    # A chain may be unrolled into several copies of the same IR variable.
    for (ref, ids) in copies
        expected = dag.stochastic_parents[ref]
        isempty(ids) && push!(errors, "Missing node $ref")
        length(ids) > 1 && ref ∉ expected && push!(errors, "Cannot unroll $ref")
        actual = Set(nodes[p]["ir_id"] for id in ids for p in _latent_parents(parents, kinds, id))
        actual == Set(expected) || push!(errors, "Parents of $ref are $actual, expected $expected")
    end
    _check_plates!(errors, dag, ir, nodes, get(layout, "plates", []))
    _check_spacing!(errors, layout["nodes"])
    return isempty(errors), errors
end

function _check_plates!(errors, dag, ir, nodes, plates)
    boxes = Dict(p["id"] => p for p in plates)
    mapped = Dict{String,String}()
    for box in plates
        ref = get(box, "ir_plate_id", nothing)
        isnothing(ref) || (mapped[ref] = box["id"])
        for id in get(box, "ir_plate_ids", [])
            mapped[id] = box["id"]
        end
    end
    required = Set(p.id for p in dag.plates if p.kind in ("batch", "iid"))
    for id in required
        haskey(mapped, id) || push!(errors, "Missing plate for $id")
    end

    for (id, node) in nodes
        ref = node["ir_id"]
        plate = get(node, "plate", nothing)
        if haskey(dag.stochastic_parents, ref)
            pid = ir[ref].plate_id
            if pid in required && plate != get(mapped, pid, nothing)
                push!(errors, "$id belongs in the plate for $pid")
            elseif isnothing(pid) && !isnothing(plate)
                push!(errors, "$id should be outside all plates")
            end
        end
        isnothing(plate) && continue
        if !haskey(boxes, plate)
            push!(errors, "Unknown plate $plate for $id")
            continue
        end
        box = boxes[plate]
        x, y = node["x"] - box["x"], node["y"] - box["y"]
        0 <= x <= box["w"] && 0 <= y <= box["h"] || push!(errors, "$id lies outside $plate")
    end
end

function _check_spacing!(errors, nodes)
    radius(node) = node["kind"] == "constant" ? 9 : 19
    for i in eachindex(nodes), j in (i+1):length(nodes)
        a, b = nodes[i], nodes[j]
        if hypot(a["x"] - b["x"], a["y"] - b["y"]) < radius(a) + radius(b)
            push!(errors, "Nodes $(a["id"]) and $(b["id"]) overlap")
        end
    end
end
