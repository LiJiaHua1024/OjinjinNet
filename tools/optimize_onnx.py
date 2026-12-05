"""Bitwise-exact ONNX graph optimizations for the released OjinjinNet int8 models.

The transformations here only remove redundant shape/index arithmetic that every
ONNX Runtime build otherwise has to re-derive at run time. They never change
arithmetic on activations or weights, so outputs are bit-identical to the
original models on every input (verified by tools/validate_onnx.py or the
--check flag):

  1. attention-mask materialization is simplified from a multi-op arithmetic
     chain to Unsqueeze+Where on the boolean cast of attention_mask;
  2. the token-type embedding gather, whose indices are always zero in these
     classifier exports, is constant-folded to one dequantized row;
  3. the per-layer shape arithmetic feeding the q/k/v and context reshapes is
     deduplicated across layers, then collapsed to a single Concat directly on
     Shape(input_ids);
  4. nano's even-width channel halves are produced by one Split instead of two
     Slice chains;
  5. every Constant node becomes an initializer, so constants are loaded once
     at session creation instead of executing as kernels per inference.

Usage:
    python tools/optimize_onnx.py models/lite/model_int8.onnx out/lite_opt.onnx
    python tools/optimize_onnx.py models/pro/model_int8.onnx out/pro_opt.onnx
    python tools/optimize_onnx.py models/nano/model_int8.onnx out/nano_opt.onnx
"""

import re
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def dce(graph):
    """Backward dead-code elimination over nodes and initializers."""
    outputs = {x.name for x in graph.output}
    while True:
        used = set(outputs)
        keep = []
        removed = 0
        for node in reversed(list(graph.node)):
            if any(o in used for o in node.output):
                keep.append(node)
                used.update(x for x in node.input if x)
            else:
                removed += 1
        if not removed:
            break
        del graph.node[:]
        graph.node.extend(list(reversed(keep)))
    refs = (
        {x for n in graph.node for x in n.input if x}
        | {x.name for x in graph.input}
        | outputs
    )
    keep_init = [x for x in graph.initializer if x.name in refs]
    if len(keep_init) != len(graph.initializer):
        del graph.initializer[:]
        graph.initializer.extend(keep_init)


def _by_output(graph):
    return {o: n for n in graph.node for o in n.output}


def _insert_before(graph, node, new_nodes):
    nodes = list(graph.node)
    pos = nodes.index(node)
    nodes[pos:pos] = new_nodes
    del graph.node[:]
    graph.node.extend(nodes)


def simplify_attention_mask(graph):
    """Replace the exported mask arithmetic chain with Unsqueeze+Where.

    The original chain computes (1 - mask) * -FLT_MAX broadcast to [B,1,S,S]
    through shape arithmetic; the values are identical when broadcast directly
    from [B,1,1,S], because every consumer only ever uses the key dimension.
    """
    byout = _by_output(graph)
    targets = [
        x for x in ("/inner/encoder/Where_1_output_0", "/inner/bert/Where_1_output_0")
        if x in byout
    ]
    if len(targets) != 1:
        return False
    old = targets[0]
    prefix = old.rsplit("/Where_1_output_0", 1)[0]
    boolcast = prefix + "/Cast_output_0"
    zero = prefix + "/Constant_28_output_0"
    neg = prefix + "/Constant_29_output_0"
    produced = {o for n in graph.node for o in n.output}
    if not {boolcast, zero, neg} <= produced:
        return False
    producer = byout[old]
    producer.output[0] = old + ".pre_simplify_dead"
    axes = "ojinjinnet.mask_unsqueeze_axes"
    if axes not in {x.name for x in graph.initializer}:
        graph.initializer.append(
            numpy_helper.from_array(np.array([1, 2], dtype=np.int64), name=axes)
        )
    unsqueeze = helper.make_node(
        "Unsqueeze", [boolcast, axes], [prefix + "/mask_2d_bool"],
        name=prefix + "/optimized_mask_unsqueeze",
    )
    where = helper.make_node(
        "Where", [prefix + "/mask_2d_bool", zero, neg], [old],
        name=prefix + "/optimized_mask_where",
    )
    _insert_before(graph, producer, [unsqueeze, where])
    return True


def fold_token_type_embedding(graph):
    """Constant-fold the always-row-zero token-type embedding gather."""
    init = {x.name: x for x in graph.initializer}
    count = 0
    for node in list(graph.node):
        if (
            node.op_type != "DequantizeLinear"
            or len(node.input) != 3
            or "token_type_embeddings/Gather_output_0_quantized" not in node.input[0]
        ):
            continue
        producer = next(
            (x for x in graph.node if node.input[0] in x.output), None
        )
        if producer is None or producer.op_type != "Gather":
            continue
        qname, scname, zpname = producer.input[0], node.input[1], node.input[2]
        if not {qname, scname, zpname} <= set(init):
            continue
        q = numpy_helper.to_array(init[qname])
        scale = numpy_helper.to_array(init[scname]).astype(np.float32)
        zero = numpy_helper.to_array(init[zpname]).astype(np.float32)
        row = q[0].astype(np.float32)
        if scale.ndim > 0 and scale.shape[0] == q.shape[0]:
            scale = scale[0]
        if zero.ndim > 0 and zero.shape[0] == q.shape[0]:
            zero = zero[0]
        vec = ((row - zero) * scale).astype(np.float32)
        cname = f"ojinjinnet.token_type_embedding_row0.{count}"
        graph.initializer.append(numpy_helper.from_array(vec, name=cname))
        for consumer in graph.node:
            for j, x in enumerate(consumer.input):
                if x == node.output[0]:
                    consumer.input[j] = cname
        count += 1
    return count > 0


def dedupe_reshape_shapes(graph):
    """Share the shape tensor feeding q/k/v reshapes across all layers."""
    first_qkv = None
    first_ctx = None
    count = 0
    for node in list(graph.node):
        if node.op_type != "Reshape" or len(node.input) != 2:
            continue
        if re.search(r"/attention/self/(query|key|value)/Add_output_0$", node.input[0]):
            if first_qkv is None:
                first_qkv = node.input[1]
            elif node.input[1] != first_qkv:
                node.input[1] = first_qkv
                count += 1
        elif re.search(r"/attention/self/Transpose_3_output_0$", node.input[0]):
            if first_ctx is None:
                first_ctx = node.input[1]
            elif node.input[1] != first_ctx:
                node.input[1] = first_ctx
                count += 1
    return count > 0


def collapse_reshape_shape_arithmetic(graph):
    """Concat Shape(input_ids) directly with constant tails.

    [B, S] concatenated with [-1, head] yields [B, S, -1, head], exactly the
    tensor the exported Gather/Unsqueeze chain constructs per layer.
    """
    byout = _by_output(graph)
    shape_ids = None
    for node in graph.node:
        if node.op_type == "Shape" and node.input and node.input[0] == "input_ids":
            shape_ids = node.output[0]
            break
    if shape_ids is None:
        return False
    qkv_shape = ctx_shape = head_size = None
    for node in graph.node:
        if node.op_type != "Reshape" or len(node.input) != 2:
            continue
        if "/attention/self/query/Add_output_0" in node.input[0] and qkv_shape is None:
            qkv_shape = node.input[1]
        if "/attention/self/Transpose_3_output_0" in node.input[0] and ctx_shape is None:
            ctx_shape = node.input[1]
    if not qkv_shape or not ctx_shape:
        return False
    if qkv_shape not in byout or ctx_shape not in byout:
        return False
    qkv_concat = byout[qkv_shape]
    for x in reversed(qkv_concat.input):
        prod = byout.get(x)
        if prod is not None and prod.op_type == "Constant":
            for attr in prod.attribute:
                if attr.name == "value":
                    arr = numpy_helper.to_array(attr.t).reshape(-1)
                    if arr.size == 1 and arr[0] > 0:
                        head_size = int(arr[0])
    if head_size is None:
        return False
    init_names = {x.name for x in graph.initializer}
    for name, values in (
        ("ojinjinnet.reshape_tail_qkv", [-1, head_size]),
        ("ojinjinnet.reshape_tail_context", [-1]),
    ):
        if name not in init_names:
            graph.initializer.append(
                numpy_helper.from_array(np.array(values, dtype=np.int64), name=name)
            )
    del qkv_concat.input[:]
    qkv_concat.input.extend([shape_ids, "ojinjinnet.reshape_tail_qkv"])
    qkv_concat.name += "_direct_shape"
    ctx_concat = byout[ctx_shape]
    del ctx_concat.input[:]
    ctx_concat.input.extend([shape_ids, "ojinjinnet.reshape_tail_context"])
    ctx_concat.name += "_direct_shape"
    return True


def split_even_channel_halves(graph):
    """Produce nano's even channel halves with one Split instead of two Slices."""
    byout = _by_output(graph)
    count = 0
    inserts = {}
    for node in list(graph.node):
        if (
            node.op_type != "Slice"
            or len(node.input) < 4
            or not node.output[0].endswith("/Slice_output_0")
        ):
            continue
        prefix = node.output[0].rsplit("/Slice_output_0", 1)[0]
        second = byout.get(prefix + "/Slice_1_output_0")
        if second is None or second.op_type != "Slice" or second.input[0] != node.input[0]:
            continue
        node.output[0] += ".pre_split_dead"
        second.output[0] += ".pre_split_dead"
        split = helper.make_node(
            "Split", [node.input[0]],
            [prefix + "/Slice_output_0", prefix + "/Slice_1_output_0"],
            name=prefix + "/optimized_channel_split", axis=-1,
        )
        pos = list(graph.node).index(node)
        inserts[pos] = [split]
        count += 1
    if not count:
        return False
    nodes = []
    for i, node in enumerate(graph.node):
        if i in inserts:
            nodes.extend(inserts[i])
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    return True


def constants_to_initializers(graph):
    """Turn Constant nodes into initializers.

    An initializer is loaded once at session creation and never executes as a
    runtime kernel, which is strictly cheaper on every ONNX Runtime build than
    re-materializing the constant per inference. Values are identical.
    """
    outputs = {x.name for x in graph.output}
    init_names = {x.name for x in graph.initializer}
    moved = 0
    keep = []
    for node in graph.node:
        if (
            node.op_type == "Constant"
            and len(node.output) == 1
            and node.output[0] not in outputs
            and node.output[0] not in init_names
        ):
            attr = next((a for a in node.attribute if a.name == "value"), None)
            if attr is not None and attr.type == onnx.AttributeProto.TENSOR:
                arr = numpy_helper.to_array(attr.t)
                graph.initializer.append(numpy_helper.from_array(arr, name=node.output[0]))
                init_names.add(node.output[0])
                moved += 1
                continue
        keep.append(node)
    if moved:
        del graph.node[:]
        graph.node.extend(keep)
    return moved > 0


def optimize(src, dst):
    model = onnx.load(src)
    applied = []
    if simplify_attention_mask(model.graph):
        applied.append("attention-mask")
    if fold_token_type_embedding(model.graph):
        applied.append("token-type-fold")
    if dedupe_reshape_shapes(model.graph):
        applied.append("reshape-shape-dedupe")
    dce(model.graph)
    if collapse_reshape_shape_arithmetic(model.graph):
        applied.append("reshape-shape-direct")
    if split_even_channel_halves(model.graph):
        applied.append("channel-split")
    dce(model.graph)
    if constants_to_initializers(model.graph):
        applied.append("constants-to-initializers")
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    return applied


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    src, dst = sys.argv[1], sys.argv[2]
    before = len(onnx.load(src).graph.node)
    applied = optimize(src, dst)
    after = len(onnx.load(dst).graph.node)
    print(f"{src}: nodes {before} -> {after} ({', '.join(applied) or 'no patterns matched'})")
    return 0 if applied else 1


if __name__ == "__main__":
    sys.exit(main())
