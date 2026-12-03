"""Compact DFlash2 candidate outputs without altering the draft decoder or retained KV."""

import copy
from pathlib import Path

import onnx
import yaml
from onnx import TensorProto, helper

from QEfficient.base.onnx_transforms import BaseOnnxTransform


class DFlashCandidateOutputTransform(BaseOnnxTransform):
    _apply_with_pipeline_kwargs = True

    @classmethod
    def apply(cls, model, **kwargs):
        top_k = kwargs.get("dflash_candidate_top_k")
        if top_k is None:
            return False
        vocabulary = kwargs.get("dflash_candidate_vocab_size")
        if vocabulary is not None:
            logits = next(output for output in model.graph.output if output.name == "logits")
            dimensions = logits.type.tensor_type.shape.dim
            if len(dimensions) != 3 or dimensions[-1].dim_value not in (0, vocabulary):
                raise ValueError("Draft logits vocabulary does not match the checkpoint configuration.")
            dimensions[-1].dim_value = vocabulary
        model.CopyFrom(compact_dflash_candidates(model, top_k))
        return True


class DFlashTreeShapeCleanupTransform(BaseOnnxTransform):
    @classmethod
    def apply(cls, model, **kwargs):
        if "dflash_tree_parents" not in {value.name for value in model.graph.input}:
            return False

        def clean(graph):
            changed = bool(graph.value_info)
            del graph.value_info[:]
            for node in graph.node:
                for attribute in node.attribute:
                    if attribute.type == onnx.AttributeProto.GRAPH:
                        changed |= clean(attribute.g)
                    elif attribute.type == onnx.AttributeProto.GRAPHS:
                        for nested in attribute.graphs:
                            changed |= clean(nested)
            return changed

        changed = clean(model.graph)
        for function in model.functions:
            if hasattr(function, "value_info"):
                changed |= bool(function.value_info)
                del function.value_info[:]
            for node in function.node:
                for attribute in node.attribute:
                    if attribute.type == onnx.AttributeProto.GRAPH:
                        changed |= clean(attribute.g)
        return changed


def generate_dflash_tree_npi(onnx_path):
    path = Path(onnx_path)
    model = onnx.load(path, load_external_data=False)
    inferred = onnx.shape_inference.infer_shapes(model)
    names = []
    projections = []
    layout_ops = {
        "Cast",
        "Concat",
        "Expand",
        "Gather",
        "Identity",
        "Reshape",
        "Slice",
        "Split",
        "Squeeze",
        "Tile",
        "Transpose",
        "Unsqueeze",
        "Where",
    }
    arithmetic_ops = {
        "Abs",
        "Add",
        "Div",
        "Exp",
        "Log",
        "MatMul",
        "Max",
        "Min",
        "Mul",
        "Neg",
        "Pow",
        "Reciprocal",
        "ReduceMean",
        "ReduceSum",
        "Sigmoid",
        "Softplus",
        "Sqrt",
        "Sub",
        "Tanh",
    }

    def visit(graph, in_gdn=False):
        types = {
            value.name: value.type.tensor_type.elem_type for value in (*graph.input, *graph.output, *graph.value_info)
        }
        parameters = {value.name for value in graph.initializer}
        precise_values = {
            value.name for value in graph.input if value.name.startswith(("conv_state.", "recurrent_state."))
        }
        for node in graph.node:
            gdn = in_gdn or "linear_attn" in node.name
            projection = (
                node.op_type == "MatMul"
                and len(node.input) > 1
                and node.input[1] in parameters
                and node.input[0] not in parameters
            )
            parameter_output = (
                node.op_type == "Constant"
                or node.input
                and all(value in parameters for value in node.input if value)
                or node.op_type in layout_ops - {"Concat", "Gather", "Where"}
                and node.input
                and node.input[0] in parameters
            )
            if parameter_output:
                parameters.update(node.output)
            floating = [output for output in node.output if types.get(output) == TensorProto.FLOAT]
            precise = node.op_type in {"CustomRMSNorm", "Softmax"} or (
                gdn
                and not projection
                and node.op_type != "Conv"
                and (node.op_type in arithmetic_ops or any(value in precise_values for value in node.input))
            )
            if gdn and projection:
                projections.extend(floating)
            if precise:
                names.extend(floating)
                precise_values.update(floating)
            for attribute in node.attribute:
                if attribute.type == onnx.AttributeProto.GRAPH:
                    visit(attribute.g, gdn)

    visit(inferred.graph)
    if not names:
        raise ValueError("Tree export has no identifiable FP32 recurrent computation; refusing an unsafe compile.")
    output = path.with_name(f"{path.stem}_tree_npi.yaml")
    output.write_text(
        yaml.safe_dump(
            {
                "FP32NodeInstanceNames": list(dict.fromkeys(names)),
                "FP16NodeInstanceNames": list(dict.fromkeys(projections)),
            },
            sort_keys=False,
        )
    )
    return str(output)


def compact_dflash_candidates(model, top_k):
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("selector_top_k must be a positive integer.")
    outputs = {output.name: output for output in model.graph.output}
    if "logits" not in outputs or "selector_hidden" not in outputs:
        raise ValueError("DFlash2 candidate export requires logits and selector_hidden outputs.")
    logits = outputs["logits"]
    dimensions = logits.type.tensor_type.shape.dim
    if len(dimensions) != 3 or not dimensions[-1].dim_value:
        raise ValueError("DFlash logits must have a static vocabulary and rank three.")
    if top_k > dimensions[-1].dim_value:
        raise ValueError("selector_top_k exceeds the draft vocabulary.")
    graph = copy.deepcopy(model)
    reserved = {name for node in graph.graph.node for name in (*node.input, *node.output)}
    reserved.update(initializer.name for initializer in graph.graph.initializer)
    names = {"candidate_ids", "candidate_scores", "dflash_selector_top_k"}
    if names & reserved:
        raise ValueError("The graph already uses reserved candidate-output names.")
    graph.graph.initializer.append(helper.make_tensor("dflash_selector_top_k", TensorProto.INT64, [1], [top_k]))
    graph.graph.node.append(
        helper.make_node(
            "TopK",
            ["logits", "dflash_selector_top_k"],
            ["candidate_scores", "candidate_ids"],
            name="dflash_candidate_topk",
            axis=-1,
            largest=1,
            sorted=1,
        )
    )
    remaining = [output for output in graph.graph.output if output.name != "logits"]
    del graph.graph.output[:]
    shape = [dimension.dim_param or dimension.dim_value for dimension in dimensions[:-1]] + [top_k]
    graph.graph.output.extend(
        [
            helper.make_tensor_value_info("candidate_ids", TensorProto.INT64, shape),
            helper.make_tensor_value_info("candidate_scores", logits.type.tensor_type.elem_type, shape),
            *remaining,
        ]
    )
    metadata = graph.metadata_props.add()
    metadata.key, metadata.value = "qeff.dflash.candidate_top_k", str(top_k)
    return graph
