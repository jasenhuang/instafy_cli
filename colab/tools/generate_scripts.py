#!/usr/bin/env python3
"""Generate explicit in-process ComfyUI script workflows and colab/script_catalog.json."""
import hashlib
import json
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent.parent
MANUAL = {'pony/pony_t2i.json'}
PRIMITIVE_TYPES = {'PrimitiveInt', 'PrimitiveFloat', 'PrimitiveBoolean', 'PrimitiveStringMultiline'}
SINK_NODE_TYPES = {'SaveImage', 'SaveImageAdvanced', 'SaveVideo', 'VHS_VideoCombine'}


def is_link(value):
    return (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], int)
        and not isinstance(value[1], bool)
    )


def node_var(node_id):
    return 'n' + re.sub(r'[^0-9A-Za-z_]', '_', str(node_id))


def script_name(workflow):
    return Path(workflow).with_suffix('.py').as_posix()


def param_schema(workflow, key):
    h3 = workflow.startswith('pi-H3/') or workflow.startswith('minimax_h3/')
    if key == 'seed':
        return {'type': 'integer', 'min': 0, 'max': 18446744073709551615}
    if key in ('width', 'height'):
        return {'type': 'integer', 'min': 32, 'max': 8192, 'multiple_of': 32 if h3 else 8}
    if key == 'frames':
        if workflow.startswith('pi-H3/'):
            return {'type': 'integer', 'min': 124, 'max': 362, 'multiple_of': 17, 'remainder': 5}
        return {'type': 'integer', 'min': 5, 'max': 3600}
    if key == 'steps':
        return {'type': 'integer', 'min': 1, 'max': 10000}
    if key == 'cfg':
        return {'type': 'number', 'min': 0, 'max': 100}
    if key == 'fps':
        if h3:
            return {'type': 'number', 'min': 24, 'max': 24}
        return {'type': 'number', 'min': 0.001}
    if key == 'seconds':
        return {'type': 'number', 'min': 0.001}
    return {'type': 'number'}


def remove_unused_reference_links(graph, ref_nodes, minimum):
    """Return node set reachable from sinks after dropping optional ref loaders not supplied."""
    # This helper is only used to determine static ordering; all reference loaders appear in
    # the generated script conditionally, and downstream links are conditional in the code.
    sinks = [nid for nid, node in graph.items() if node['class_type'] in SINK_NODE_TYPES]
    if not sinks:
        raise ValueError('Workflow has no output node')
    reachable = set()

    def collect(node_id):
        if node_id in reachable:
            return
        if node_id not in graph:
            raise ValueError(f'Workflow references missing node {node_id}')
        reachable.add(node_id)
        for value in graph[node_id]['inputs'].values():
            if is_link(value):
                collect(value[0])

    for sink in sinks:
        collect(sink)
    return sinks, reachable


def module_text(workflow, graph, mapping):
    bindings = mapping['bindings']
    references = mapping['references']
    cell_binding = {}
    for key, places in bindings.items():
        for node_id, field in places:
            cell_binding[(node_id, field)] = key
    ref_nodes = {}
    for kind in ('images', 'videos'):
        for index, (node_id, field) in enumerate(references[kind]):
            ref_nodes[node_id] = (kind, index, field)

    local_params = {}
    for key, places in bindings.items():
        if key in ('prompt', 'negative_prompt'):
            continue
        defaults = [graph[node_id]['inputs'][field] for node_id, field in places]
        if any(is_link(value) for value in defaults):
            continue
        if all(value == defaults[0] for value in defaults):
            if not key.isidentifier() or key in ('ctx', 'params', 'refs', 'prompt', 'negative_prompt'):
                continue
            local_params[key] = defaults[0]

    def param_expr(key, default_value):
        if key == 'prompt':
            return 'prompt'
        if key == 'negative_prompt':
            return 'negative_prompt'
        if key in local_params:
            return key
        if is_link(default_value):
            raise ValueError(f'Binding {key} points at a link without a literal default')
        return f'params.get({key!r}, {default_value!r})'

    def value_expr(value, node_id=None, field=None):
        if node_id is not None and (node_id, field) in cell_binding:
            key = cell_binding[(node_id, field)]
            return param_expr(key, value), None
        if is_link(value):
            source, index = value
            source_var = node_var(source)
            optional = source if source in ref_nodes else None
            return f'{source_var}[{index}]', optional
        return repr(value), None

    sinks, reachable = remove_unused_reference_links(graph, ref_nodes, mapping['minimum_references'])
    order = []
    visited = set()
    active = set()

    def visit(node_id):
        if node_id in visited:
            return
        if node_id in active:
            raise ValueError(f'Workflow contains a cycle at node {node_id}')
        active.add(node_id)
        for value in graph[node_id]['inputs'].values():
            if is_link(value):
                visit(value[0])
        active.remove(node_id)
        visited.add(node_id)
        order.append(node_id)

    for sink in sinks:
        visit(sink)

    lines = [
        f'"""Script implementation of {workflow} (explicit in-process ComfyUI node calls)."""',
        '',
        f'NAME = {workflow!r}',
        '',
        '',
        'def run(ctx, params, refs):',
        '    ctx.prepare_comfy()',
        '    prompt = params["prompt"]',
        '    negative_prompt = params.get("negative_prompt", "")',
        '    ref_images = refs.get("images", [])',
        '    ref_videos = refs.get("videos", [])',
    ]
    for key, default in local_params.items():
        lines.append(f'    {key} = params.get({key!r}, {default!r})')
    for kind, prefix in (('images', 'img'), ('videos', 'vid')):
        for index, (node_id, field) in enumerate(references[kind]):
            lines.append(
                f'    {prefix}_{index} = ctx.stage_input(ref_{kind}[{index}], {kind!r}, {index}) '
                f'if len(ref_{kind}) > {index} else None'
            )
    lines.append('')

    for node_id in order:
        node = graph[node_id]
        class_type = node['class_type']
        var = node_var(node_id)
        inputs = node['inputs']

        if node_id in ref_nodes:
            kind, index, field = ref_nodes[node_id]
            prefix = 'img' if kind == 'images' else 'vid'
            ref_var = f'{prefix}_{index}'
            args_lines = []
            entries = []
            for name, value in inputs.items():
                if name == field:
                    expr = ref_var
                    optional = None
                else:
                    expr, optional = value_expr(value, node_id, name)
                entries.append((name, expr, optional))
            if any(optional or not name.isidentifier() for name, _, optional in entries):
                lines.append(f'    {var} = None')
                lines.append(f'    if {ref_var} is not None:')
                lines.append('        args = {')
                for name, expr, optional in entries:
                    if optional is None:
                        lines.append(f'            {name!r}: {expr},')
                lines.append('        }')
                for name, expr, optional in entries:
                    if optional is not None:
                        lines.append(f'        if {node_var(optional)} is not None:')
                        lines.append(f'            args[{name!r}] = {expr}')
                lines.append(f'        {var} = ctx.call_node({class_type!r}, **args)')
            else:
                lines.append(f'    {var} = None')
                lines.append(f'    if {ref_var} is not None:')
                if entries:
                    lines.append(f'        {var} = ctx.call_node(')
                    lines.append(f'            {class_type!r},')
                    for name, expr, _ in entries:
                        lines.append(f'            {name}={expr},')
                    lines.append('        )')
                else:
                    lines.append(f'        {var} = ctx.call_node({class_type!r})')
            lines.append('')
            continue

        if class_type in PRIMITIVE_TYPES and set(inputs) == {'value'}:
            value = inputs['value']
            expr, _ = value_expr(value, node_id, 'value')
            lines.append(f'    {var} = ({expr},)')
            continue

        if class_type == 'ComfySwitchNode':
            switch_value = inputs['switch']
            switch_expr, _ = value_expr(switch_value, node_id, 'switch')
            on_false_expr, _ = value_expr(inputs['on_false'], node_id, 'on_false')
            on_true_expr, _ = value_expr(inputs['on_true'], node_id, 'on_true')
            if not is_link(switch_value):
                branch = on_true_expr if switch_value else on_false_expr
                lines.append(f'    {var} = ({branch},)')
            else:
                lines.append(f'    {var} = ({on_true_expr},) if {switch_expr} else ({on_false_expr},)')
            continue

        entries = []
        for name, value in inputs.items():
            expr, optional = value_expr(value, node_id, name)
            entries.append((name, expr, optional))
        has_dict_form = any(name and (not str(name).isidentifier()) or optional for name, _, optional in entries)
        if has_dict_form:
            normal = [(name, expr) for name, expr, optional in entries if optional is None]
            conditional = [(name, expr, optional) for name, expr, optional in entries if optional is not None]
            lines.append('    args = {')
            for name, expr in normal:
                lines.append(f'        {name!r}: {expr},')
            lines.append('    }')
            for name, expr, optional in conditional:
                lines.append(f'    if {node_var(optional)} is not None:')
                lines.append(f'        args[{name!r}] = {expr}')
            lines.append(f'    {var} = ctx.call_node({class_type!r}, **args)')
        elif entries:
            lines.append(f'    {var} = ctx.call_node(')
            lines.append(f'        {class_type!r},')
            for name, expr, _ in entries:
                lines.append(f'        {name}={expr},')
            lines.append('    )')
        else:
            lines.append(f'    {var} = ctx.call_node({class_type!r})')

    lines.append('    return ctx.collect_outputs()')
    lines.append('')
    return '\n'.join(lines)


def main():
    catalog = json.loads((BASE / 'task_catalog.json').read_text())
    source_cfg = json.loads((BASE / 'sources.json').read_text())
    workflows = {}
    for workflow, mapping in sorted(catalog['workflows'].items()):
        bundle_path = BASE / 'workflows' / workflow
        bundle = json.loads(bundle_path.read_text())
        graph = bundle['graph']
        for key, places in mapping['bindings'].items():
            for node_id, field in places:
                assert node_id in graph and field in graph[node_id]['inputs'], (workflow, key, node_id, field)
        for kind, slots in mapping['references'].items():
            for node_id, field in slots:
                assert node_id in graph and field in graph[node_id]['inputs'], (workflow, kind, node_id, field)
        target = BASE / 'workflows' / script_name(workflow)
        target.parent.mkdir(parents=True, exist_ok=True)
        if workflow not in MANUAL:
            target.write_text(module_text(workflow, graph, mapping))
        params = {
            key: param_schema(workflow, key)
            for key in sorted(mapping['bindings'])
            if key not in ('prompt', 'negative_prompt')
        }
        references = {
            kind: {'min': mapping['minimum_references'][kind], 'max': len(mapping['references'][kind])}
            for kind in ('images', 'videos')
        }
        workflows[workflow] = {
            'script': script_name(workflow),
            'script_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
            'negative_prompt': 'negative_prompt' in mapping['bindings'],
            'params': params,
            'references': references,
            'models': bundle['models'],
            'plugins': bundle['nodes'],
        }
        blockers = {
            'missing_models': [n for n in bundle['models'] if not source_cfg['models'].get(n, {}).get('sources')],
            'missing_plugins': [n for n in bundle['nodes'] if not source_cfg['plugins'].get(n, {}).get('ref')],
        }
        if any(blockers.values()):
            print('WARN', workflow, blockers)
    out = BASE / 'script_catalog.json'
    out.write_text(json.dumps({
        'schema_version': 1,
        'workflows': workflows,
    }, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    print(f'Generated {len(workflows)} script catalog entries in {out}')


if __name__ == '__main__':
    main()
