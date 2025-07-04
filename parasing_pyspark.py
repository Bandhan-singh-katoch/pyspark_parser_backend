import ast, json
from collections import defaultdict

def lit(n):
    if isinstance(n, ast.Str): return n.s
    if isinstance(n, ast.Constant): return n.value
    return None

def src(node):
    try: return ast.unparse(node)
    except: return None

def dfs_calls(call):
    stack = []
    cur = call
    while isinstance(cur, ast.Call):
        stack.append(cur)
        f = cur.func
        cur = f.value if isinstance(f, ast.Attribute) else None
    return list(reversed(stack))

AGGREGATION_METHODS = {'count', 'max', 'min', 'avg', 'sum', 'mean'}

def parse_agg_arg(arg):
    # Returns (expression, alias) for agg() argument
    if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) and arg.func.attr == "alias":
        # e.g., max(col('x')).alias('xmax')
        alias = lit(arg.args[0])
        exp = src(arg.func.value)
        return {"exp": exp, "alias": alias}
    else:
        # e.g., min('d'), max('c')
        return {"exp": src(arg), "alias": None}

def parse_agg_function_call(call):
    # Returns (function, arguments, alias) for .count(), .sum('x').alias('total'), etc.
    func_name = call.func.attr
    args = [src(a) for a in call.args]
    alias = None
    # Handle alias: .count().alias('cnt')
    if isinstance(call.parent, ast.Call) and isinstance(call.parent.func, ast.Attribute) and call.parent.func.attr == "alias":
        alias = lit(call.parent.args[0])
    return func_name, args, alias

def pyspark_to_flow(code: str):
    t = ast.parse(code)
    nodes, edges = [], []

    # Patch AST nodes to have parent links for alias detection
    for node in ast.walk(t):
        for child in ast.iter_child_nodes(node):
            child.parent = node

    for stmt in t.body:
        if not isinstance(stmt, ast.Assign):
            continue

        target = stmt.targets[0].id
        chain = dfs_calls(stmt.value)
        base_df = None
        bucket = defaultdict(list)
        joins = []
        op_sequence = []

        for idx, call in enumerate(chain):
            f = call.func
            op = f.attr
            if op not in op_sequence and op != 'join':
                op_sequence.append(op)

            if op == 'select':
                bucket['select'].extend(lit(a) or src(a) for a in call.args)
            elif op == 'withColumn':
                bucket['withColumn'].append({'column': lit(call.args[0]), 'expression': src(call.args[1])})
            elif op == 'withColumnRenamed':
                bucket['withColumnRenamed'].append({'from': lit(call.args[0]), 'to': lit(call.args[1])})
            elif op in ('where', 'filter'):
                bucket[op].append(src(call.args[0]))
            elif op in ('union', 'unionByName'):
                bucket[op].append({'unionWith': f.value.id, 'byName': op == 'unionByName'})
            elif op in ('groupBy', 'groupby'):
                bucket[op].extend(lit(a) or src(a) for a in call.args)
            elif op == 'agg':
                for a in call.args:
                    bucket['agg'].append(parse_agg_arg(a))
            elif op in AGGREGATION_METHODS:
                # Only treat as aggregation if after groupBy
                # if idx > 0 and chain[idx-1].func.attr in ('groupBy', 'groupby'):
                func_name, args, alias = parse_agg_function_call(call)
                if not alias:
                    if args:
                        clean_arg = args[0].replace("'", "")
                        alias = f"{func_name}_{clean_arg}"
                    else:
                        alias = ""
                exp = f"{func_name}({', '.join(args) if args else '*'})"
                bucket['agg_function'].append({'expressions': exp, 'alias': alias})
            elif op == 'join':
                right = call.args[0]
                if isinstance(right, ast.Call) and isinstance(right.func, ast.Attribute) and right.func.attr == 'alias':
                    r_alias = lit(right.args[0]); r_df = right.func.value.id
                else:
                    r_alias = None; r_df = right.id
                l_alias = None
                if isinstance(f.value, ast.Call) and isinstance(f.value.func, ast.Attribute) and f.value.func.attr == 'alias':
                    l_alias = lit(f.value.args[0])
                cond = src(call.args[1]) if len(call.args) > 1 else None
                if cond: cond = cond.replace(' & ', ' AND ').replace(' | ', ' OR ')
                jtype = lit(call.args[2]) if len(call.args) > 2 else 'inner'
                joins.append({'type':'join','joinType':jtype,
                              'left': None, 'leftAlias': l_alias,
                              'right': r_df, 'rightAlias': r_alias,
                              'condition': cond})
            if isinstance(f.value, ast.Name):
                base_df = f.value.id

        for j in joins:
            j['left'] = base_df

        meta = []
        # Insert joins in order
        for call in chain:
            if call.func.attr == 'join':
                meta.extend(joins)

        # Insert other ops in order
        for op in op_sequence:
            if op == 'withColumn':
                meta.append({'type': op, 'columns': bucket[op]})
            elif op == 'withColumnRenamed':
                meta.append({'type': op, 'columns': bucket[op]})
            elif op in ('where', 'filter'):
                meta.append({'type': op, 'conditions': bucket[op]})
            elif op == 'select':
                meta.append({'type': op, 'columns': bucket[op]})
            elif op in ('union', 'unionByName'):
                meta.append({'type': op, 'unions': bucket[op]})
            elif op in ('groupBy', 'groupby'):
                meta.append({'type': op, 'columns': bucket[op]})
            elif op == 'agg':
                meta.append({'type': 'agg', 'expressions': bucket['agg']})
            elif op == 'agg_function':
                for agg_func in bucket['agg_function']:
                    meta.append({'type': 'agg_function', **agg_func})
            # elif op != 'join':  # join already handled
            #     meta.append({'type': op})

        # Add any agg_function not already in op_sequence (for single agg after groupby)
        if 'agg_function' in bucket and 'agg_function' not in op_sequence:
            for agg_func in bucket['agg_function']:
                meta.append({'type': 'agg_function', **agg_func})

        nodes.append({'id': f"node_{target}",
                      'type': 'custom',
                      'position': {'x':300,'y':300},
                      'data': {'variable': target,
                               'operation': ' + '.join(m['type'] for m in meta),
                               'inputs': [base_df] if base_df else [],
                               'metadata': meta}})
        if base_df:
            edges.append({'id': f"e_{base_df}_to_{target}",
                          'source': f"node_{base_df}",
                          'target': f"node_{target}"})

    return {'nodes': nodes, 'edges': edges}

# demo --------------------------------------------------------------
code = """
it_order_header_status_dates_aggr = it_order_item_status_dates_doh_union\
    .groupby('sys_id','order_id') \
    .agg(
        max(col('comp_timestamp')).alias('comp_timestamp')\
        ,max(col('canc_timestamp')).alias('canc_timestamp')\
        ,max(col('caf_app_timestamp')).alias('caf_app_timestamp')\
        ,max(col('caf_pend_timestamp')).alias('caf_pend_datetime')\
        ,max(col('caf_rej_timestamp')).alias('caf_rej_timestamp')\
        )\
    .count()\
    .withColumn('comp_date', substring('comp_timestamp', 1,8))\
    .withColumn('comp_time', substring('comp_timestamp',9,6))\
"""
print(json.dumps(pyspark_to_flow(code), indent=2))
