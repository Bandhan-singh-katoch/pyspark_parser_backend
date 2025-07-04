import ast, json
from collections import defaultdict

def lit(n):
    # Extracts literal value from AST node
    if isinstance(n, ast.Str): return n.s
    if isinstance(n, ast.Constant): return n.value
    return None

def src(node):
    # Returns source code for an AST node, if possible
    try: return ast.unparse(node)
    except: return None

def dfs_calls(call):
    # Traverses chained calls and returns them in order (base to top)
    stack = []
    cur = call
    while isinstance(cur, ast.Call):
        stack.append(cur)
        f = cur.func
        cur = f.value if isinstance(f, ast.Attribute) else None
    return list(reversed(stack))

# Set of aggregation method names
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
    # Parse the code into AST
    t = ast.parse(code)
    nodes, edges = [], []
    node_id = 0  # Unique integer id for each node
    var_to_id = {}  # Maps variable name to node id

    # Patch AST nodes to have parent links (for alias detection in parse_agg_function_call)
    for node in ast.walk(t):
        for child in ast.iter_child_nodes(node):
            child.parent = node
       
    # Process each assignment in the code
    for stmt in t.body:
        if not isinstance(stmt, ast.Assign):
            continue # Skip non-assignment statements
        
        target = stmt.targets[0].id  # The variable being assigned
        chain = dfs_calls(stmt.value)  # The chain of calls for this assignment
        base_df = None  # The base DataFrame variable name
        bucket = defaultdict(list)  # Collects arguments for each operation
        joins = []  # List to store join information
        op_sequence = []  # Order of operations for this statement
        input_dfs = set()  # Set of all DataFrames used as input

        
        # Traverse the call chain and collect operation details
        for idx, call in enumerate(chain):
            f = call.func
            op = f.attr
            if op not in op_sequence and op != 'join':
                op_sequence.append(op)

            # Collect arguments for each operation type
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
                bucket['groupBy'].extend(lit(a) or src(a) for a in call.args)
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
                # Process join: extract left/right DataFrames, aliases, join type, and condition
                right = call.args[0]
                r_alias = None
                r_df = None
                is_broadcast = False
            
                # Handle broadcast join: broadcast(df).alias('b')
                if (
                    isinstance(right, ast.Call)
                    and isinstance(right.func, ast.Attribute)
                    and right.func.attr == 'alias'
                    and isinstance(right.func.value, ast.Call)
                    and isinstance(right.func.value.func, ast.Name)
                    and right.func.value.func.id == 'broadcast'
                ):
                    # right = broadcast(df).alias('b')
                    r_alias = lit(right.args[0])
                    r_df = right.func.value.args[0].id  # The df inside broadcast()
                    is_broadcast = True
                # Handle normal alias: df2.alias('b')
                elif isinstance(right, ast.Call) and isinstance(right.func, ast.Attribute) and right.func.attr == 'alias':
                    r_alias = lit(right.args[0])
                    r_df = right.func.value.id
                # Handle broadcast(df) without alias
                elif (
                    isinstance(right, ast.Call)
                    and isinstance(right.func, ast.Name)
                    and right.func.id == 'broadcast'
                ):
                    r_df = right.args[0].id
                    is_broadcast = True
                else:
                    r_alias = None
                    r_df = right.id
            
                # Left alias detection (for left table)
                l_alias = None
                if (
                    isinstance(f.value, ast.Call)
                    and isinstance(f.value.func, ast.Attribute)
                    and f.value.func.attr == 'alias'
                ):
                    l_alias = lit(f.value.args[0])
            
                cond = src(call.args[1]) if len(call.args) > 1 else None
                if cond:
                    cond = cond.replace(' & ', ' AND ').replace(' | ', ' OR ')
                jtype = lit(call.args[2]) if len(call.args) > 2 else 'inner'
            
                # Add right table to input DataFrames
                input_dfs.add(r_df)
                joins.append({
                    'type': 'join',
                    'joinType': jtype,
                    'table1': None,  # Will be set to base_df below
                    'table1Alias': l_alias,
                    'table2': r_df,
                    'table2Alias': r_alias,
                    'condition': cond,
                    'broadcast': is_broadcast  # <-- Mark if this is a broadcast join
                })

            # Detect base DataFrame and add to input_dfs
            if isinstance(f.value, ast.Name):
                base_df = f.value.id
                input_dfs.add(base_df)

        # For all joins, set table1 to base_df
        for j in joins:
            j['table1'] = base_df
            
        meta = []
        # Insert joins in order
        for call in chain:
            if call.func.attr == 'join':
                meta.extend(joins)

        # Insert other operations in order, using collected arguments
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
                
        node_code = ast.get_source_segment(code, stmt)
        nodes.append({'id': str(node_id),
                      'variable': target,
                      'position': {'x':300,'y':300},
                      'data': {'base_df': base_df,
                               'operation': [m['type'] for m in meta],
                               'inputs': list(input_dfs),  # All DataFrames used
                               'code': node_code,          # The code for this node
                               'metadata': meta}})
        #base_df edge
        if base_df in var_to_id:
            edges.append({'id': f"e_{base_df}_to_{target}",
                          'source': var_to_id[base_df],
                          'target': str(node_id)})
        #Join edges
        for join in joins:
            if  join['table2'] in var_to_id:
                edges.append({'id': f"e_{join['table2']}_to_{target}_join_right",
                              'source': var_to_id[join['table2']],
                              'target': str(node_id)
                             }) 
        var_to_id[target] = str(node_id)
        node_id += 1
    return {'nodes': nodes, 'edges': edges}

# demo --------------------------------------------------------------
code = """
it_base_zprc_with_zpro_item_status_desc = it_base_zprc_with_zpro_item_status.alias('zprc')\
    .join(it_config_status_code.alias('b'),
        (col('zprc.zpro_item_status') == col('b.status_id')), 'left') \
    .select(
        'zprc.*'
        ,'b.status_desc'
        )\
    .withColumnRenamed('status_desc','zpro_item_status_desc')
"""
print(json.dumps(pyspark_to_flow(code), indent=2))
