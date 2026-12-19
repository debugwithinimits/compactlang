"""Quick test harness for the compact language system."""
import sys
sys.path.insert(0, '.')

from parser import CompactParser
from transpiler import Transpiler

p = CompactParser()
t = Transpiler()

test_specs = [
    "@analyze:reviews | @sentiment:each | @format:json",
    "@themes:extract(top=5) | @summarize:bullet | @format:markdown",
    "@schema:review { sentiment:str score:f64 themes:list } | @format:json",
    "@code:review | @issues:extract | @recommend:actions | @format:markdown",
    "@classify | @filter:positive | @summarize:1sentence | @format:json",
]

for i, spec in enumerate(test_specs, 1):
    print(f"\n{'='*70}")
    print(f"TEST {i}: {spec}")
    print('='*70)

    ast = p.parse(spec)
    print(f"\nAST nodes ({len(ast.children)} operations):")
    for node in ast.children:
        print(f"  [{node.type.value}] {node.name} {node.args}")

    template = t.transpile(ast)
    print(f"\n--- SYSTEM PROMPT ({template.estimated_input_tokens} est. tokens) ---")
    print(template.system_prompt)
    print(f"\n--- METADATA ---")
    print(f"  Output format: {template.metadata.get('output_format')}")
    print(f"  Has schema: {template.metadata.get('has_schema')}")

print("\n" + "="*70)
print("All transpilation tests passed.")
