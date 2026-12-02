"""Verify a submission against its untouched source directory."""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import re
import tokenize


class NormalizeDocstrings(ast.NodeTransformer):
    def generic_visit(self, node):
        super().generic_visit(node)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (node.body and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                node.body[0].value.value = '<docstring>'
        return node


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    original = args.original.resolve()
    assert original != root, 'Original and submission must be different directories'
    records = []
    changed = 0
    for source in sorted(original.rglob('*')):
        if not source.is_file() or '__pycache__' in source.parts or source.suffix in ('.pyc', '.pyo'):
            continue
        relative = source.relative_to(original)
        target = root / relative
        assert target.is_file(), f'Missing file: {relative}'
        before, after = source.read_bytes(), target.read_bytes()
        status = 'identical'
        if source.suffix == '.py':
            a, b = before.decode('utf-8-sig'), after.decode('utf-8-sig')
            assert ast.dump(NormalizeDocstrings().visit(ast.parse(a))) == ast.dump(
                NormalizeDocstrings().visit(ast.parse(b))), relative
            compile(b, str(relative), 'exec')
            tree = ast.parse(b)
            docs = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if (node.body and isinstance(node.body[0], ast.Expr)
                            and isinstance(node.body[0].value, ast.Constant)
                            and isinstance(node.body[0].value.value, str)):
                        docs.add((node.body[0].value.lineno, node.body[0].value.col_offset))
            for token in tokenize.generate_tokens(io.StringIO(b).readline):
                if token.type == tokenize.COMMENT or (token.type == tokenize.STRING and token.start in docs):
                    assert not re.search(r'[\u3400-\u4dbf\u4e00-\u9fff]', token.string), (relative, token.start)
            status = 'AST identical except docstrings; syntax valid; no Chinese comments/docstrings'
            changed += before != after
        elif relative.as_posix() in ('README.md', 'requirements.txt'):
            status = 'authorized documentation/dependency update'
        else:
            assert before == after, f'Non-code input changed: {relative}'
        records.append(dict(file=relative.as_posix(), status=status,
                            original_sha256=hashlib.sha256(before).hexdigest(),
                            submission_sha256=hashlib.sha256(after).hexdigest()))
    result = dict(original_python_files=sum(x['file'].endswith('.py') for x in records),
                  changed_python_files=changed, records=records)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(f"PASS: {result['original_python_files']} original Python files; "
          f'{changed} translated files; all other original inputs unchanged.')


if __name__ == '__main__':
    main()
