"""Собирает citytrip_project.ipynb из citytrip.py (весь код) и analysis.py (графики и выводы).

Ячейки размечены строками "# %%" (код) и "# %% [markdown]" (текст). Все импорты собираются в первую
ячейку кода. Запуск: python build_notebook.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent


def cells_from(path):
    cells, kind, lines = [], None, []

    def flush():
        text = "\n".join(lines).strip("\n")
        if kind and text:
            if kind == "markdown":
                text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in text.splitlines())
            cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
            if kind == "code":
                cell.update(outputs=[], execution_count=None)
            cells.append(cell)

    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            flush()
            kind, lines = ("markdown" if "[markdown]" in line else "code"), []
        else:
            lines.append(line)
    flush()
    return cells


def is_import_line(line):
    """Строка импорта верхнего уровня (без отступа): 'import x' или 'from x import y'."""
    return line.startswith("import ") or (line.startswith("from ") and " import " in line)


def import_sort_key(line):
    """Порядок как в PEP 8: сначала стандартная библиотека, потом сторонние пакеты; внутри - по имени модуля."""
    module = line.split()[1].split(".")[0]
    # внутри одного модуля "import x" идёт перед "from x import ..."
    return (module not in sys.stdlib_module_names, line.split()[1].lower(), line.startswith("from "))


def hoist_imports(cells):
    """Переносит все импорты верхнего уровня из ячеек кода в начало первой ячейки кода.

    В .py-файлах импорты стоят в начале каждого файла, но analysis.py идёт в ноутбуке после
    citytrip.py, поэтому его импорты оказались бы в середине. Импорты одного модуля вида
    'from x import a' объединяются в одну строку; группы разделены пустой строкой.
    """
    code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
    from_imports, plain_imports = {}, set()
    for cell in code_cells:
        kept = []
        for line in "".join(cell["source"]).splitlines():
            if not is_import_line(line):
                kept.append(line)
            elif line.startswith("from "):
                module, names = line[len("from "):].split(" import ")
                from_imports.setdefault(module, set()).update(name.strip() for name in names.split(","))
            else:
                plain_imports.add(line)
        # пустые строки, оставшиеся на месте убранных импортов в начале ячейки, убираем
        cell["source"] = "\n".join(kept).strip("\n").splitlines(keepends=True)
    import_lines = sorted(list(plain_imports) + [f"from {module} import {', '.join(sorted(names))}"
                                                 for module, names in from_imports.items()], key=import_sort_key)
    stdlib = [line for line in import_lines if not import_sort_key(line)[0]]
    third_party = [line for line in import_lines if import_sort_key(line)[0]]
    header = "\n".join(stdlib) + ("\n\n" if stdlib and third_party else "") + "\n".join(third_party)
    first = code_cells[0]
    first["source"] = (header + "\n\n" + "".join(first["source"])).splitlines(keepends=True)
    return [cell for cell in cells if cell["cell_type"] != "code" or cell["source"]]


notebook = {"cells": hoist_imports(cells_from(HERE / "citytrip.py") + cells_from(HERE / "analysis.py")),
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}
(HERE / "citytrip_project.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("ячеек:", len(notebook["cells"]))
