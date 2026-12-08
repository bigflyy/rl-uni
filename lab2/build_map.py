"""Карта для задания 2: сетка Павлодара из задания 1, дороги шириной в одну клетку.

Запуск один раз: python build_map.py. Читает ../lab1/data/citymap.txt (построена из OpenStreetMap),
пишет data/citymap.txt. Ноутбук читает только готовый файл.

Зачем истончать: правило ботов на перекрёстке предполагает, что перекрёсток - одна клетка.
В сетке задания 1 часть дорог шириной две клетки, и почти каждая их клетка выглядела бы перекрёстком.
"""
from collections import deque
from pathlib import Path

HERE = Path(__file__).parent
SOURCE_MAP = HERE.parent / "lab1" / "data" / "citymap.txt"
TARGET_MAP = HERE / "data" / "citymap.txt"
STEPS = ((-1, 0), (1, 0), (0, -1), (0, 1))
AROUND = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]

# Маршруты курьеров (старт, пункт доставки). Курьер 1 повторяет маршрут задания 1.
# Курьеры 2 и 3 выбраны перебором так, чтобы все три кратчайших пути пересекали друг друга на
# центральном перекрёстке около (41, 73) примерно на 100-м шаге: курьеры там действительно встречаются.
# Встречу "в лоб" на длинной улице не берём: на дороге в одну клетку разъехаться нельзя (тупиковая ситуация).
COURIER_ROUTES = [((8, 14), (24, 159)), ((82, 18), (0, 70)), ((110, 100), (19, 73))]
SPUR_MAX_LENGTH = 3  # тупиковые "усики" короче этого - артефакт растеризации, убираем


def neighbors(cell, road):
    return [(cell[0] + dr, cell[1] + dc) for dr, dc in STEPS if (cell[0] + dr, cell[1] + dc) in road]


def removable(cell, road):
    """Клетку можно убрать, если её соседи-дороги остаются связаны в обход неё (в окне 3x3)."""
    ring = {(cell[0] + dr, cell[1] + dc) for dr, dc in AROUND} & road
    road_neighbors = neighbors(cell, road)
    if len(road_neighbors) < 2:
        return False
    reached, queue = {road_neighbors[0]}, deque([road_neighbors[0]])
    while queue:
        for nxt in neighbors(queue.popleft(), ring):
            if nxt not in reached:
                reached.add(nxt)
                queue.append(nxt)
    return all(n in reached for n in road_neighbors)


def thin_roads(road, keep):
    """Убираем клетки из квадратов 2x2, пока такие квадраты есть и связность не страдает."""
    changed = True
    while changed:
        changed = False
        for r, c in sorted(road):
            block = [(r, c), (r + 1, c), (r, c + 1), (r + 1, c + 1)]
            if not all(cell in road for cell in block):
                continue
            for cell in block:
                if cell not in keep and removable(cell, road):
                    road.discard(cell)
                    changed = True
                    break


def prune_spurs(road, keep):
    """Убираем короткие тупиковые отростки: путь от тупика до перекрёстка короче SPUR_MAX_LENGTH."""
    for dead_end in [cell for cell in road if len(neighbors(cell, road)) == 1]:
        spur, cell = [dead_end], dead_end
        while len(spur) <= SPUR_MAX_LENGTH:
            nxt = [n for n in neighbors(cell, road) if n not in spur]
            if len(nxt) != 1 or len(neighbors(nxt[0], road)) > 2:
                break
            cell = nxt[0]
            spur.append(cell)
        if len(spur) < SPUR_MAX_LENGTH and not keep.intersection(spur):
            road.difference_update(spur)


def distances_from(start, road):
    """Поиск в ширину: число шагов по дорогам от start до каждой клетки."""
    dist, queue = {start: 0}, deque([start])
    while queue:
        cell = queue.popleft()
        for nxt in neighbors(cell, road):
            if nxt not in dist:
                dist[nxt] = dist[cell] + 1
                queue.append(nxt)
    return dist


def shortest_path(start, goal, road):
    dist = distances_from(goal, road)
    path = [start]
    while path[-1] != goal:
        path.append(min(neighbors(path[-1], road), key=dist.__getitem__))
    return path


def junction_groups(road):
    """Группы соседних клеток-перекрёстков (3+ выхода). Бот считает такую группу одним перекрёстком."""
    junctions = {cell for cell in road if len(neighbors(cell, road)) >= 3}
    groups, seen = [], set()
    for cell in junctions:
        if cell in seen:
            continue
        group, queue = {cell}, deque([cell])
        while queue:
            for nxt in neighbors(queue.popleft(), junctions):
                if nxt not in group:
                    group.add(nxt)
                    queue.append(nxt)
        seen |= group
        groups.append(group)
    return groups


def main():
    rows = [line for line in SOURCE_MAP.read_text(encoding="utf-8").splitlines() if line]
    road = {(r, c) for r, line in enumerate(rows) for c, ch in enumerate(line) if ch != "1"}
    sources = [(r, c) for r, line in enumerate(rows) for c, ch in enumerate(line) if ch == "3"]
    keep = set(sources) | {cell for route in COURIER_ROUTES for cell in route}

    print("было дорожных клеток:", len(road), "перекрёстков:", sum(len(neighbors(c, road)) >= 3 for c in road))
    thin_roads(road, keep)
    prune_spurs(road, keep)
    thin_roads(road, keep)
    assert len(distances_from(COURIER_ROUTES[0][0], road)) == len(road), "сеть дорог распалась"

    groups = junction_groups(road)
    print("стало дорожных клеток:", len(road), "групп-перекрёстков:", len(groups),
          "из них из нескольких клеток:", sum(len(g) > 1 for g in groups),
          "квадратов 2x2:", sum(all(x in road for x in ((r + 1, c), (r, c + 1), (r + 1, c + 1))) for r, c in road))

    # Проверка встреч: общие клетки, где курьеры по кратчайшим путям оказываются с разницей <= 8 шагов.
    paths = [shortest_path(start, goal, road) for start, goal in COURIER_ROUTES]
    for i in range(3):
        for j in range(i + 1, 3):
            time_j = {cell: t for t, cell in enumerate(paths[j])}
            met = [t for t, cell in enumerate(paths[i]) if cell in time_j and abs(time_j[cell] - t) <= 8]
            meeting = f"встреча на шагах {met[0]}-{met[-1]}" if met else "одновременной встречи нет"
            print(f"курьеры {i + 1} и {j + 1}: общих клеток {len(set(paths[i]) & set(paths[j]))}, {meeting}")

    grid = [["0" if (r, c) in road else "1" for c in range(len(rows[0]))] for r in range(len(rows))]
    for cell in sources:
        grid[cell[0]][cell[1]] = "3"
    for start, goal in COURIER_ROUTES:
        grid[start[0]][start[1]] = "2"
        grid[goal[0]][goal[1]] = "4"
        print("маршрут", start, "->", goal, "кратчайший путь:", distances_from(goal, road)[start], "шагов")
    TARGET_MAP.parent.mkdir(exist_ok=True)
    TARGET_MAP.write_text("\n".join("".join(row) for row in grid) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
