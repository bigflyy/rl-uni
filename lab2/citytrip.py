# %% [markdown]
# # Задание 2. Оптимизация стратегии курьеров в городе с псевдослучайным трафиком
#
# Курьеры везут груз по карте центра Павлодара (сетка 160 x 160 из OpenStreetMap, задание 1).
# Боты ездят по правилам задания, любые два транспортных средства в одной клетке - авария.
# Начальная стратегия курьера - "Нетерпеливый кратчайший" из задания 1. Её улучшают четыре
# алгоритма обучения с подкреплением: SARSA, Q-обучение, DQN и VPG.

# %%
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

# Маршруты курьеров: (старт, пункт доставки). Все три кратчайших пути пересекаются на центральном
# перекрёстке около 100-го шага (подробнее в build_map.py). При N курьерах - первые N маршрутов.
COURIER_ROUTES = [((8, 14), (24, 159)), ((82, 18), (0, 70)), ((110, 100), (19, 73))]

# Действия курьера и ботов: смещение (строка, столбец). Строки растут вниз.
ACTIONS = ("вверх", "вниз", "влево", "вправо", "стоять")
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))
STAY = 4

# Правила ботов из задания.
BOT_LIFETIME = (15, 150)        # срок жизни в шагах, равномерно, включительно
JUNCTION_STOP_PROBABILITY = 0.1  # перед перекрёстком: остановка, затем разворот

# Награды курьера. Шаг стоит -1, чтобы лишний путь был заметно хуже короткого. Доставка (+500) должна
# окупать даже самый длинный маршрут (260 шагов), а авария (-200) - быть хуже любой доставки.
REWARD_DELIVERY = 500.0
REWARD_CRASH = -200.0
REWARD_STEP = -1.0
STEP_LIMIT_FACTOR = 3  # лимит шагов = 3 x кратчайший путь; дольше - "лимит" (не авария)

# %% [markdown]
# ## 1. Карта
#
# `CityMap` читает `citymap.txt` (0 дорога, 1 стена, 2 старт, 3 источник ботов, 4 пункт доставки)
# и заранее считает всё, что не меняется: соседей каждой клетки, расстояния по дорогам до каждого
# пункта доставки, группы клеток-перекрёстков и клетки, которые видит курьер.

# %%
class CityMap:
    def __init__(self, path):
        rows = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line]
        self.codes = np.array([list(line) for line in rows])
        self.shape = self.codes.shape
        self.road = {(r, c) for r, c in np.argwhere(self.codes != "1").tolist()}
        self.sources = sorted(map(tuple, np.argwhere(self.codes == "3").tolist()))
        self.neighbors = {cell: [(cell[0] + dr, cell[1] + dc) for dr, dc in MOVES[:4]
                                 if (cell[0] + dr, cell[1] + dc) in self.road] for cell in self.road}
        for start, goal in COURIER_ROUTES:
            assert self.codes[start] == "2" and self.codes[goal] == "4", "маршруты не совпадают с картой"
        self.distance_to = {goal: self.distances_from(goal) for _, goal in COURIER_ROUTES}

        # Перекрёсток - клетка с 3-4 выходами. Соседние такие клетки (смещённые перекрёстки)
        # объединяем в одну группу: для бота это один перекрёсток.
        junctions = {cell for cell in self.road if len(self.neighbors[cell]) >= 3}
        self.junction_of = {}
        for cell in junctions:
            if cell not in self.junction_of:
                group = self.distances_from(cell, allowed=junctions)
                for member in group:
                    self.junction_of[member] = frozenset(group)

        # Обзор курьера: клетки дороги не дальше двух шагов по дороге (сквозь стены не видно).
        self.visible = {cell: [c for c, d in self.distances_from(cell, limit=2).items() if d > 0]
                        for cell in self.road}

    def distances_from(self, start, allowed=None, limit=None):
        """Поиск в ширину по дорогам: {клетка: число шагов от start}."""
        allowed = self.road if allowed is None else allowed
        distance, queue = {start: 0}, deque([start])
        while queue:
            cell = queue.popleft()
            if limit is not None and distance[cell] == limit:
                continue
            for nxt in self.neighbors[cell]:
                if nxt in allowed and nxt not in distance:
                    distance[nxt] = distance[cell] + 1
                    queue.append(nxt)
        return distance

    def junction_exits(self, group):
        """Выходы из перекрёстка: пары (клетка внутри, клетка снаружи), каждая наружная клетка один раз."""
        exits = {}
        for inside in sorted(group):
            for outside in self.neighbors[inside]:
                if outside not in group:
                    exits.setdefault(outside, inside)
        return [(inside, outside) for outside, inside in exits.items()]

# %% [markdown]
# ## 2. Боты
#
# Правила задания:
# * по дороге бот едет вперёд (не разворачивается); в тупике разворачивается;
# * подъехав к перекрёстку, бот с вероятностью 10% останавливается и на следующем ходу едет обратно,
#   а с вероятностью 90% въезжает в центр перекрёстка и затем равновероятно выбирает любой выход,
#   кроме того, откуда приехал (1/3 на перекрёстке из 4 дорог, 1/2 на развилке из 3);
# * при появлении в источнике бот получает срок жизни 15-150 шагов, затем уезжает с карты.

# %%
BOT_IDS = iter(range(10**12))  # уникальные номера ботов (id() Python переиспользуется после удаления)


@dataclass
class Bot:
    cell: tuple
    lifetime: int
    previous: tuple | None = None       # клетка, из которой бот приехал
    reverse_next: bool = False           # остановился перед перекрёстком: следующий ход - назад
    route: list = field(default_factory=list)  # оставшийся путь через перекрёсток к выбранному выходу
    age: int = 0
    number: int = field(default_factory=lambda: next(BOT_IDS))


def bot_next_cell(bot, city, rng):
    """Куда бот едет на этом ходу (может остаться на месте)."""
    if bot.reverse_next:
        bot.reverse_next = False
        return bot.previous
    if bot.route:
        return bot.route.pop(0)
    group = city.junction_of.get(bot.cell)
    if group is not None:
        # Бот в центре перекрёстка: выбираем выход, кроме того, через который въехали.
        exits = [(inside, outside) for inside, outside in city.junction_exits(group) if outside != bot.previous]
        if not exits:  # только что появился на перекрёстке без направления - годится любой выход
            exits = city.junction_exits(group)
        inside, outside = exits[rng.integers(len(exits))]
        # Путь внутри группы от текущей клетки до клетки выхода (у одиночного перекрёстка он пустой).
        to_exit = city.distances_from(inside, allowed=group)
        cell = bot.cell
        while cell != inside:
            cell = min((n for n in city.neighbors[cell] if n in to_exit), key=to_exit.__getitem__)
            bot.route.append(cell)
        bot.route.append(outside)
        return bot.route.pop(0)

    forward = [n for n in city.neighbors[bot.cell] if n != bot.previous]
    if bot.previous is None and len(forward) > 1:  # первый ход из источника: любое направление
        forward = [forward[rng.integers(len(forward))]]
    if not forward:  # тупик: разворот
        return bot.previous
    nxt = forward[0]
    if bot.previous is not None and nxt in city.junction_of and rng.random() < JUNCTION_STOP_PROBABILITY:
        bot.reverse_next = True  # стоим перед перекрёстком, затем едем назад
        return bot.cell
    return nxt

# %% [markdown]
# ## 3. Среда
#
# Один шаг: все курьеры выбирают действие одновременно, затем едут курьеры, затем боты, затем в
# источниках появляются новые боты (каждый с вероятностью `p`). После этого ищем аварии: два и более
# транспортных средства в одной клетке или два, поменявшиеся клетками (проехали друг сквозь друга).
# Все участники аварии убираются с карты. Курьер, доехавший до своего пункта, тоже покидает карту.

# %%
class CityTripEnv:
    def __init__(self, city, n_couriers, spawn_probability, seed):
        self.city = city
        self.routes = COURIER_ROUTES[:n_couriers]
        self.p = spawn_probability
        self.rng = np.random.default_rng(seed)
        self.cells = [start for start, _ in self.routes]      # где курьеры
        self.status = ["в пути"] * n_couriers                  # в пути / доставка / авария / лимит
        self.step_limits = [STEP_LIMIT_FACTOR * city.distance_to[goal][start] for start, goal in self.routes]
        # Память курьера: ближайшее расстояние до цели и сколько шагов подряд он не стал ближе.
        self.closest = [city.distance_to[goal][start] for start, goal in self.routes]
        self.stalled = [0] * n_couriers
        self.bots: list[Bot] = []
        self.t = 0

    def active(self, i):
        return self.status[i] == "в пути"

    def vehicle_cells(self, exclude_courier=None):
        """Клетки, занятые ботами и курьерами в пути (кроме одного курьера, если указан)."""
        cells = {bot.cell for bot in self.bots}
        cells.update(c for i, c in enumerate(self.cells) if self.active(i) and i != exclude_courier)
        return cells

    def legal_actions(self, i):
        """Действия, которые не ведут в стену."""
        r, c = self.cells[i]
        return [a for a, (dr, dc) in enumerate(MOVES) if (r + dr, c + dc) in self.city.road]

    def step(self, actions):
        """actions: {номер курьера: действие}. Возвращает {номер курьера: награда} для курьеров в пути."""
        moving = [i for i in range(len(self.routes)) if self.active(i)]
        old_positions = {}  # транспорт -> клетка до хода (для поиска встречных проездов)
        for i in moving:
            dr, dc = MOVES[actions[i]]
            old_positions[("курьер", i)] = self.cells[i]
            self.cells[i] = (self.cells[i][0] + dr, self.cells[i][1] + dc)
        for bot in self.bots:
            old_positions[("бот", bot.number)] = bot.cell
            nxt = bot_next_cell(bot, self.city, self.rng)
            if nxt != bot.cell:
                bot.previous, bot.cell = bot.cell, nxt
            bot.age += 1
        self.bots = [bot for bot in self.bots if bot.age < bot.lifetime]
        for source in self.city.sources:
            if self.rng.random() < self.p:
                self.bots.append(Bot(source, int(self.rng.integers(BOT_LIFETIME[0], BOT_LIFETIME[1] + 1))))

        # Аварии: одна клетка на двоих или обмен клетками.
        now = {("курьер", i): self.cells[i] for i in moving}
        now.update({("бот", bot.number): bot.cell for bot in self.bots})
        by_cell = {}
        for vehicle, cell in now.items():
            by_cell.setdefault(cell, []).append(vehicle)
        crashed = {v for group in by_cell.values() if len(group) > 1 for v in group}
        came_from = {(old_positions[v], cell): v for v, cell in now.items() if v in old_positions and old_positions[v] != cell}
        for (a, b), vehicle in came_from.items():
            if (b, a) in came_from:
                crashed.update({vehicle, came_from[(b, a)]})
        self.bots = [bot for bot in self.bots if ("бот", bot.number) not in crashed]

        self.t += 1
        rewards = {}
        for i in moving:
            goal = self.routes[i][1]
            if ("курьер", i) in crashed:
                self.status[i], rewards[i] = "авария", REWARD_CRASH
            elif self.cells[i] == goal:
                self.status[i], rewards[i] = "доставка", REWARD_DELIVERY
            else:
                rewards[i] = REWARD_STEP
                if self.t >= self.step_limits[i]:
                    self.status[i] = "лимит"
                distance = self.city.distance_to[goal][self.cells[i]]
                self.stalled[i] = 0 if distance < self.closest[i] else self.stalled[i] + 1
                self.closest[i] = min(self.closest[i], distance)
        return rewards

    def done(self):
        return not any(self.active(i) for i in range(len(self.routes)))

# %% [markdown]
# ## 4. Что видит курьер
#
# Курьер знает свою клетку (а значит, и расстояние по дорогам до своего пункта: карта неизменна)
# и видит клетки дороги не дальше двух шагов. Для каждого из 5 действий считаем флаг опасности:
# есть ли транспорт в клетке, куда ведёт действие, или в соседней с ней клетке (оттуда он может
# въехать к нам на этом же ходу). Все эти клетки курьер видит.
#
# Кроме того, курьер помнит, сколько шагов подряд он не приблизился к цели (0, 1, 2, 3 и больше).
# Без этой памяти "встречный курьер ещё едет" и "он уже проехал" выглядят одинаково, и обученный
# курьер, однажды уступив дорогу, мог стоять до конца лимита.

# %%
def visible_vehicles(env, i):
    """Транспорт, который видит курьер i: клетки в радиусе двух шагов по дороге."""
    occupied = env.vehicle_cells(exclude_courier=i)
    return [cell for cell in env.city.visible[env.cells[i]] if cell in occupied]


def stall_level(env, i):
    """Сколько шагов подряд курьер не приблизился к цели, не больше 3."""
    return min(env.stalled[i], 3)


def danger_flags(env, i, seen=None):
    """5 флагов: опасно ли действие (транспорт в целевой клетке или рядом с ней)."""
    seen = set(visible_vehicles(env, i) if seen is None else seen)
    r, c = env.cells[i]
    flags = []
    for dr, dc in MOVES:
        target = (r + dr, c + dc)
        if target not in env.city.road:
            flags.append(False)
            continue
        flags.append(target in seen or any(n in seen for n in env.city.neighbors[target]))
    return flags

# %% [markdown]
# ## 5. Начальная стратегия: "Нетерпеливый кратчайший" (задание 1)
#
# Из соседних свободных клеток курьер выбирает клетку с наименьшей ценой:
# расстояние до цели по дорогам + 6 за машину в 1 клетке от неё + 3 за машину в 2 клетках
# (расстояние по строкам и столбцам, как в задании 1). Не ждёт: стоит только если все соседние
# клетки заняты. Отличие от задания 1 одно: учитываются только машины, которые курьер видит.

# %%
def impatient_shortest(env, i):
    seen = visible_vehicles(env, i)
    distance = env.city.distance_to[env.routes[i][1]]
    r, c = env.cells[i]
    best_action, best_cost = STAY, None
    for action, (dr, dc) in enumerate(MOVES[:4]):
        cell = (r + dr, c + dc)
        if cell not in env.city.road or cell in seen:
            continue
        cost = distance[cell] + sum(3 * max(0, 3 - abs(cell[0] - v[0]) - abs(cell[1] - v[1])) for v in seen)
        if best_cost is None or cost < best_cost:
            best_action, best_cost = action, cost
    return best_action

# %% [markdown]
# ## 6. Прогон поездки
#
# `run_episode` проводит одну поездку для 1-3 курьеров. `policies[i](env, i)` возвращает действие
# курьера i. Результат по каждому курьеру: исход, число шагов и число шагов ожидания.

# %%
def run_episode(city, policies, spawn_probability, seed, record=False):
    env = CityTripEnv(city, len(policies), spawn_probability, seed)
    waits, steps, frames = [0] * len(policies), [0] * len(policies), []
    while not env.done():
        if record:
            frames.append((list(env.cells), list(env.status), [bot.cell for bot in env.bots]))
        actions = {i: policies[i](env, i) for i in range(len(policies)) if env.active(i)}
        env.step(actions)
        for i, action in actions.items():
            waits[i] += action == STAY
            steps[i] = env.t
    if record:
        frames.append((list(env.cells), list(env.status), [bot.cell for bot in env.bots]))
    results = [{"courier": i + 1, "outcome": env.status[i], "steps": steps[i], "waits": waits[i]}
               for i in range(len(policies))]
    return results, frames

# %% [markdown]
# ## 7. Проверка правил ботов
#
# Запускаем ботов без курьеров при малом трафике (при большом остановившихся ботов часто таранят сзади,
# и это искажает подсчёт), записываем путь каждого бота и по путям считаем:
# * долю остановок перед перекрёстком (должна быть около 10%);
# * долю каждого выхода из одиночного перекрёстка (1/2 на развилке из 3 дорог, 1/3 из 4) и возвраты (0);
# * развороты на обычной дороге без остановки (должно быть 0).

# %%
def check_bot_rules(city, n_steps=150_000, spawn_probability=0.01, seed=1):
    env = CityTripEnv(city, 0, spawn_probability, seed)
    tracks = {}  # id бота -> (бот, путь); ссылка на бота не даёт Python переиспользовать id
    for _ in range(n_steps):
        env.step({})
        for bot in env.bots:
            tracks.setdefault(id(bot), (bot, []))[1].append(bot.cell)
    junction = city.junction_of
    approaches = stops = reversals = 0
    exits = {}  # (перекрёсток, откуда въехал) -> {куда выехал: число}
    for _, path in tracks.values():
        for t in range(1, len(path) - 2):
            came_from, cell, nxt = path[t - 1], path[t], path[t + 1]
            if came_from == cell:
                continue
            ahead = [n for n in city.neighbors[cell] if n != came_from]
            if cell not in junction and len(ahead) == 1 and ahead[0] in junction:
                approaches += 1
                stops += nxt == cell
            if cell not in junction and len(city.neighbors[cell]) == 2 and nxt == came_from:
                reversals += 1
            if cell in junction and len(junction[cell]) == 1 and nxt != cell:
                counts = exits.setdefault((cell, came_from), {})
                counts[nxt] = counts.get(nxt, 0) + 1
    shares, returns = {3: [], 4: []}, 0
    for (cell, came_from), counts in exits.items():
        returns += counts.get(came_from, 0)
        total = sum(counts.values())
        if total >= 40:
            shares[len(city.neighbors[cell])] += [counts.get(n, 0) / total
                                                  for n in city.neighbors[cell] if n != came_from]
    return {"подъездов к перекрёстку": approaches,
            "доля остановок (ожидается 0.10)": round(stops / approaches, 3),
            "доля выхода, развилка из 3 дорог (0.50)": round(float(np.mean(shares[3])), 3),
            "доля выхода, перекрёсток из 4 дорог (0.33)": round(float(np.mean(shares[4])), 3),
            "возвратов через въезд (0)": returns,
            "разворотов на обычной дороге (0)": reversals}

# %% [markdown]
# ## 8. Обучение: общая схема
#
# У каждого курьера свой обучаемый агент (свои таблица или сети); остальные курьеры для него - часть
# трафика. Интерфейс агента: `act(env, i, explore)` выбирает действие, `learn(env, i, reward)` учится
# на результате шага. Награда дополняется подсказкой:
# `F = gamma * Phi(d') - Phi(d)`, где d и d' - число шагов до цели по дорогам до и после хода, а `Phi(d)` -
# ожидаемая выгода поездки к цели из клетки, до которой d шагов, если ехать прямо и на каждом шаге попадать
# в аварию с вероятностью r:
#
# `Phi(1) = r * (-200) + (1 - r) * 500`,  `Phi(d) = r * (-200) + (1 - r) * (-1 + gamma * Phi(d - 1))` при d >= 2.
#
# После доставки или аварии `Phi = 0`. Риск `r = 1 - 0.71 ** (1 / 201)` (около 0.17% за шаг): с ним поездку
# в 201 шаг без аварии завершают 71% курьеров - столько доставляет начальная стратегия в обучающем трафике.
# Пример для клетки в 30 шагах от цели: `Phi(29) = 426.28`, `Phi(30) = 423.79`, `Phi(31) = 421.31`.
# Шаг к цели: -1 + 0.999 * 426.28 - 423.79 = +1.06; шаг от цели: -1 + 0.999 * 421.31 - 423.79 = -3.90;
# стоять: -1.42; авария: -200 - 423.79 = -623.79. С учётом вероятности аварии шаг к цели в среднем даёт
# ровно 0. Такая добавка не меняет, какая стратегия лучшая, но делает оценки малыми числами около 0. И главное, стартовые оценки тогда не завышены:
# если бы они не учитывали риск аварии, любое редкое состояние казалось бы лучше изученных, и курьер
# учился бы искать редкие состояния (лишние развороты и ожидания) вместо доставки.
#
# Обучение с самого начала идёт от начальной стратегии: таблица и сети сначала настраиваются так,
# чтобы повторять "Нетерпеливого кратчайшего", а исследование (epsilon) начинается с малого значения.
# Иначе псевдослучайное блуждание почти никогда не дойдёт до цели в 200 шагах.

# %%
GAMMA = 0.999
TRAIN_SPAWN_PROBABILITIES = (0.005, 0.02, 0.05)  # трафик в обучении выбирается псевдослучайно для каждой поездки
TEST_SEED_BASE = 1_000_000                       # сиды проверки не пересекаются с сидами обучения
CRASH_RISK_PER_STEP = 1 - 0.71 ** (1 / 201)      # средний риск аварии начальной стратегии за шаг


def decay_schedule(init_value, min_value, decay_ratio, n_steps, log_start=-2, log_base=10):
    """Убывание параметра по логарифмической шкале."""
    decay_steps = int(n_steps * decay_ratio)
    values = np.logspace(log_start, 0, decay_steps, base=log_base, endpoint=True)[::-1]
    values = (values - values.min()) / (values.max() - values.min())
    values = (init_value - min_value) * values + min_value
    return np.pad(values, (0, n_steps - decay_steps), "edge")


def expected_drive_values(max_steps=2000, risk=CRASH_RISK_PER_STEP):
    """V[n] - ожидаемая выгода, если до цели n шагов и на каждом шаге риск аварии risk."""
    values = np.zeros(max_steps + 1)
    values[1] = risk * REWARD_CRASH + (1 - risk) * REWARD_DELIVERY
    for n in range(2, max_steps + 1):
        values[n] = risk * REWARD_CRASH + (1 - risk) * (REWARD_STEP + GAMMA * values[n - 1])
    return values


DRIVE_VALUES = expected_drive_values()


def straight_drive_value(steps_left):
    """Потенциал Phi: ожидаемая выгода поездки к цели за steps_left шагов."""
    return DRIVE_VALUES[min(int(steps_left), len(DRIVE_VALUES) - 1)]


def shaped_reward(env, i, reward, cell_before):
    """Награда + подсказка gamma * Phi(s') - Phi(s); после доставки или аварии Phi(s') = 0."""
    distance = env.city.distance_to[env.routes[i][1]]
    phi_next = 0.0 if env.status[i] in ("доставка", "авария") else straight_drive_value(distance[env.cells[i]])
    return reward + GAMMA * phi_next - straight_drive_value(distance[cell_before])


def initial_action_scores(env, i, flags):
    """Стартовые оценки Q(s, a) (с подсказкой) с тем же выбором, что у начальной стратегии.

    Если после действия ехать к цели, до неё n = 1 + d' шагов и Q = Phi(n) - Phi(d(s)): для шага к
    цели это 0. Начальная стратегия считает опасное действие на 6 шагов длиннее, а стояние - на 12
    (ждёт, только если ехать некуда); так же увеличиваем n и здесь, поэтому жадный выбор по этим оценкам
    совпадает с её выбором. Пример в 30 шагах от цели: к цели 0, от цели -4.96, к цели, но рядом машина
    -14.80, стоять -31.77.
    """
    distance = env.city.distance_to[env.routes[i][1]]
    r, c = env.cells[i]
    scores = np.full(5, -np.inf)
    for a in env.legal_actions(i):
        n = 1 + distance[(r + MOVES[a][0], c + MOVES[a][1])] + 6 * flags[a] + (12 if a == STAY else 0)
        scores[a] = straight_drive_value(n) - straight_drive_value(distance[(r, c)])
    return scores


def train(city, agents, n_trips, seed=0, log_every=500):
    """Обучение: поездки со всеми курьерами сразу, каждый агент учится на своих наградах."""
    rng = np.random.default_rng(seed)
    history = []
    for trip in range(n_trips):
        p = float(rng.choice(TRAIN_SPAWN_PROBABILITIES))
        env = CityTripEnv(city, len(agents), p, seed=int(rng.integers(TEST_SEED_BASE)))
        for agent in agents:
            agent.start_trip(trip, n_trips)
        while not env.done():
            cells_before = list(env.cells)
            actions = {i: agents[i].act(env, i, explore=True) for i in range(len(agents)) if env.active(i)}
            rewards = env.step(actions)
            for i, reward in rewards.items():
                agents[i].learn(env, i, shaped_reward(env, i, reward, cells_before[i]))
        for agent in agents:
            agent.end_trip()
        history.append({"trip": trip, "p": p, **{f"courier{i + 1}": env.status[i] for i in range(len(agents))}})
        if log_every and (trip + 1) % log_every == 0:
            recent = history[-log_every:]
            ok = [np.mean([h[f"courier{i + 1}"] == "доставка" for h in recent]) for i in range(len(agents))]
            print(f"поездка {trip + 1}: доля доставок за последние {log_every}: {np.round(ok, 2)}", flush=True)
    return history

# %% [markdown]
# ## 9. SARSA и Q-обучение
#
# Состояние для таблицы: клетка курьера (он знает свои координаты), 5 флагов опасности (по одному
# на действие) и память "шагов без приближения" (0-3): до 2116 x 32 x 4 состояний и 5 действий;
# строки таблицы заполняются при первом посещении состояния. Таблица заполняется оценками начальной
# стратегии, поэтому до обучения жадный выбор по ней повторяет "Нетерпеливого кратчайшего" (с точностью
# до того, что таблица видит не сами машины, а только флаги опасности).
#
# Обновление: `Q(s,a) += alpha * (цель - Q(s,a))`, где цель
# * SARSA: `r + gamma * Q(s', a')`, a' - действие, которое курьер действительно выберет;
# * Q-обучение: `r + gamma * max Q(s', .)` - лучшее действие в следующем состоянии.

# %%
class TabularAgent:
    def __init__(self, city, method, alpha=(0.1, 0.01), epsilon=(0.1, 0.01), seed=0):
        self.city, self.method = city, method
        self.cell_index = {cell: k for k, cell in enumerate(sorted(city.road))}
        self.Q = np.full((len(self.cell_index), 32, 4, 5), np.nan)  # NaN - состояние ещё не встречалось
        self.alpha_range, self.epsilon_range = alpha, epsilon
        self.alpha, self.epsilon = alpha[1], 0.0
        self.rng = np.random.default_rng(seed)
        self.pending = None  # (состояние, действие, награда) для SARSA ждёт следующего действия

    def state(self, env, i):
        flags = danger_flags(env, i)
        key = (self.cell_index[env.cells[i]], sum(1 << k for k, f in enumerate(flags) if f), stall_level(env, i))
        if np.isnan(self.Q[key][0]):
            self.Q[key] = initial_action_scores(env, i, flags)  # начальная стратегия как стартовая оценка
        return key

    def choose(self, key, explore):
        legal = np.flatnonzero(np.isfinite(self.Q[key]))
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.choice(legal))
        return int(legal[np.argmax(self.Q[key][legal])])

    def start_trip(self, trip, n_trips):
        if not hasattr(self, "alphas") or len(self.alphas) != n_trips:
            self.alphas = decay_schedule(*self.alpha_range, 0.5, n_trips)
            self.epsilons = decay_schedule(*self.epsilon_range, 0.9, n_trips)
        self.alpha, self.epsilon = self.alphas[trip], self.epsilons[trip]

    def update(self, key, action, target):
        self.Q[key][action] += self.alpha * (target - self.Q[key][action])

    def act(self, env, i, explore=False):
        key = self.state(env, i)
        action = self.choose(key, explore)
        if explore and self.pending is not None:  # SARSA: теперь известно a', обновляем прошлый шаг
            s, a, r = self.pending
            self.update(s, a, r + GAMMA * self.Q[key][action])
            self.pending = None
        self.last = (key, action)
        return action

    def learn(self, env, i, reward):
        key, action = self.last
        if env.status[i] in ("доставка", "авария"):
            self.update(key, action, reward)       # конечное состояние: будущего нет
            return
        next_key = self.state(env, i)
        if self.method == "q" or env.status[i] == "лимит":
            # Q-обучение - всегда; SARSA - при обрыве по лимиту шагов (следующего действия не будет).
            next_value = np.nanmax(np.where(np.isfinite(self.Q[next_key]), self.Q[next_key], np.nan))
            self.update(key, action, reward + GAMMA * next_value)
        else:
            self.pending = (key, action, reward)

    def end_trip(self):
        self.pending = None

# %% [markdown]
# ## 10. Признаки для нейросетей
#
# Сеть получает вектор из 74 чисел:
# * для каждого из 5 действий: допустимо ли, как меняется расстояние до цели (-1, 0, +1), флаг опасности,
#   есть ли транспорт в целевой клетке (5 x 4 = 20);
# * окно 5 x 5 вокруг курьера: видимые клетки дороги и транспорт в них (25 + 25 = 50);
# * строка и столбец курьера, расстояние до цели и память "шагов без приближения", приведённые к
#   диапазону около [0, 1] (4).

# %%
N_FEATURES = 74


def features(env, i):
    city, (r, c) = env.city, env.cells[i]
    distance = city.distance_to[env.routes[i][1]]
    seen = set(visible_vehicles(env, i))
    flags = danger_flags(env, i, seen)
    x = np.zeros(N_FEATURES, dtype=np.float32)
    legal = np.zeros(5, dtype=bool)
    for a, (dr, dc) in enumerate(MOVES):
        target = (r + dr, c + dc)
        if target in city.road:
            legal[a] = True
            x[4 * a:4 * a + 4] = (1, distance[target] - distance[(r, c)], flags[a], target in seen)
    for cell in city.visible[(r, c)]:
        k = (cell[0] - r + 2) * 5 + (cell[1] - c + 2)
        if 0 <= k < 25 and abs(cell[0] - r) <= 2 and abs(cell[1] - c) <= 2:
            x[20 + k] = 1
            x[45 + k] = cell in seen
    x[70:74] = (r / city.shape[0], c / city.shape[1], distance[(r, c)] / 300, stall_level(env, i) / 3)
    return x, legal, flags


def collect_initial_states(city, n_couriers, n_trips=300, seed=0):
    """Состояния из поездок начальной стратегии: на них сети учатся её повторять."""
    rng = np.random.default_rng(seed)
    xs, legals, scores = [], [], []
    for _ in range(n_trips):
        env = CityTripEnv(city, n_couriers, float(rng.choice(TRAIN_SPAWN_PROBABILITIES)), int(rng.integers(TEST_SEED_BASE)))
        while not env.done():
            actions = {}
            for i in range(n_couriers):
                if env.active(i):
                    x, legal, flags = features(env, i)
                    xs.append(x), legals.append(legal), scores.append(initial_action_scores(env, i, flags))
                    actions[i] = impatient_shortest(env, i)
            env.step(actions)
    return np.array(xs), np.array(legals), np.array(scores, dtype=np.float32)

# %% [markdown]
# ## 11. DQN (вариант Double DQN)
#
# Таблицу заменяет сеть 74 -> 128 -> 128 -> 5, выдающая Q всех действий. Для устойчивости:
# * буфер опыта: обучение на псевдослучайных пакетах из последних 50 000 шагов, а не на подряд идущих;
# * целевая сеть: копия, которая считает цели и обновляется раз в 1000 шагов обучения;
# * двойной DQN (DDQN): лучшее следующее действие выбирает основная сеть, а оценивает его целевая.
#   Обычный DQN (выбор и оценка одной сетью) завышал оценки и расходился: доля доставок в обучении
#   падала с 0.6 до 0.1-0.2;
# * функция потерь Хьюбера, ограничение длины градиента;
# * награды внутри сети делятся на 100 (`DQN_SCALE`), чтобы оценки оставались в пределах единиц.
# До обучения сеть подгоняется к стартовым оценкам начальной стратегии (как таблица в п. 9).

# %%
torch.set_num_threads(1)
DQN_SCALE = 0.01  # масштаб наград и оценок внутри DQN


def make_network(n_outputs=5):
    return nn.Sequential(nn.Linear(N_FEATURES, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, n_outputs))


class DQNAgent:
    def __init__(self, initial_states, epsilon=(0.1, 0.01), lr=1e-4, buffer_size=50_000, batch_size=64,
                 train_every=4, target_every=1000, seed=0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.net = make_network()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.epsilon_range, self.epsilon = epsilon, 0.0
        self.batch_size, self.train_every, self.target_every = batch_size, train_every, target_every
        self.buffer = {"x": np.zeros((buffer_size, N_FEATURES), np.float32), "a": np.zeros(buffer_size, np.int64),
                       "r": np.zeros(buffer_size, np.float32), "x2": np.zeros((buffer_size, N_FEATURES), np.float32),
                       "legal2": np.zeros((buffer_size, 5), bool), "end": np.zeros(buffer_size, np.float32)}
        self.size = self.position = self.steps = 0
        self.imitate(*initial_states)
        self.target = make_network()
        self.target.load_state_dict(self.net.state_dict())

    def imitate(self, xs, legals, scores, epochs=30):
        """Подгонка сети к стартовым оценкам (только допустимые действия)."""
        x, mask = torch.tensor(xs), torch.tensor(legals)
        y = torch.tensor(np.where(legals, scores * DQN_SCALE, 0.0), dtype=torch.float32)
        for _ in range(epochs):
            for batch in torch.randperm(len(x)).split(256):
                loss = ((self.net(x[batch]) - y[batch]) ** 2)[mask[batch]].mean()
                self.optimizer.zero_grad(), loss.backward(), self.optimizer.step()

    def q_values(self, x, legal):
        with torch.no_grad():
            q = self.net(torch.from_numpy(x)).numpy()
        return np.where(legal, q, -np.inf)

    def start_trip(self, trip, n_trips):
        if not hasattr(self, "epsilons") or len(self.epsilons) != n_trips:
            self.epsilons = decay_schedule(*self.epsilon_range, 0.9, n_trips)
        self.epsilon = self.epsilons[trip]

    def act(self, env, i, explore=False):
        x, legal, _ = features(env, i)
        if explore and self.rng.random() < self.epsilon:
            action = int(self.rng.choice(np.flatnonzero(legal)))
        else:
            action = int(np.argmax(self.q_values(x, legal)))
        self.last = (x, action)
        return action

    def learn(self, env, i, reward):
        x, action = self.last
        end = env.status[i] in ("доставка", "авария")
        x2, legal2, _ = features(env, i)
        b, k = self.buffer, self.position
        b["x"][k], b["a"][k], b["r"][k], b["x2"][k], b["legal2"][k], b["end"][k] = x, action, reward * DQN_SCALE, x2, legal2, end
        self.position = (k + 1) % len(b["a"])
        self.size = min(self.size + 1, len(b["a"]))
        self.steps += 1
        if self.size >= 1000 and self.steps % self.train_every == 0:
            self.optimize()

    def optimize(self):
        idx = self.rng.integers(self.size, size=self.batch_size)
        b = {key: torch.from_numpy(value[idx]) for key, value in self.buffer.items()}
        with torch.no_grad():
            best_next = self.net(b["x2"]).masked_fill(~b["legal2"], -1e9).argmax(dim=1, keepdim=True)
            next_q = self.target(b["x2"]).gather(1, best_next).squeeze(1)
            target = b["r"] + GAMMA * next_q * (1 - b["end"])
        q = self.net(b["x"]).gather(1, b["a"][:, None]).squeeze(1)
        loss = nn.functional.huber_loss(q, target)
        self.optimizer.zero_grad(), loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.optimizer.step()
        self.updates = getattr(self, "updates", 0) + 1
        if self.updates % self.target_every == 0:
            self.target.load_state_dict(self.net.state_dict())

    def end_trip(self):
        pass

# %% [markdown]
# ## 12. VPG (vanilla policy gradient)
#
# Сеть стратегии выдаёт вероятности 5 действий; вторая сеть оценивает ценность состояния V(s).
# После поездки для каждого шага считаем выгоду G (сумму дисконтированных наград до конца) и
# преимущество G - V(s): насколько вышло лучше обычного. Вероятность действия увеличиваем
# пропорционально преимуществу, плюс небольшая награда за энтропию, чтобы стратегия не застыла
# слишком рано. До обучения сеть стратегии учится повторять "Нетерпеливого кратчайшего"
# (со сглаженными метками, чтобы у остальных действий осталась ненулевая вероятность).
# При проверке курьер берёт самое вероятное действие.

# %%
class VPGAgent:
    def __init__(self, initial_states, initial_actions, lr=1e-4, value_lr=1e-3, entropy=0.01,
                 trips_per_update=8, seed=0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.policy, self.value = make_network(5), make_network(1)
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=value_lr)
        self.entropy, self.trips_per_update = entropy, trips_per_update
        self.imitate(initial_states[0], initial_states[1], initial_actions)
        self.trip_steps, self.batch = [], []

    def imitate(self, xs, legals, actions, epochs=30, smoothing=0.1):
        """Обучение с учителем: копируем выбор начальной стратегии (метки сглажены)."""
        optimizer = torch.optim.Adam(self.policy.parameters(), lr=1e-3)
        x, mask, y = torch.tensor(xs), torch.tensor(legals), torch.tensor(actions)
        for _ in range(epochs):
            for batch in torch.randperm(len(x)).split(256):
                logits = self.policy(x[batch]).masked_fill(~mask[batch], -1e9)
                target = mask[batch].float() * smoothing / mask[batch].sum(1, keepdim=True)
                target[torch.arange(len(batch)), y[batch]] += 1 - smoothing
                loss = -(target * torch.log_softmax(logits, 1)).sum(1).mean()
                optimizer.zero_grad(), loss.backward(), optimizer.step()

    def distribution(self, x, legal):
        logits = self.policy(torch.as_tensor(x)).masked_fill(~torch.as_tensor(legal), -1e9)
        return torch.distributions.Categorical(logits=logits)

    def start_trip(self, trip, n_trips):
        self.trip_steps = []

    def act(self, env, i, explore=False):
        x, legal, _ = features(env, i)
        with torch.no_grad():
            dist = self.distribution(x, legal)
            action = int(dist.sample()) if explore else int(dist.probs.argmax())
        self.last = (x, legal, action)
        return action

    def learn(self, env, i, reward):
        self.trip_steps.append((*self.last, reward))
        if env.status[i] == "лимит":  # обрыв по лимиту: оцениваем хвост ценностью следующего состояния
            with torch.no_grad():
                self.bootstrap = float(self.value(torch.from_numpy(features(env, i)[0])))
        elif env.status[i] != "в пути":
            self.bootstrap = 0.0

    def end_trip(self):
        if not self.trip_steps:
            return
        returns, g = [], getattr(self, "bootstrap", 0.0)
        for *_, reward in reversed(self.trip_steps):
            g = reward + GAMMA * g
            returns.append(g)
        self.batch.append((self.trip_steps, returns[::-1]))
        if len(self.batch) >= self.trips_per_update:
            self.optimize()
            self.batch = []

    def optimize(self):
        steps = [s for trip, _ in self.batch for s in trip]
        x = torch.tensor(np.array([s[0] for s in steps]))
        legal = torch.tensor(np.array([s[1] for s in steps]))
        actions = torch.tensor([s[2] for s in steps])
        returns = torch.tensor([g for _, rs in self.batch for g in rs], dtype=torch.float32)
        values = self.value(x).squeeze(1)
        advantage = (returns - values).detach()
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        logits = self.policy(x).masked_fill(~legal, -1e9)
        dist = torch.distributions.Categorical(logits=logits)
        policy_loss = -(dist.log_prob(actions) * advantage).mean() - self.entropy * dist.entropy().mean()
        self.policy_optimizer.zero_grad(), policy_loss.backward(), self.policy_optimizer.step()
        value_loss = nn.functional.mse_loss(values, returns)
        self.value_optimizer.zero_grad(), value_loss.backward(), self.value_optimizer.step()

# %% [markdown]
# ## 13. Эксперимент
#
# Для каждого алгоритма и числа курьеров (1, 2, 3) обучаем агентов одинаковое число поездок
# `N_TRAIN_TRIPS` и сохраняем их в `results/models`. Затем все стратегии - начальную и 4 обученные -
# проверяем на одних и тех же поездках, которых не было в обучении: 4 значения p x 5 сидов x 100 поездок.

# %%
METHODS = ("sarsa", "q", "dqn", "vpg")
STRATEGY_NAMES = {"initial": "Начальная", "sarsa": "SARSA", "q": "Q-обучение", "dqn": "DQN", "vpg": "VPG"}
SPAWN_PROBABILITIES = (0, 0.005, 0.02, 0.05)
TEST_SEEDS = 5
TRIPS_PER_SEED = 100
N_TRAIN_TRIPS = 10_000
MODEL_DIR = RESULTS_DIR / "models"


def make_agents(city, method, n_couriers, seed=0):
    """Агенты для каждого курьера; сети сначала учатся повторять начальную стратегию."""
    if method in ("sarsa", "q"):
        return [TabularAgent(city, method, seed=seed + i) for i in range(n_couriers)]
    xs, legals, scores = collect_initial_states(city, n_couriers, seed=seed)
    if method == "dqn":
        return [DQNAgent((xs, legals, scores), seed=seed + i) for i in range(n_couriers)]
    actions = np.argmax(scores, axis=1)
    return [VPGAgent((xs, legals), actions, seed=seed + i) for i in range(n_couriers)]


def model_path(method, n_couriers, courier):
    return MODEL_DIR / f"{method}_n{n_couriers}_courier{courier + 1}.pt"


def save_agents(agents, method, n_couriers):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for i, agent in enumerate(agents):
        state = {"Q": torch.from_numpy(agent.Q.astype(np.float32))} if method in ("sarsa", "q") else \
            {"net": agent.net.state_dict()} if method == "dqn" else {"net": agent.policy.state_dict()}
        torch.save(state, model_path(method, n_couriers, i))


def load_policies(city, method, n_couriers):
    """Жадные стратегии обученных курьеров (без исследования)."""
    policies = []
    for i in range(n_couriers):
        state = torch.load(model_path(method, n_couriers, i))
        if method in ("sarsa", "q"):
            agent = TabularAgent(city, method)
            agent.Q = state["Q"].numpy().astype(np.float64)
        else:
            agent = DQNAgent.__new__(DQNAgent) if method == "dqn" else VPGAgent.__new__(VPGAgent)
            net = make_network(5)
            net.load_state_dict(state["net"])
            agent.net = agent.policy = net
            agent.rng = np.random.default_rng(0)
        policies.append(lambda env, i, agent=agent: agent.act(env, i, explore=False))
    return policies


def train_and_save(city, method, n_couriers, n_trips=N_TRAIN_TRIPS, seed=0):
    agents = make_agents(city, method, n_couriers, seed)
    history = train(city, agents, n_trips, seed=seed)
    save_agents(agents, method, n_couriers)
    return history


def evaluate(city, strategy, n_couriers, policies=None):
    """Проверка стратегии: строки по каждому курьеру каждой поездки."""
    if policies is None:
        policies = [impatient_shortest] * n_couriers if strategy == "initial" else load_policies(city, strategy, n_couriers)
    rows = []
    for p in SPAWN_PROBABILITIES:
        for seed in range(TEST_SEEDS):
            for trip in range(TRIPS_PER_SEED):
                results, _ = run_episode(city, policies, p, TEST_SEED_BASE + seed * 1000 + trip)
                rows += [{"strategy": strategy, "n_couriers": n_couriers, "p": p, "seed": seed, "trip": trip, **r}
                         for r in results]
    return rows
