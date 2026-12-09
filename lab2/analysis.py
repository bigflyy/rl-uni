# %% [markdown]
# ## 14. Карта (пункт 1 отчёта)
#
# Карта - центр Павлодара из OpenStreetMap (задание 1), дороги истончены до одной клетки
# (`build_map.py`): 2116 дорожных клеток, 74 перекрёстка. Цветом показаны кратчайшие маршруты курьеров.

# %%
import base64

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import HTML, display
from matplotlib import font_manager
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont

COURIER_COLORS = ("#d62728", "#2ca02c", "#1f77b4")
STRATEGY_COLORS = {"initial": "#7f7f7f", "sarsa": "#ff7f0e", "q": "#9467bd", "dqn": "#17becf", "vpg": "#e377c2"}
city = CityMap(DATA_DIR / "citymap.txt")


def shortest_route(city, start, goal):
    distance, path = city.distance_to[goal], [start]
    while path[-1] != goal:
        path.append(min(city.neighbors[path[-1]], key=distance.__getitem__))
    return path


def draw_map(ax, city, n_couriers=3):
    image = np.ones((*city.shape, 3))
    for cell in city.road:
        image[cell] = (0.8, 0.8, 0.8)
    for k, (start, goal) in enumerate(COURIER_ROUTES[:n_couriers]):
        for cell in shortest_route(city, start, goal):
            image[cell] = plt.matplotlib.colors.to_rgb(COURIER_COLORS[k])
    ax.imshow(image, interpolation="nearest")
    for k, (start, goal) in enumerate(COURIER_ROUTES[:n_couriers]):
        ax.text(start[1] + 2, start[0] + 1, f"С{k + 1}", color=COURIER_COLORS[k], weight="bold")
        ax.text(goal[1] - 9, goal[0] + 4, f"П{k + 1}", color=COURIER_COLORS[k], weight="bold")
    for k, source in enumerate(city.sources):
        ax.plot(source[1], source[0], "ks", markersize=5)
        ax.text(source[1] + 2, source[0] - 1, f"T{k + 1}", fontsize=8)
    ax.set_xticks([]), ax.set_yticks([])


fig, ax = plt.subplots(figsize=(8, 8))
draw_map(ax, city)
ax.set_title("Карта 160 x 160: С - старт, П - пункт доставки, T - источник ботов")
fig.savefig(RESULTS_DIR / "map.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 15. Проверка правил ботов

# %%
check_bot_rules(city)

# %% [markdown]
# ## 16. Обучение и проверка
#
# Обученные агенты, история обучения и результаты проверки сохраняются; если файлы уже есть, ячейка их
# только загружает. Все 12 обучений (4 алгоритма x 1, 2, 3 курьера, по 10 000 поездок) заняли около 4 ч
# процессорного времени, поэтому они выполнены этой же ячейкой заранее, а при повторном запуске ноутбука
# загружаются.
# Ход обучения показывают кривые обучения ниже.

# %%
for method in METHODS:
    loaded = []
    for n in (1, 2, 3):
        if model_path(method, n, 0).exists():
            loaded.append(n)
        else:
            history = train_and_save(city, method, n)
            pd.DataFrame(history).to_csv(RESULTS_DIR / f"history_{method}_n{n}.csv", index=False)
    if loaded:
        print(f"{STRATEGY_NAMES[method]}: модели для {', '.join(map(str, loaded))} курьеров загружены из "
              f"{MODEL_DIR} (обучены ранее, по {N_TRAIN_TRIPS} поездок)")
(RESULTS_DIR / "evaluation").mkdir(exist_ok=True)
for strategy in ("initial", *METHODS):
    for n in (1, 2, 3):
        path = RESULTS_DIR / "evaluation" / f"{strategy}_n{n}.csv"
        if not path.exists():
            pd.DataFrame(evaluate(city, strategy, n)).to_csv(path, index=False)
results = pd.concat([pd.read_csv(RESULTS_DIR / "evaluation" / f"{s}_n{n}.csv")
                     for s in ("initial", *METHODS) for n in (1, 2, 3)], ignore_index=True)
results["delivered"] = results.outcome == "доставка"
results["delivered_steps"] = results.steps.where(results.delivered)
summary = (results.groupby(["n_couriers", "courier", "strategy", "p"])
           .agg(success=("delivered", "mean"), crash=("outcome", lambda s: (s == "авария").mean()),
                timeout=("outcome", lambda s: (s == "лимит").mean()), steps=("delivered_steps", "mean"),
                waits=("waits", "mean"))
           .round(3).reset_index())
summary.to_csv(RESULTS_DIR / "summary.csv", index=False)

# Краткая таблица: доля доставок, % (строки - число курьеров, курьер, стратегия; столбцы - p).
# Полная таблица (аварии, лимиты, шаги, ожидания) сохранена в results/summary.csv.
strategy_order = pd.CategoricalDtype([STRATEGY_NAMES[s] for s in ("initial", *METHODS)], ordered=True)
success_table = (summary.assign(strategy=summary.strategy.map(STRATEGY_NAMES).astype(strategy_order))
                 .pivot_table(index=["n_couriers", "courier", "strategy"], columns="p", values="success",
                              observed=True) * 100).round(1)
success_table.index.names, success_table.columns.name = ["курьеров", "курьер", "стратегия"], "p"
success_table

# %% [markdown]
# ### Кривые обучения
#
# Доля доставок во время обучения,
# скользящее среднее по 500 поездкам. Одна панель - одно из 12 обучений (строка - алгоритм, столбец - число
# курьеров), одна линия - один курьер. Во время обучения p для каждой поездки выбирается псевдослучайно из
# 0.005, 0.02, 0.05, а курьеры исследуют: SARSA, Q-обучение и DQN делают псевдослучайное действие с вероятностью
# epsilon, VPG выбирает действие по своим вероятностям. Пунктир того же цвета - доля доставок этого курьера
# при начальной стратегии без псевдослучайных действий и при тех же p (по проверочным поездкам).

# %%
WINDOW = 500
# Ориентир: доля доставок начальной стратегии в среднем по p обучения (из проверки)
initial_mix = (summary[(summary.strategy == "initial") & summary.p.isin(TRAIN_SPAWN_PROBABILITIES)]
               .groupby(["n_couriers", "courier"]).success.mean())
fig, axes = plt.subplots(len(METHODS), 3, figsize=(14, 13), sharex=True, sharey=True)
learning_rows = []
for row, method in enumerate(METHODS):
    for n in (1, 2, 3):
        ax = axes[row][n - 1]
        history = pd.read_csv(RESULTS_DIR / f"history_{method}_n{n}.csv")
        for k in range(n):
            delivered = (history[f"courier{k + 1}"] == "доставка").astype(float)
            ax.plot(delivered.rolling(WINDOW).mean(), color=COURIER_COLORS[k], linewidth=1.3)
            ax.axhline(initial_mix[(n, k + 1)], color=COURIER_COLORS[k], linestyle="--", linewidth=1, alpha=0.8)
            learning_rows.append({"курьеров": n, "курьер": k + 1, "стратегия": STRATEGY_NAMES[method],
                                  "первые 1000 поездок": delivered[:1000].mean(),
                                  "последние 1000 поездок": delivered[-1000:].mean()})
        ax.set_title(f"{STRATEGY_NAMES[method]}, курьеров: {n}")
        ax.grid(alpha=0.3)
        if n == 1:
            ax.set_ylabel("доля доставок\n(среднее за 500 поездок)")
        if row == len(METHODS) - 1:
            ax.set_xlabel("поездка обучения")
axes[0][0].set_ylim(0.2, 1.02)
legend = [Line2D([], [], color=COURIER_COLORS[k], label=f"курьер {k + 1}") for k in range(3)]
legend.append(Line2D([], [], color="black", linestyle="--", label="начальная стратегия (тот же курьер)"))
fig.legend(handles=legend, loc="upper center", ncol=4, fontsize=11, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(RESULTS_DIR / "learning.png", dpi=130)
plt.show()

learning = pd.DataFrame(learning_rows).set_index(["курьеров", "курьер", "стратегия"]).sort_index().round(3)
learning.to_csv(RESULTS_DIR / "learning.csv")
learning

# %% [markdown]
# Убывание скорости обучения alpha (SARSA, Q-обучение) и доли псевдослучайных действий epsilon (SARSA, Q-обучение,
# DQN) по поездкам обучения - функция `decay_schedule`. У DQN и VPG постоянная скорость
# обучения оптимизатора Adam (1e-4; у сети ценности VPG - 1e-3), VPG исследует за счёт псевдослучайного выбора по вероятностям.

# %%
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(decay_schedule(0.1, 0.01, 0.5, N_TRAIN_TRIPS), color="black", label="alpha (SARSA, Q-обучение)")
ax.plot(decay_schedule(0.1, 0.01, 0.9, N_TRAIN_TRIPS), color="#8c564b", linestyle="--",
        label="epsilon (SARSA, Q-обучение, DQN)")
ax.set_xlabel("поездка обучения")
ax.set_ylabel("значение")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "schedules.png", dpi=130)
plt.show()

# %% [markdown]
# ## 17. Доставка и число шагов в зависимости от трафика (пункт 2 отчёта)
#
# Для каждого числа курьеров и каждого курьера: доля доставок и среднее число шагов успешной доставки
# в зависимости от вероятности появления бота `p`, для начальной стратегии и четырёх обученных.
# Вертикальные отрезки - разброс между 5 сидами проверки (стандартное отклонение).

# %%
by_seed = (results.groupby(["n_couriers", "courier", "strategy", "p", "seed"])
           .agg(success=("delivered", "mean"), steps=("delivered_steps", "mean")).reset_index())


def plot_against_traffic(n_couriers):
    fig, axes = plt.subplots(n_couriers, 2, figsize=(11, 3.2 * n_couriers), squeeze=False)
    for i in range(n_couriers):
        for strategy in ("initial", *METHODS):
            data = by_seed[(by_seed.n_couriers == n_couriers) & (by_seed.courier == i + 1) & (by_seed.strategy == strategy)]
            stats = data.groupby("p")[["success", "steps"]].agg(["mean", "std"])
            for ax, metric in zip(axes[i], ("success", "steps")):
                ax.errorbar(stats.index, stats[metric]["mean"], yerr=stats[metric]["std"], marker="o",
                            capsize=3, color=STRATEGY_COLORS[strategy], label=STRATEGY_NAMES[strategy])
        axes[i][0].set_ylabel(f"курьер {i + 1}\nдоля доставок")
        axes[i][1].set_ylabel("шагов до доставки")
    for ax in axes[-1]:
        ax.set_xlabel("вероятность появления бота p")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"Курьеров: {n_couriers}")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"traffic_n{n_couriers}.png", dpi=130)
    plt.show()


for n in (1, 2, 3):
    plot_against_traffic(n)

# %% [markdown]
# ## 18. Как меняются стратегии с числом курьеров (пункт 3 отчёта)
#
# Курьер 1 едет один, с одним и с двумя другими курьерами. Сравниваем при p = 0.02 его долю доставок,
# шаги и ожидания, а также насколько отличаются сами решения: на одних и тех же состояниях сравниваем
# действие стратегии, обученной для одного курьера, и стратегии, обученной вместе с другими.

# %%
courier1 = summary[(summary.courier == 1) & (summary.p == 0.02)].pivot(index="strategy", columns="n_couriers",
                                                                         values=["success", "steps", "waits"])
display(courier1.loc[["initial", *METHODS]])


def action_agreement(city, method, n_other, n_states=3000, seed=0):
    """Доля состояний курьера 1, где стратегии "один" и "вместе с n_other" выбирают одно действие."""
    alone, together = load_policies(city, method, 1)[0], load_policies(city, method, n_other)[0]
    rng, same = np.random.default_rng(seed), []
    team = load_policies(city, method, n_other)
    while len(same) < n_states:
        env = CityTripEnv(city, n_other, 0.02, int(rng.integers(TEST_SEED_BASE)))
        while not env.done() and len(same) < n_states:
            if env.active(0):
                same.append(alone(env, 0) == together(env, 0))
            env.step({i: team[i](env, i) for i in range(n_other) if env.active(i)})
    return float(np.mean(same))


TEAM_NAMES = {2: "с одним другим курьером", 3: "с двумя другими курьерами"}
agreement = pd.DataFrame({method: {TEAM_NAMES[n]: action_agreement(city, method, n) for n in (2, 3)}
                          for method in METHODS})
agreement.to_csv(RESULTS_DIR / "agreement.csv")
agreement.round(3)

# %% [markdown]
# ## 19. Где ездят курьеры и где они попадают в аварии
#
# Для каждой стратегии берутся те же 100 проверочных поездок при p = 0.02 (первый сид проверки, те же поездки,
# что в таблицах выше). Цвет клетки - сколько шагов курьеры провели в ней за 100 поездок (логарифмическая
# шкала), крестик - место аварии, кружок - где курьер стоял, когда кончился лимит шагов. Карта обрезана до
# строк 0-119: ниже маршрутов нет.

# %%
ROUTE_TRIPS = 100
ROUTE_P = 0.02
MAP_ROWS = 120                   # строки карты, на которых лежат маршруты
JUNCTION = (41, 73)              # центральный перекрёсток, где встречаются маршруты (build_map.py)
STRATEGIES = ("initial", *METHODS)


def strategy_policies(strategy, n_couriers):
    """Стратегии курьеров: начальная или обученные (выбор лучшего действия, без исследования)."""
    if strategy == "initial":
        return [impatient_shortest] * n_couriers
    return load_policies(city, strategy, n_couriers)


def collect_routes(strategy, n_couriers, p=ROUTE_P, n_trips=ROUTE_TRIPS):
    """Шаги курьеров по клеткам и места, где поездки закончились аварией или лимитом."""
    visits = np.zeros(city.shape)
    endings = []                 # (курьер, клетка, исход)
    outcomes = []
    policies = strategy_policies(strategy, n_couriers)
    for trip in range(n_trips):
        results, frames = run_episode(city, policies, p, TEST_SEED_BASE + trip, record=True)
        for cells, status, _ in frames[:-1]:
            for i, cell in enumerate(cells):
                if status[i] == "в пути":
                    visits[cell] += 1
        final_cells, final_status, _ = frames[-1]
        endings += [(i, final_cells[i], s) for i, s in enumerate(final_status) if s in ("авария", "лимит")]
        outcomes += [r["outcome"] for r in results]
    return {"visits": visits, "endings": endings, "outcomes": pd.Series(outcomes).value_counts(normalize=True)}


def road_background(rows=slice(None), cols=slice(None)):
    """Серые дороги на белом фоне."""
    image = np.ones((*city.shape, 3))
    for cell in city.road:
        image[cell] = (0.85, 0.85, 0.85)
    return image[rows, cols]


def plot_routes(n_couriers, routes, file_name):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    norm = LogNorm(1, max(r["visits"].max() for r in routes.values()))
    for ax, strategy in zip(axes.flat, STRATEGIES):
        data = routes[strategy]
        ax.imshow(road_background(slice(0, MAP_ROWS)), interpolation="nearest")
        heat = ax.imshow(np.ma.masked_equal(data["visits"][:MAP_ROWS], 0), cmap="viridis", norm=norm,
                         interpolation="nearest")
        for i, cell, outcome in data["endings"]:
            ax.plot(cell[1], cell[0], "x" if outcome == "авария" else "o", color=COURIER_COLORS[i],
                    markersize=7 if outcome == "авария" else 9, markeredgewidth=1.6, fillstyle="none")
        share = data["outcomes"]
        ax.set_title(f"{STRATEGY_NAMES[strategy]}: доставки {share.get('доставка', 0):.0%}, "
                     f"аварии {share.get('авария', 0):.0%}, лимит {share.get('лимит', 0):.0%}", fontsize=11)
        ax.set_xticks([]), ax.set_yticks([])
    # Последняя клетка сетки: шкала цвета и легенда
    info = axes[1][2]
    info.axis("off")
    bar = fig.colorbar(heat, cax=info.inset_axes([0.05, 0.75, 0.9, 0.07]), orientation="horizontal")
    bar.set_label(f"шагов в клетке за {ROUTE_TRIPS} поездок")
    marks = [Line2D([], [], color=COURIER_COLORS[k], marker="x", linestyle="", markersize=8, markeredgewidth=1.6,
                    label=f"авария курьера {k + 1}") for k in range(n_couriers)]
    marks += [Line2D([], [], color=COURIER_COLORS[k], marker="o", fillstyle="none", linestyle="", markersize=9,
                     label=f"лимит курьера {k + 1}") for k in range(n_couriers)]
    info.legend(handles=marks, loc="upper center", bbox_to_anchor=(0.5, 0.55), ncol=2 if n_couriers > 1 else 1,
                fontsize=10, frameon=False)
    fig.suptitle(f"Курьеров: {n_couriers}, p = {ROUTE_P}, {ROUTE_TRIPS} проверочных поездок на стратегию")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / file_name, dpi=130)
    plt.show()


routes = {n: {strategy: collect_routes(strategy, n) for strategy in STRATEGIES} for n in (1, 2, 3)}
plot_routes(1, routes[1], "routes_n1.png")
plot_routes(2, routes[2], "routes_n2.png")
plot_routes(3, routes[3], "routes_n3.png")

# %% [markdown]
# **Один курьер.** Все стратегии едут одной кратчайшей дорогой; тусклые петли - редкие отступления от ботов.
# Почти все аварии случаются в первые 35 шагов: источник ботов T1 (7, 14) стоит в соседней клетке со стартом
# курьера 1 (8, 14), и выпущенные там боты едут по той же улице. Дальше по маршруту аварий единицы. SARSA и
# Q-обучение часть аварий получают, отступив от бота назад, на запад от старта.
#
# **Два курьера.** Аварии курьера 1 - те же, у старта. При начальной стратегии и VPG кружки курьера 2 (лимит)
# стоят у центрального перекрёстка и сразу за ним: время ушло на взаимные отступления. У SARSA, Q-обучения и
# DQN лимитов у перекрёстка нет. Аварии курьера 2 - на улице к северу от источника ботов T4 (89, 73).
#
# **Три курьера.** Кружки (лимит) у начальной стратегии и VPG собраны у центрального перекрёстка - это взаимная
# блокировка курьеров. У DQN курьер 1 в половине поездок стоит до лимита в клетке (38, 100), восточнее
# перекрёстка.
#
# **Центральный перекрёсток, два курьера.** Ниже - увеличенный фрагмент карты вокруг перекрёстка, где сходятся
# маршруты курьеров 1 и 2: сколько шагов в среднем за поездку курьеры проводят в каждой клетке (сумма двух
# курьеров). При начальной стратегии они подолгу топчутся перед перекрёстком (взаимная блокировка),
# обученные стратегии проезжают его почти сразу.

# %%
ZOOM = 14                        # клеток от перекрёстка в каждую сторону


def junction_steps(visits, radius=3):
    """Шагов за поездку в клетках не дальше radius (по прямой) от перекрёстка."""
    r, c = JUNCTION
    return visits[r - radius:r + radius + 1, c - radius:c + radius + 1].sum() / ROUTE_TRIPS


rows, cols = slice(JUNCTION[0] - ZOOM, JUNCTION[0] + ZOOM + 1), slice(JUNCTION[1] - ZOOM, JUNCTION[1] + ZOOM + 1)
per_trip = {s: routes[2][s]["visits"][rows, cols] / ROUTE_TRIPS for s in STRATEGIES}
norm = LogNorm(0.05, max(v.max() for v in per_trip.values()))
fig, axes = plt.subplots(1, 5, figsize=(16, 3.9))
for ax, strategy in zip(axes, STRATEGIES):
    ax.imshow(road_background(rows, cols), interpolation="nearest")
    heat = ax.imshow(np.ma.masked_less(per_trip[strategy], 0.05), cmap="magma_r", norm=norm, interpolation="nearest")
    ax.plot(ZOOM, ZOOM, "s", markersize=11, markerfacecolor="none", markeredgecolor="black")
    ax.set_title(f"{STRATEGY_NAMES[strategy]}\n{junction_steps(routes[2][strategy]['visits']):.0f} шагов у перекрёстка")
    ax.set_xticks([]), ax.set_yticks([])
fig.colorbar(heat, ax=axes, fraction=0.02, pad=0.01, label="шагов в клетке за поездку")
fig.suptitle(f"Два курьера, p = {ROUTE_P}: центральный перекрёсток (квадрат) и {ZOOM} клеток вокруг; "
             "'у перекрёстка' - в квадрате 7 x 7 клеток с центром в нём", y=1.02)
fig.savefig(RESULTS_DIR / "junction_n2.png", dpi=130, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 20. Анимация поездок (пункт 4 отчёта)
#
# Кадр - вся карта, клетка = 3 x 3 пикселя. Курьеры - цветные квадраты, боты - чёрные, пункты доставки -
# цветные рамки. GIF сохраняются в `results/`, несколько кадров - отдельными картинками для отчёта.

# %%
SCALE = 3
FONT = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 12)  # шрифт с кириллицей


def render_frame(city, n_couriers, frame, title):
    cells, status, bots = frame
    image = np.full((*city.shape, 3), 255, np.uint8)
    for cell in city.road:
        image[cell] = (205, 205, 205)
    image = image.repeat(SCALE, 0).repeat(SCALE, 1)

    def square(cell, color, half):
        r, c = cell[0] * SCALE + 1, cell[1] * SCALE + 1
        image[max(0, r - half):r + half + 1, max(0, c - half):c + half + 1] = color

    for k in range(n_couriers):
        goal = COURIER_ROUTES[k][1]
        square(goal, plt.matplotlib.colors.to_rgba_array(COURIER_COLORS[k])[0, :3] * 255, 4)
        square(goal, (255, 255, 255), 2)
    for bot in bots:
        square(bot, (0, 0, 0), 1)
    for k in range(n_couriers):
        if status[k] == "в пути":
            square(cells[k], plt.matplotlib.colors.to_rgba_array(COURIER_COLORS[k])[0, :3] * 255, 3)
    picture = Image.fromarray(image)
    canvas = Image.new("RGB", (picture.width, picture.height + 18), "white")
    canvas.paste(picture, (0, 18))
    ImageDraw.Draw(canvas).text((4, 2), title + " | " + ", ".join(f"{k + 1}: {s}" for k, s in enumerate(status)),
                                fill="black", font=FONT)
    return canvas


def save_trip_gif(city, strategy, n_couriers, p, seed, name, max_frames=400, still_frames=()):
    trip, frames = run_episode(city, strategy_policies(strategy, n_couriers), p, seed, record=True)
    shown = frames[:max_frames] + ([frames[-1]] if len(frames) > max_frames else [])
    images = [render_frame(city, n_couriers, f, f"{STRATEGY_NAMES[strategy]}, p={p}, шаг {t}")
              for t, f in enumerate(shown)]
    images[0].save(RESULTS_DIR / f"{name}.gif", save_all=True, append_images=images[1:], duration=60, loop=0,
                   optimize=True)
    for t in still_frames:
        images[min(t, len(images) - 1)].save(RESULTS_DIR / f"{name}_step{t}.png")
    return trip


# %%
# Анимации всех пяти стратегий в двух сценариях:
# 1) один курьер при p = 0.02 - одна и та же поездка (один сид трафика) для всех стратегий; берётся первая
#    проверочная поездка, в которой исходы стратегий различаются (одни доставили, другие попали в аварию);
# 2) три курьера без ботов (p = 0): видны только решения самих стратегий при встрече на перекрёстке.
def first_trip_with_different_outcomes(p=0.02, n_candidates=200):
    for trip in range(n_candidates):
        seed = TEST_SEED_BASE + trip
        outcomes = {run_episode(city, strategy_policies(s, 1), p, seed)[0][0]["outcome"] for s in STRATEGIES}
        if {"доставка", "авария"} <= outcomes:
            return seed


ONE_COURIER_SEED = first_trip_with_different_outcomes()
# Кадры у перекрёстка для отчёта: начальная стратегия и Q-обучение на шагах встречи курьеров 1 и 2
JUNCTION_STILLS = {"initial": (97, 98), "q": (99, 104)}
gif_trips = {}
for strategy in STRATEGIES:
    gif_trips[f"gif_1courier_{strategy}_p002"] = save_trip_gif(city, strategy, 1, 0.02, ONE_COURIER_SEED,
                                                                f"gif_1courier_{strategy}_p002", max_frames=650)
    gif_trips[f"gif_3couriers_{strategy}_p0"] = save_trip_gif(city, strategy, 3, 0, TEST_SEED_BASE,
                                                               f"gif_3couriers_{strategy}_p0", max_frames=650,
                                                               still_frames=JUNCTION_STILLS.get(strategy, ()))
print("поездка с одним курьером: сид", ONE_COURIER_SEED)
# Исходы показанных поездок (для подписей в отчёте и презентации)
pd.DataFrame([{"gif": name, **result} for name, trip in gif_trips.items() for result in trip]).to_csv(
    RESULTS_DIR / "gif_trips.csv", index=False)

# %%
def trip_caption(strategy, trip):
    return f"<b>{STRATEGY_NAMES[strategy]}</b>: " + "; ".join(
        f"курьер {r['courier']} - {r['outcome']}, шаг {r['steps']}" for r in trip)


def show_gifs(names, strategies):
    """GIF прямо в ноутбуке (встроены в HTML), по три в ряд, с исходом поездки под каждым."""
    figures = []
    for name, strategy in zip(names, strategies):
        data = base64.b64encode((RESULTS_DIR / f"{name}.gif").read_bytes()).decode()
        figures.append(f'<figure style="margin:0"><img src="data:image/gif;base64,{data}" style="width:100%">'
                       f'<figcaption style="font-size:12px">{trip_caption(strategy, gif_trips[name])}</figcaption>'
                       "</figure>")
    display(HTML('<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px">' + "".join(figures)
                 + "</div>"))


# %% [markdown]
# ### Один курьер, p = 0.02, одна и та же поездка
#
# Поездка одна и та же, различаются только решения курьера при встрече с ботами. В этой поездке начальная
# стратегия, DQN и VPG доставляют груз, а SARSA и Q-обучение попадают в аварию на 83-м шаге. Это согласуется
# со средними результатами: для одного курьера обучение не улучшило начальную стратегию.

# %%
show_gifs([f"gif_1courier_{s}_p002" for s in STRATEGIES], STRATEGIES)

# %% [markdown]
# ### Три курьера без ботов
#
# Курьеры 1 (красный) и 2 (зелёный) встречаются на центральном перекрёстке около 100-го шага. Начальная
# стратегия: оба отступают и снова съезжаются, пока у курьера 2 не кончится лимит (шаг 432), курьер 1
# доезжает только на 537-м шаге. SARSA, Q-обучение и VPG: после одного-двух отступлений курьеры расходятся,
# курьер 1 доезжает за 205-211 шагов. DQN: курьеры 2 и 3 доезжают, а курьер 1 с 145-го шага стоит в клетке
# (38, 100) до лимита (шаг 603).

# %%
show_gifs([f"gif_3couriers_{s}_p0" for s in STRATEGIES], STRATEGIES)

# %% [markdown]
# ### Два и три курьера среди ботов, p = 0.02
#
# Та же встреча на центральном перекрёстке, но среди ботов. Поездка одна и та же для обеих стратегий: первая
# проверочная поездка, в которой их исходы различаются (и для 2, и для 3 курьеров это сид 1000005).
# Начальная стратегия: курьеры 1 (красный) и 2 (зелёный) снова и снова съезжаются и отступают у перекрёстка
# (ещё на 200-м шаге оба там); курьер 1 так и не проезжает перекрёсток и на 279-м шаге попадает в аварию,
# курьер 2 доставляет на 284-м. Q-обучение: курьер 2 уступает, курьер 1 проезжает; все курьеры доставляют,
# курьер 1 - за 208-209 шагов.

# %%
# Начальная стратегия и Q-обучение при 2 и 3 курьерах и p = 0.02. Для каждого числа курьеров берётся первая
# проверочная поездка, в которой исходы курьеров у двух стратегий различаются; поездка одна и та же для обеих.
BOTS_STRATEGIES = ("initial", "q")


def first_trip_where_strategies_differ(n_couriers, p=0.02, n_candidates=200):
    policies = {s: strategy_policies(s, n_couriers) for s in BOTS_STRATEGIES}
    for trip in range(n_candidates):
        seed = TEST_SEED_BASE + trip
        outcomes = {tuple(r["outcome"] for r in run_episode(city, policies[s], p, seed)[0]) for s in BOTS_STRATEGIES}
        if len(outcomes) > 1:
            return seed


for n in (2, 3):
    bots_seed = first_trip_where_strategies_differ(n)
    print(f"{n} курьера: сид поездки {bots_seed}")
    for strategy in BOTS_STRATEGIES:
        name = f"gif_{n}couriers_{strategy}_p002"
        gif_trips[name] = save_trip_gif(city, strategy, n, 0.02, bots_seed, name, max_frames=650)
pd.DataFrame([{"gif": name, **result} for name, trip in gif_trips.items() for result in trip]).to_csv(
    RESULTS_DIR / "gif_trips.csv", index=False)
show_gifs([f"gif_2couriers_{s}_p002" for s in BOTS_STRATEGIES], BOTS_STRATEGIES)
show_gifs([f"gif_3couriers_{s}_p002" for s in BOTS_STRATEGIES], BOTS_STRATEGIES)

# %% [markdown]
# ### Перекрёсток крупно и медленно
#
# Та же поездка трёх курьеров без ботов, только центральный перекрёсток (по 12 клеток в каждую сторону), шаги
# 85-145, 5 кадров в секунду. Слева начальная стратегия, справа Q-обучение, кадры идут синхронно.

# %%
SLOW_STEPS = range(85, 146)      # шаги поездки, вокруг встречи курьеров 1 и 2 на перекрёстке
SLOW_ZOOM = 12                   # клеток от перекрёстка в каждую сторону
SLOW_UPSCALE = 4                 # увеличение кадра без сглаживания: клетка = 12 x 12 пикселей
TITLE_FONT = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 18)


def junction_crop(image):
    """Вырезает из кадра render_frame квадрат вокруг перекрёстка (под заголовком кадра 18 пикселей)."""
    top, left = (JUNCTION[0] - SLOW_ZOOM) * SCALE + 18, (JUNCTION[1] - SLOW_ZOOM) * SCALE
    size = (2 * SLOW_ZOOM + 1) * SCALE
    crop = image.crop((left, top, left + size, top + size))
    return crop.resize((size * SLOW_UPSCALE, size * SLOW_UPSCALE), Image.NEAREST)


def save_slow_junction_gif(strategies=("initial", "q"), name="junction_slow_3couriers_p0"):
    """Синхронная замедленная анимация перекрёстка для двух стратегий рядом."""
    trips = {s: run_episode(city, strategy_policies(s, 3), 0, TEST_SEED_BASE, record=True)[1] for s in strategies}
    images = []
    for t in SLOW_STEPS:
        panels = [junction_crop(render_frame(city, 3, trips[s][min(t, len(trips[s]) - 1)], "")) for s in strategies]
        width, height = panels[0].size
        canvas = Image.new("RGB", (len(panels) * width + 30 * (len(panels) - 1), height + 34), "white")
        draw = ImageDraw.Draw(canvas)
        for k, (strategy, panel) in enumerate(zip(strategies, panels)):
            x = k * (width + 30)
            canvas.paste(panel, (x, 34))
            draw.text((x + 4, 6), f"{STRATEGY_NAMES[strategy]}, шаг {t}", fill="black", font=TITLE_FONT)
        images.append(canvas)
    images[0].save(RESULTS_DIR / f"{name}.gif", save_all=True, append_images=images[1:], duration=200, loop=0,
                   optimize=True)
    return RESULTS_DIR / f"{name}.gif"


slow_gif = save_slow_junction_gif()
display(HTML(f'<img src="data:image/gif;base64,{base64.b64encode(slow_gif.read_bytes()).decode()}" '
             'style="width:70%">'))

# %% [markdown]
# ## 21. Выводы (пункт 6 отчёта)
#
# Числа - из таблицы `summary` (проверка: 4 значения p x 5 сидов x 100 поездок).
#
# 1. **Трафик.** Доля доставок сильно зависит от интенсивности ботов: один курьер (маршрут 201 шаг) доставляет
#    100% без ботов и 95%, 74%, 43% при p = 0.005, 0.02, 0.05. Шагов до доставки почти не прибавляется
#    (201 -> 208-214): неудачи - это аварии, а не задержки.
# 2. **Один курьер.** Ни один из четырёх алгоритмов не улучшил начальную стратегию (69-73% против 74% при
#    p = 0.02). Дороги шириной в одну клетку: встречного бота не объехать, курьер может только отступать,
#    а ожидание на месте означает аварию. "Нетерпеливый кратчайший" при обзоре в две клетки уже близок к лучшему.
# 3. **Несколько курьеров.** Начальная стратегия не умеет уступать: курьеры 1 и 2 бесконечно отступают друг
#    от друга на центральном перекрёстке (курьер 2 без ботов доставляет 0%, курьер 1 тратит 537 шагов).
#    SARSA, Q-обучение и DQN (два курьера) научили их расходиться: курьер 2 - 100% без ботов и 97-98% при
#    p = 0.02, курьер 1 - 208-209 шагов. С тремя курьерами табличные методы убрали и лимиты курьера 3.
# 4. **Неудачи нейросетей.** VPG для двух курьеров при выборе самого вероятного действия ведёт себя как
#    начальная стратегия (блокировка осталась; при обучении её разрушала псевдослучайность выбора). DQN для трёх
#    курьеров выучил остановку курьера 1 в клетке (38, 100): стоя, он видит одно и то же и стоит до лимита
#    (0-10% доставок). Лучше всего здесь сработали табличные SARSA и Q-обучение.
# 5. **Число курьеров.** Стратегия курьера 1 мало зависит от числа курьеров: у табличных методов и VPG решения
#    совпадают в 98-100% состояний, меняется поведение у перекрёстка встречи. У DQN совпадение 83% и 31%.
# 6. **Кривые обучения.** Все алгоритмы учатся на одних и тех же 10 000 поездках (один сид), поэтому общие
#    колебания кривых - это колебания трафика. В начале доля доставок ниже начальной стратегии: псевдослучайные
#    действия (epsilon = 0.1) приводят к авариям, а DQN сначала неточно копирует начальную стратегию (один
#    курьер: 32% за первые 1000 поездок). По мере убывания epsilon кривые растут. У курьера 1 кривые SARSA,
#    Q-обучения и VPG выходят на уровень начальной стратегии (67-71% за последние 1000 поездок против 70-71%),
#    но не выше. У курьера 2 (2 и 3 курьера) - заметно выше: 75-78% -> 89-91% (DQN - 85-87%) против 69% у
#    начальной; это обучение разъезжаться на перекрёстке, причём у всех четырёх алгоритмов, включая VPG
#    (при обучении он выбирает действие по вероятностям). DQN учится медленнее и неустойчивее всех.
# 7. **Где случаются аварии.** Почти все аварии одного курьера - в первые 35 шагов, рядом с источником ботов
#    T1, который стоит у самого старта; на остальном маршруте их единицы. Взаимные блокировки нескольких
#    курьеров видны на картах как скопление лимитов у центрального перекрёстка: при начальной стратегии два
#    курьера проводят там в среднем 146 шагов за поездку, при SARSA, Q-обучении и DQN - 16-18.
# 8. **Допущения среды:** поездка начинается с пустой карты; бот, выпущенный в занятую клетку источника, сразу
#    попадает в аварию (как в задании 1); на первом ходу бот не делает 10%-ную остановку перед перекрёстком.
