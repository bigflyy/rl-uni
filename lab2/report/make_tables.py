"""Таблицы для отчёта из results/summary.csv и results/agreement.csv (их пишет ноутбук).

Запуск после выполнения ноутбука: python make_tables.py -> tables.tex и tables_courier.tex
(подключаются в report.tex через \\input).
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"
ORDER = ("initial", "sarsa", "q", "dqn", "vpg")
NAMES = {"initial": "Начальная", "sarsa": "SARSA", "q": "Q-обучение", "dqn": "DQN", "vpg": "VPG"}
P_VALUES = (0, 0.005, 0.02, 0.05)


def number(value, digits=1):
    """Число с запятой; прочерк, если доставок не было (шаги не определены)."""
    return "--" if pd.isna(value) else f"{value:.{digits}f}".replace(".", ",")


def success_steps_rows(summary, n_couriers, courier):
    """Строки таблицы: стратегия | доля доставок, % при 4 значениях p | шаги при 4 значениях p."""
    rows = []
    for strategy in ORDER:
        data = summary[(summary.n_couriers == n_couriers) & (summary.courier == courier)
                       & (summary.strategy == strategy)].set_index("p")
        success = [number(100 * data.success[p]) for p in P_VALUES]
        steps = [number(data.steps[p], 0) for p in P_VALUES]
        rows.append(" & ".join([NAMES[strategy], *success, *steps]) + r" \\")
    return rows


summary = pd.read_csv(RESULTS / "summary.csv")
agreement = pd.read_csv(RESULTS / "agreement.csv", index_col=0)
p_header = " & ".join(number(p, 3) for p in P_VALUES)
lines = [r"% Создано make_tables.py, не править вручную"]

# Таблица 1: доставка и шаги для каждого числа курьеров и каждого курьера
lines += [r"\begin{table}[H]", r"\centering", r"\small",
          r"\caption{Доля доставок (\%) и среднее число шагов успешной доставки в зависимости от $p$}",
          r"\label{tab:main}",
          r"\begin{tabular}{l rrrr rrrr}", r"\toprule",
          r" & \multicolumn{4}{c}{доля доставок, \%} & \multicolumn{4}{c}{шагов до доставки} \\",
          r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
          rf"$p$ & {p_header} & {p_header} \\", r"\midrule"]
for n in (1, 2, 3):
    for courier in range(1, n + 1):
        lines.append(rf"\multicolumn{{9}}{{l}}{{\textit{{Курьеров: {n}, курьер {courier}}}}} \\")
        lines += success_steps_rows(summary, n, courier)
    if n < 3:
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(HERE / "tables.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
lines = [r"% Создано make_tables.py, не править вручную"]

# Таблица 2: курьер 1 при p = 0.02 один и вместе с другими
lines += [r"\begin{table}[H]", r"\centering", r"\small",
          r"\caption{Курьер 1 при $p=0{,}02$: один, с одним и с двумя другими курьерами}", r"\label{tab:courier1}",
          r"\begin{tabular}{l rrr rrr rrr}", r"\toprule",
          r" & \multicolumn{3}{c}{доля доставок, \%} & \multicolumn{3}{c}{шагов до доставки}"
          r" & \multicolumn{3}{c}{шагов ожидания} \\",
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
          r"курьеров & 1 & 2 & 3 & 1 & 2 & 3 & 1 & 2 & 3 \\", r"\midrule"]
courier1 = summary[(summary.courier == 1) & (summary.p == 0.02)].set_index(["strategy", "n_couriers"])
for strategy in ORDER:
    cells = ([number(100 * courier1.success[strategy, n]) for n in (1, 2, 3)]
             + [number(courier1.steps[strategy, n], 0) for n in (1, 2, 3)]
             + [number(courier1.waits[strategy, n], 2) for n in (1, 2, 3)])
    lines.append(" & ".join([NAMES[strategy], *cells]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

# Таблица 3: совпадение действий курьера 1 "один" и "вместе с другими"
methods = [m for m in ORDER if m in agreement.columns]
lines += [r"\begin{table}[H]", r"\centering", r"\small",
          r"\caption{Доля состояний курьера 1 (\%), в которых стратегия, обученная для одного курьера, и стратегия,"
          r" обученная вместе с другими, выбирают одно и то же действие ($p=0{,}02$, 3000 состояний)}",
          r"\label{tab:agreement}",
          r"\begin{tabular}{l" + "r" * len(methods) + "}", r"\toprule",
          " & ".join(["", *(NAMES[m] for m in methods)]) + r" \\", r"\midrule"]
for label, row in agreement.iterrows():
    lines.append(" & ".join([label, *(number(100 * row[m]) for m in methods)]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

(HERE / "tables_courier.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# Таблица 4: доля доставок во время обучения (первые и последние 1000 поездок) и уровень начальной стратегии
learning = pd.read_csv(RESULTS / "learning.csv")
names_to_keys = {name: key for key, name in NAMES.items()}
learning["strategy"] = learning["стратегия"].map(names_to_keys)
initial_mix = (summary[(summary.strategy == "initial") & summary.p.isin((0.005, 0.02, 0.05))]
               .groupby(["n_couriers", "courier"]).success.mean())
methods = ORDER[1:]
lines = [r"% Создано make_tables.py, не править вручную",
         r"\begin{table}[H]", r"\centering", r"\small",
         r"\caption{Доля доставок во время обучения, \%: первые $\to$ последние 1000 поездок; для сравнения -"
         r" начальная стратегия без исследования при тех же $p$}", r"\label{tab:learning}",
         r"\begin{tabular}{c c r" + "c" * len(methods) + "}", r"\toprule",
         " & ".join(["курьеров", "курьер", "начальная", *(NAMES[m] for m in methods)]) + r" \\", r"\midrule"]
for (n, courier), group in learning.groupby(["курьеров", "курьер"]):
    by_method = group.set_index("strategy")
    cells = [f"{number(100 * by_method.loc[m, 'первые 1000 поездок'], 0)} $\\to$ "
             f"{number(100 * by_method.loc[m, 'последние 1000 поездок'], 0)}" for m in methods]
    lines.append(" & ".join([str(n), str(courier), number(100 * initial_mix[n, courier], 0), *cells]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(HERE / "tables_learning.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("tables.tex, tables_courier.tex, tables_learning.tex записаны")

# Кадры анимаций трёх курьеров без ботов на шаге 160 - для рисунка в отчёте (GIF в PDF не вставить)
from PIL import Image

STILL_STEP = 160
for strategy in ORDER:
    gif = Image.open(RESULTS / f"gif_3couriers_{strategy}_p0.gif")
    gif.seek(min(STILL_STEP, gif.n_frames - 1))   # кадр номер t - состояние после t шагов
    gif.convert("RGB").save(RESULTS / f"gif_3couriers_{strategy}_p0_step{STILL_STEP}.png")
print(f"кадры шага {STILL_STEP} записаны")
