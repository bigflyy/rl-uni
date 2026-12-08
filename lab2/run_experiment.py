"""Запуск долгих шагов вне ноутбука (тот же код из citytrip.py).

python run_experiment.py train <sarsa|q|dqn|vpg> <1|2|3>   - обучить и сохранить агентов
python run_experiment.py evaluate <strategy> <1|2|3>      - проверить стратегию, записать CSV
"""
import sys
import time

import pandas as pd

import citytrip as C

command, strategy, n_couriers = sys.argv[1], sys.argv[2], int(sys.argv[3])
city = C.CityMap(C.DATA_DIR / "citymap.txt")
started = time.time()
if command == "train":
    history = C.train_and_save(city, strategy, n_couriers)
    pd.DataFrame(history).to_csv(C.RESULTS_DIR / f"history_{strategy}_n{n_couriers}.csv", index=False)
else:
    rows = C.evaluate(city, strategy, n_couriers)
    (C.RESULTS_DIR / "evaluation").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "evaluation" / f"{strategy}_n{n_couriers}.csv", index=False)
print(command, strategy, n_couriers, "done in", round(time.time() - started), "s")
