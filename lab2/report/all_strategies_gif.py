"""Общие анимации для презентации: несколько готовых GIF рядом, кадры идут шаг в шаг.

1) Все 5 стратегий, три курьера без ботов (сетка 3 + 2) -> results/all_strategies_3couriers_p0.gif
2) Начальная стратегия и Q-обучение, три курьера среди ботов, p = 0.02 (два рядом)
   -> results/initial_vs_q_3couriers_p002.gif
Собираются из анимаций results/gif_3couriers_<стратегия>_<p>.gif (их пишет ноутбук): кадр t общей анимации -
кадры t всех панелей; стратегия, чья поездка уже закончилась, показывает свой последний кадр.
Запуск: python all_strategies_gif.py (обе анимации; их же вызывает make_slides.py)
"""
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

RESULTS = Path(__file__).parent.parent / "results"
NAMES = {"initial": "Начальная", "sarsa": "SARSA", "q": "Q-обучение", "dqn": "DQN", "vpg": "VPG"}
NAME_HEIGHT = 44                                       # полоса с крупным названием стратегии над панелью
NAME_FONT = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), 32)   # шрифт с кириллицей
FRAME_MS = 60                                          # как у исходных анимаций
GAP = 24                                               # белый промежуток между панелями, чтобы карты не сливались


def build_grid(strategies, scenario, output_name, columns, results=RESULTS):
    """Панели gif_3couriers_<стратегия>_<scenario>.gif по columns в ряд; возвращает путь к общей анимации."""
    gifs = [Image.open(results / f"gif_3couriers_{strategy}_{scenario}.gif") for strategy in strategies]
    width, gif_height = gifs[0].size
    height = NAME_HEIGHT + gif_height                  # клетка: название, под ним кадр исходной анимации
    rows = -(-len(gifs) // columns)
    n_frames = max(gif.n_frames for gif in gifs)
    # Фон с названиями рисуется один раз, кадры вставляются в него; лишние клетки сетки остаются пустыми
    background = Image.new("RGB", (columns * width + (columns - 1) * GAP, rows * height + (rows - 1) * GAP), "white")
    draw = ImageDraw.Draw(background)
    for index, strategy in enumerate(strategies):
        draw.text(((index % columns) * (width + GAP) + 4, (index // columns) * (height + GAP) + 4), NAMES[strategy],
                  fill="black", font=NAME_FONT)
    palette = None
    frames = []
    for step in range(n_frames):
        canvas = background.copy()
        for index, gif in enumerate(gifs):
            gif.seek(min(step, gif.n_frames - 1))
            canvas.paste(gif.convert("RGB"),
                         ((index % columns) * (width + GAP), (index // columns) * (height + GAP) + NAME_HEIGHT))
        # Одна палитра на все кадры (из первого кадра), без сглаживания: цвета карты и курьеров не плывут
        if palette is None:
            palette = canvas.quantize(colors=64, dither=Image.Dither.NONE)
        frames.append(canvas.quantize(palette=palette, dither=Image.Dither.NONE))
    output = results / output_name
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0, optimize=False)
    return output


def build(results=RESULTS):
    """Все 5 стратегий, три курьера без ботов, сетка 3 + 2."""
    return build_grid(("initial", "sarsa", "q", "dqn", "vpg"), "p0", "all_strategies_3couriers_p0.gif", 3, results)


def build_bots(results=RESULTS):
    """Начальная стратегия и Q-обучение рядом, три курьера среди ботов (p = 0.02)."""
    return build_grid(("initial", "q"), "p002", "initial_vs_q_3couriers_p002.gif", 2, results)


if __name__ == "__main__":
    for path in (build(), build_bots()):
        print(path.name, round(path.stat().st_size / 1e6, 1), "МБ")
