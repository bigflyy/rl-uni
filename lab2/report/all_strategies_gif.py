"""Одна анимация со всеми 5 стратегиями: три курьера без ботов, кадры идут шаг в шаг (сетка 3 + 2).

Собирается из готовых анимаций results/gif_3couriers_<стратегия>_p0.gif (их пишет ноутбук): кадр t общей
анимации - кадры t всех пяти; стратегия, чья поездка уже закончилась, показывает свой последний кадр.
Запуск: python all_strategies_gif.py -> results/all_strategies_3couriers_p0.gif (его же вызывает make_slides.py)
"""
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

RESULTS = Path(__file__).parent.parent / "results"
STRATEGIES = ("initial", "sarsa", "q", "dqn", "vpg")   # порядок панелей: слева направо, сверху вниз
NAMES = {"initial": "Начальная", "sarsa": "SARSA", "q": "Q-обучение", "dqn": "DQN", "vpg": "VPG"}
NAME_HEIGHT = 44                                       # полоса с крупным названием стратегии над панелью
NAME_FONT = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), 32)   # шрифт с кириллицей
OUTPUT_NAME = "all_strategies_3couriers_p0.gif"
FRAME_MS = 60                                          # как у исходных анимаций
GAP = 24                                               # белый промежуток между панелями, чтобы карты не сливались


def build(results=RESULTS):
    """Собирает общую анимацию и возвращает путь к ней."""
    gifs = [Image.open(results / f"gif_3couriers_{strategy}_p0.gif") for strategy in STRATEGIES]
    width, gif_height = gifs[0].size
    height = NAME_HEIGHT + gif_height                  # клетка: название, под ним кадр исходной анимации
    n_frames = max(gif.n_frames for gif in gifs)
    # Фон с названиями рисуется один раз, кадры вставляются в него; шестая клетка остаётся пустой
    background = Image.new("RGB", (3 * width + 2 * GAP, 2 * height + GAP), "white")
    draw = ImageDraw.Draw(background)
    for index, strategy in enumerate(STRATEGIES):
        draw.text(((index % 3) * (width + GAP) + 4, (index // 3) * (height + GAP) + 4), NAMES[strategy],
                  fill="black", font=NAME_FONT)
    palette = None
    frames = []
    for step in range(n_frames):
        canvas = background.copy()
        for index, gif in enumerate(gifs):
            gif.seek(min(step, gif.n_frames - 1))
            canvas.paste(gif.convert("RGB"),
                         ((index % 3) * (width + GAP), (index // 3) * (height + GAP) + NAME_HEIGHT))
        # Одна палитра на все кадры (из первого кадра), без сглаживания: цвета карты и курьеров не плывут
        if palette is None:
            palette = canvas.quantize(colors=64, dither=Image.Dither.NONE)
        frames.append(canvas.quantize(palette=palette, dither=Image.Dither.NONE))
    output = results / OUTPUT_NAME
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0, optimize=False)
    return output


if __name__ == "__main__":
    path = build()
    print(path.name, round(path.stat().st_size / 1e6, 1), "МБ")
