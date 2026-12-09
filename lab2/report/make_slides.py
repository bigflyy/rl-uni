"""Презентация по лабораторной работе 2 (python-pptx) из рисунков results/*.png и таблиц results/*.csv.

Оформление как в презентации лабораторной 1: слайд 16,67 x 9,375 дюйма, Arial, чёрный текст на белом,
заголовок 36 pt жирным без линии, короткие предложения по 20-21 pt, крупный рисунок слева и текст справа,
простые таблицы с серой шапкой и серыми полосами, номер слайда внизу справа.
Короткая версия (18 слайдов) для быстрого доклада: каждый термин объяснён простыми словами при первом
упоминании; дополнительные таблицы и анимации - в отчёте и ноутбуке.
Прежние варианты: old_style_blue/ (синий, 21 слайд), old_lab1style_27/ (27 слайдов, с правками автора).

Запуск: python make_slides.py [путь.pptx] -> slides.pptx (нужны pandas, pillow, python-pptx; например из lab3/.venv)
"""
import io
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

import all_strategies_gif   # общая анимация 5 стратегий, лежит рядом с этим скриптом

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"
FONT = "Arial"
BLACK = RGBColor(0, 0, 0)
HEADER_FILL, STRIPE_FILL, WHITE = RGBColor(0xE8, 0xE8, 0xE8), RGBColor(0xF5, 0xF5, 0xF5), RGBColor(0xFF, 0xFF, 0xFF)
NO_STYLE_NO_GRID = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"   # встроенный стиль таблицы PowerPoint без рамок

presentation = Presentation()
presentation.slide_width, presentation.slide_height = Inches(16.667), Inches(9.375)   # размер слайда лабораторной 1
BLANK = presentation.slide_layouts[6]


class Bold(str):
    """Строка текста, которая выводится жирным; size - свой размер шрифта (по умолчанию на 2 pt крупнее)."""

    def __new__(cls, text, size=None):
        line = super().__new__(cls, text)
        line.size = size
        return line


def style_run(run, size, bold=False):
    run.font.name, run.font.size, run.font.bold = FONT, Pt(size), bold
    run.font.color.rgb = BLACK


def add_text(slide, left, top, width, height, lines, size=21, gap=16, align=None):
    """Текстовый блок: каждая строка - отдельный абзац с отступом gap pt после него, как в лабораторной 1."""
    frame = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height)).text_frame
    frame.word_wrap = True
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(gap)
        if align:
            paragraph.alignment = align
        run = paragraph.add_run()
        run.text = str(line)
        if isinstance(line, Bold):
            style_run(run, line.size or size + 2, bold=True)
        else:
            style_run(run, size)
    return frame


def new_slide(title):
    """Слайд с заголовком 36 pt жирным слева сверху и номером слайда внизу справа."""
    slide = presentation.slides.add_slide(BLANK)
    frame = add_text(slide, 0.75, 0.49, 15.1, 0.94, [title], size=36, gap=0)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.paragraphs[0].runs[0].font.bold = True
    number = len(presentation.slides)
    add_text(slide, 15.2, 8.79, 0.8, 0.31, [str(number)], size=13.5, gap=0, align=PP_ALIGN.RIGHT)
    return slide


def picture(name, max_pixels=2000):
    image = Image.open(RESULTS / name).convert("RGB")
    image.thumbnail((max_pixels, max_pixels))
    return image


def add_image(slide, image, left, top, width=None, height=None):
    """Вставляет картинку PIL как PNG; left=None - по центру слайда."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    buffer.seek(0)
    sizes = {key: Inches(value) for key, value in (("width", width), ("height", height)) if value}
    shape = slide.shapes.add_picture(buffer, Inches(left or 0), Inches(top), **sizes)
    if left is None:
        shape.left = Emu(int((presentation.slide_width - shape.width) / 2))
    return shape


def add_gif(slide, path, left, top, width):
    """Анимированный GIF как есть (PowerPoint проигрывает его при показе)."""
    return slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))


def gif_frame(name, step, box):
    """Один кадр GIF (номер кадра = шаг поездки), вырезанный по box и увеличенный без сглаживания."""
    gif = Image.open(RESULTS / name)
    gif.seek(min(step, gif.n_frames - 1))
    frame = gif.convert("RGB").crop(box)
    return frame.resize((frame.width * 3, frame.height * 3), Image.NEAREST)


def fill(cell, color):
    cell.fill.solid()
    cell.fill.fore_color.rgb = color


def add_table(slide, header, rows, left, top, width, widths=None, size=18, row_height=0.5, text_columns=(0,)):
    """Таблица как в лабораторной 1: без рамок, шапка жирным на сером, строки через одну на светло-сером.

    Столбцы из text_columns выровнены влево, остальные (числа) - вправо.
    """
    shape = slide.shapes.add_table(len(rows) + 1, len(header), Inches(left), Inches(top), Inches(width),
                                   Inches(row_height * (len(rows) + 1)))
    shape._element.graphic.graphicData.tbl.tblPr.find(qn("a:tableStyleId")).text = NO_STYLE_NO_GRID
    table = shape.table
    if widths:
        for column, column_width in enumerate(widths):
            table.columns[column].width = Inches(column_width)
    for i, values in enumerate([header, *rows]):
        table.rows[i].height = Inches(row_height)
        for j, value in enumerate(values):
            cell = table.cell(i, j)
            fill(cell, HEADER_FILL if i == 0 else (STRIPE_FILL if i % 2 == 0 else WHITE))
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.12)
            paragraph = cell.text_frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.LEFT if j in text_columns else PP_ALIGN.RIGHT
            run = paragraph.add_run()
            run.text = str(value)
            style_run(run, size, bold=i == 0)
    return table


METHODS = ("sarsa", "q", "dqn", "vpg")
STRATEGIES = ("initial", *METHODS)
NAMES = {"initial": "Начальная", "sarsa": "SARSA", "q": "Q-обучение", "dqn": "DQN", "vpg": "VPG"}
RIGHT = 20   # размер текста в колонке справа от рисунка

summary = pd.read_csv(RESULTS / "summary.csv")

# 1. Титульный слайд (как в лабораторной 1: крупное название, без номера; подпись - правка автора)
slide = presentation.slides.add_slide(BLANK)
frame = add_text(slide, 0.88, 2.2, 14.9, 2.2,
                 [Bold("Управление оптимизацией стратегии агента в среде с неопределённостью", size=45)], gap=0)
frame.vertical_anchor = MSO_ANCHOR.MIDDLE
add_text(slide, 0.88, 4.9, 14.9, 2.5, [
    "Лабораторная работа 2: CityTrip - курьеры в городе с псевдослучайным трафиком",
    "SARSA, Q-обучение, DQN, VPG",
    "Сальников Никита, группа 932301"])

# 2. Задача и что считается успехом
slide = new_slide("Задача")
add_text(slide, 0.89, 2.0, 14.9, 6.6, [
    Bold("Курьеры везут груз по городу, где псевдослучайно ездят боты.", size=24),
    "Успех курьера - он доехал до своего пункта. Авария или конец лимита шагов - неуспех.",
    "При 2-3 курьерах успех считается для каждого курьера отдельно.",
    "Начальная стратегия задана вручную; её улучшают SARSA, Q-обучение, DQN и VPG.",
    "Вопрос 1: как доля доставок и число шагов зависят от трафика и от стратегии.",
    "Вопрос 2: как меняются стратегии при 1, 2 и 3 курьерах."], gap=26)

# 3. Карта и почему такие маршруты
slide = new_slide("Карта и маршруты")
add_image(slide, picture("map.png", 1400), 0.9, 1.6, height=7.0)
add_text(slide, 8.6, 1.9, 7.2, 6.6, [
    Bold("Центр Павлодара из OpenStreetMap, сетка 160 x 160 клеток."),
    "С - старт, П - пункт доставки, Т - источник ботов.",
    "Курьер 1 едет по маршруту задания 1.",
    "Маршруты курьеров 2 и 3 подобраны так, чтобы все трое встречались на центральном перекрёстке "
    "около 100-го шага.",
    "Иначе курьеры не встречаются, и сравнивать 1, 2 и 3 курьеров было бы не на чем."], gap=24)

# 4. Как устроена среда
slide = new_slide("Как устроена среда")
add_text(slide, 0.89, 1.9, 14.9, 6.8, [
    "За шаг каждый курьер выбирает ход: вверх, вниз, влево, вправо или стоять. Затем ходят боты.",
    "Каждый из 6 источников выпускает бота с вероятностью p за шаг; бот ездит 15-150 шагов и исчезает.",
    "Бот у перекрёстка: в 10% случаев останавливается и едет назад, в 90% проезжает в любой другой выход "
    "с равной вероятностью.",
    Bold("Авария: два участника в одной клетке или поменялись клетками. Оба убираются с карты."),
    "Лимит поездки - 3 длины кратчайшего пути; не успел - неуспех."], gap=28)

# 5. Что знает курьер и награды
slide = new_slide("Что знает курьер и за что получает награду")
add_text(slide, 0.89, 1.8, 14.9, 7.0, [
    "Знает свою клетку и видит дорогу на 2 клетки вокруг (считая по дороге: сквозь стены не видно).",
    "Флаг опасности - для каждого из 5 ходов: есть ли машина в клетке, куда курьер попадёт этим ходом, "
    "или в соседней с ней (оттуда машина может въехать туда же).",
    "Память: сколько шагов подряд он не приблизился к цели (0, 1, 2, 3 и больше).",
    Bold("Награда: доставка +500, авария -200, каждый шаг -1."),
    "gamma = 0,999 - насколько важна будущая награда: награда через 200 шагов ценится на 82%.",
    "Подсказка на шаге: 0,999 x Phi(после хода) - Phi(до хода); Phi(d) - ожидаемая выгода поездки, "
    "если до цели d шагов, а риск аварии за шаг r = 1 - 0,71^(1/201) = 0,17%:",
    "Phi(1) = r x (-200) + (1 - r) x 500;   Phi(d) = r x (-200) + (1 - r) x (-1 + 0,999 x Phi(d - 1)).",
    "В 30 шагах от цели курьер получает: шаг к цели +1,06, от цели -3,90, стоять -1,42, авария -623,79."], gap=24)

# 6. Начальная стратегия и тёплый старт
slide = new_slide("Начальная стратегия - с неё начинают все алгоритмы")
add_text(slide, 0.89, 1.65, 14.9, 1.6, [
    "'Нетерпеливый кратчайший' (задание 1): едет в свободную соседнюю клетку, ближайшую к цели, с штрафом "
    "за видимые машины рядом с ней; стоит, только если ехать некуда."], gap=0)
add_text(slide, 0.89, 3.0, 14.9, 0.6, [Bold("Все 4 алгоритма начинают как её копия. Пример стартовых оценок ходов (в 30 шагах от цели):", size=21)])
add_table(slide, ["ход", "к цели", "от цели", "к цели, но рядом машина", "стоять"],
          [["стартовая оценка", "0", "-5,0", "-14,8", "-31,8"]], 1.3, 3.75, 14.0, widths=(3.2, 2.2, 2.2, 4.2, 2.2))
add_text(slide, 0.89, 5.0, 14.9, 3.7, [
    "SARSA и Q-обучение: так заполняется таблица - лучший ход совпадает с ходом начальной стратегии. "
    "DQN: сеть сначала учится выдавать эти оценки. VPG: сеть учится выбирать тот же ход.",
    "Проверка копий до обучения (500 поездок, p = 0,02): начальная 74,0%, копии 73,0-73,8%. "
    "Значит, всё, что меняется дальше, - результат обучения.",
    "Без этого курьер начинал бы с псевдослучайных ходов и почти никогда не доезжал бы за 200 шагов: "
    "учиться было бы не на чем."], gap=20)

# 7. Четыре алгоритма простыми словами
slide = new_slide("Четыре алгоритма")
add_table(slide, ["Алгоритм", "Что запоминает", "Как учится"], [
    ["SARSA", "таблицу: для каждой ситуации (клетка, флаги опасности, память) - оценку каждого из 5 ходов",
     "сдвигает оценку хода к 'награда + оценка следующего хода, который курьер действительно сделал'"],
    ["Q-обучение", "ту же таблицу", "то же, но к 'награда + оценка лучшего следующего хода'"],
    ["DQN", "нейросеть вместо таблицы: по описанию ситуации (флаги, окно 5 x 5 клеток вокруг, координаты) "
     "выдаёт оценки 5 ходов", "как Q-обучение, на псевдослучайных пачках из 50 000 последних шагов"],
    ["VPG", "нейросеть: по тому же описанию ситуации, что у DQN, выдаёт вероятности 5 ходов",
     "после поездки повышает вероятность ходов, после которых вышло лучше ожидаемого"],
], 0.89, 1.65, 14.9, widths=(2.3, 6.3, 6.3), size=17, row_height=0.9, text_columns=(0, 1, 2))
add_text(slide, 0.89, 6.45, 14.9, 2.3, [
    "alpha - скорость обучения: на какую долю оценка сдвигается за раз (0,1 -> 0,01). "
    "epsilon - доля псевдослучайных ходов для исследования (0,1 -> 0,01).",
    "12 обучений: 4 алгоритма x 1, 2, 3 курьера, по 10 000 поездок; p каждой поездки - "
    "псевдослучайно 0,005, 0,02 или 0,05."], size=19, gap=14)

# 7a. Что видят нейросети
slide = new_slide("Что видят нейросети (DQN и VPG)")
add_text(slide, 0.89, 1.6, 14.9, 0.9, [
    "Только то, что разрешает задание: свою клетку и дорогу на 2 клетки вокруг. На входе - 74 числа:"], size=21)
add_table(slide, ["чисел", "что это"], [
    ["20", "для каждого из 5 ходов: можно ли (не стена), приближает ли к цели или отдаляет, флаг опасности, "
           "есть ли машина в той клетке"],
    ["50", "окно 5 x 5 клеток вокруг курьера: какие клетки - видимая дорога (25) и в каких машины (25)"],
    ["4", "строка и столбец курьера на карте, расстояние до цели по дорогам, память"],
], 0.89, 2.65, 14.9, widths=(1.6, 13.3), size=19, row_height=0.85, text_columns=(1,))
add_text(slide, 0.89, 6.4, 14.9, 2.2, [
    "Всю карту с машинами сеть не видит.",
    Bold("DQN выдаёт по этим числам оценки 5 ходов, VPG - вероятности 5 ходов.", size=21)], gap=14)

# 8. Кривые обучения (подписи - с правкой автора)
slide = new_slide("Кривые обучения: 12 обучений")
add_image(slide, picture("learning.png"), 0.75, 1.5, height=7.35)
add_text(slide, 9.1, 1.7, 6.8, 7.0, [
    "Доля доставок во время обучения, среднее по 500 поездкам; пунктир - начальная стратегия.",
    "Курьер 1 доходит до уровня начальной к 9000-й поездке - когда псевдослучайных ходов становится меньше всего; "
    "лучше начальной не стал.",
    Bold("Курьер 2 при нескольких курьерах поднимается до 89-91% против 69%: учится разъезжаться на перекрёстке."),
    "DQN учится медленнее и неровнее всех."], size=RIGHT, gap=20)

# 9-11. Доставки и шаги в зависимости от трафика
slide = new_slide("Один курьер: обучение не помогло")
add_image(slide, picture("traffic_n1.png"), None, 1.55, width=15.1)
add_text(slide, 0.89, 6.1, 14.9, 2.6, [
    "Точка - среднее по 5 наборам из 100 проверочных поездок, отрезок - разброс между наборами.",
    "Трафик снижает доставки: 100 -> 95 / 74 / 43% при p = 0,005 / 0,02 / 0,05; почти все неудачи - аварии, "
    "шагов почти не прибавляется (201 -> 204-209).",
    Bold("Обученные - 69-73% против 74% при p = 0,02: на дороге в одну клетку встречного бота не объехать.", size=21)],
    gap=12)

slide = new_slide("Два курьера: обучение убирает блокировку")
add_image(slide, picture("traffic_n2.png"), 0.6, 1.6, width=10.2)
add_text(slide, 11.1, 1.7, 4.9, 7.1, [
    Bold("Начальная: курьеры 1 и 2 встречаются на перекрёстке и отступают друг от друга до лимита; "
         "курьер 2 без ботов - 0%."),
    "С ботами курьер 2 доставляет чаще (0 -> 41 -> 83%): бот сбивает их одинаковые отступления.",
    "SARSA, Q-обучение и DQN научили разъезжаться: курьер 2 - 100% без ботов, 97-98% при p = 0,02.",
    "VPG - нет: его самый вероятный ход остался как у начальной."], size=RIGHT, gap=16)

slide = new_slide("Три курьера: то же, кроме DQN")
add_image(slide, picture("traffic_n3.png"), 0.75, 1.5, height=7.3)
add_text(slide, 9.4, 1.8, 6.5, 7.0, [
    "SARSA, Q-обучение и DQN убрали и лимиты курьера 3: 93% -> 99-100% при p = 0,02.",
    "VPG теперь разъезжается, но медленнее: курьер 1 - 252 шага против 218-221.",
    Bold("DQN: курьер 1 почти не доставляет (7% при p = 0,02) - слайд 17.")], size=RIGHT, gap=20)

# 12. Перекрёсток крупно и медленно
slide = new_slide("Перекрёсток: начальная стратегия и Q-обучение")
add_gif(slide, RESULTS / "junction_slow_3couriers_p0.gif", 0.75, 1.55, width=11.0)
# Имя файла под анимацией: в PDF и в программах, где GIF не проигрывается, его можно открыть отдельно
add_text(slide, 0.75, 7.5, 11.0, 0.5,
         ["Файл анимации: junction_slow_3couriers_p0.gif"],
         size=16, gap=0)
add_text(slide, 12.1, 1.7, 3.9, 7.1, [
    "Три курьера без ботов, шаги 85-145, замедленно.",
    Bold("Начальная: курьеры 1 (красный) и 2 (зелёный) снова и снова съезжаются и отступают."),
    "Q-обучение: курьер 2 уступает, курьер 1 проезжает.",
    "При p = 0,02 два курьера проводят у перекрёстка 146 шагов за поездку, после обучения - 16-18."],
    size=19, gap=16)

# 12a. Все 5 стратегий в одной анимации (собирается из готовых GIF, см. all_strategies_gif.py)
slide = new_slide("Все 5 стратегий: три курьера без ботов")
add_gif(slide, all_strategies_gif.build(RESULTS), 0.75, 1.5, width=9.0)
add_text(slide, 0.75, 8.25, 9.0, 0.45, ["Файл анимации: all_strategies_3couriers_p0.gif"], size=16, gap=0)
add_text(slide, 10.15, 1.7, 5.9, 6.6, [
    "Одна и та же поездка: три курьера без ботов, все 5 стратегий шаг в шаг.",
    Bold("Начальная: курьеры 1 и 2 съезжаются и отступают у перекрёстка; курьер 2 упирается в лимит "
         "на 432-м шаге, курьер 1 доставляет только на 537-м."),
    "SARSA, Q-обучение и VPG: все трое доставляют, курьер 1 - за 205-211 шагов.",
    "DQN: курьер 1 встаёт и стоит до лимита (603 шага), курьеры 2 и 3 доставляют."],
    size=19, gap=16)

# 13. Где аварии (карта двух курьеров)
ROUTE_LINES = [
    Bold("Аварии курьера 1 - почти все у старта: рядом источник ботов T1."),
    "Начальная и VPG: лимиты курьера 2 у перекрёстка и сразу за ним - время ушло на отступления.",
    "SARSA, Q-обучение, DQN: лимитов у перекрёстка нет.",
    "Аварии курьера 2 - к северу от источника T4."]
slide = new_slide("Два курьера: где аварии и лимиты")
add_image(slide, picture("routes_n2.png"), 0.6, 1.5, width=11.4)
add_text(slide, 0.75, 7.85, 11.4, 0.8, [
    "100 поездок на стратегию, p = 0,02. Цвет - шагов в клетке, крестик - авария, кружок - лимит."], size=16)
add_text(slide, 12.25, 1.7, 3.8, 7.0, ROUTE_LINES, size=RIGHT, gap=16)

# 14. Курьер 1 один и вместе с другими
agreement = pd.read_csv(RESULTS / "agreement.csv", index_col=0)
courier1 = summary[(summary.courier == 1) & (summary.p == 0.02)].set_index(["strategy", "n_couriers"])
rows = [[NAMES[s]] + [f"{100 * courier1.success[s, n]:.0f}%" for n in (1, 2, 3)]
        + ([f"{100 * agreement.loc[label, s]:.0f}%" for label in agreement.index] if s in agreement.columns
           else ["-", "-"]) for s in STRATEGIES]
slide = new_slide("Меняется ли стратегия курьера 1 с числом курьеров")
add_text(slide, 0.89, 1.55, 14.9, 1.0, [
    "Доставки курьера 1 при p = 0,02. Совпадение - в скольких из 3000 одинаковых ситуаций курьер 1, обученный "
    "один, и курьер 1, обученный вместе с другими, выбирают один и тот же ход."], size=19)
add_table(slide, ["стратегия", "доставки: один", "вдвоём", "втроём", "совпадение: один и вдвоём",
                  "один и втроём"], rows, 0.89, 2.75, 14.9, widths=(2.5, 2.4, 1.6, 1.6, 3.8, 3.0), size=17)
add_text(slide, 0.89, 6.45, 14.9, 2.2, [
    Bold("SARSA, Q-обучение, VPG: 98-100% - стратегия почти не меняется, меняется только поведение "
         "на перекрёстке встречи.", size=21),
    "DQN: 83% и 31% - каждое обучение сети даёт заметно другую стратегию."], gap=14)

# 15. Неудачи нейросетей
DQN_STUCK_STEP = 300
DQN_CROP = (195, 60, 375, 195)  # пиксели кадра: перекрёсток (41, 73) и клетка (38, 100)
slide = new_slide("Где нейросети не справились")
add_image(slide, gif_frame("gif_3couriers_dqn_p0.gif", DQN_STUCK_STEP, DQN_CROP), 0.75, 1.7, width=6.4)
add_text(slide, 0.75, 6.6, 6.4, 0.8, [f"DQN, без ботов, шаг {DQN_STUCK_STEP}: курьер 1 (красный) стоит."], size=17)
add_text(slide, 7.7, 1.7, 8.2, 7.1, [
    Bold("DQN, три курьера: курьер 1 встаёт в клетке (38, 100) и стоит до лимита даже на пустой карте."),
    "Сеть оценила 'стоять' там выше всех ходов; стоя, курьер видит то же самое и снова выбирает 'стоять'.",
    "При обучении его выталкивали псевдослучайные ходы, поэтому на кривой обучения ошибка не видна (65%).",
    "VPG, два курьера: самый вероятный ход остался как у начальной, и блокировка не ушла; при обучении её "
    "ломал псевдослучайный выбор хода."], size=RIGHT, gap=18)

# 16. Выводы
slide = new_slide("Выводы")
add_text(slide, 0.89, 1.9, 14.9, 6.8, [
    "Трафик - главный фактор: один курьер доставляет 100 / 95 / 74 / 43% при p = 0 / 0,005 / 0,02 / 0,05; "
    "неудачи - это аварии.",
    "Одному курьеру обучение не помогло: начальная стратегия уже близка к лучшей при обзоре в 2 клетки.",
    Bold("Нескольким курьерам помогло: они научились разъезжаться на перекрёстке (курьер 2 без ботов "
         "0% -> 100%, у перекрёстка 146 -> 16-18 шагов)."),
    "Стратегия курьера 1 почти не зависит от числа курьеров: меняется только поведение на перекрёстке встречи.",
    "Лучше всего сработали SARSA и Q-обучение; у DQN и VPG есть ошибки, которых нет у таблиц."], gap=26)

# Путь можно передать аргументом (например, если slides.pptx открыт в PowerPoint)
output = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "slides.pptx"
presentation.save(output)
print(f"{output.name}:", round(output.stat().st_size / 1e6, 1), "МБ,", len(presentation.slides), "слайдов")
