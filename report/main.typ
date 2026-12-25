#import "@preview/lilaq:0.7.0" as lq

#set document(title: "Прогноз напряжения в цепи Чуа")
#set page(paper: "a4", margin: (x: 26mm, y: 23mm))
#set text(lang: "ru", font: "Libertinus Serif", size: 12pt)
#set par(leading: 0.64em, spacing: 0.85em)
#set heading(numbering: none)
#show heading.where(level: 1): set text(size: 22pt)
#show heading.where(level: 2): set text(size: 15pt)
#show math.equation.where(block: true): set text(size: 13pt)

= Прогноз напряжения в цепи Чуа

В хаотическом режиме напряжение на конденсаторе цепи Чуа несколько раз колеблется около одного уровня, затем переходит к другому. По истории измерений одного датчика требуется предсказать напряжение через заданный промежуток времени.

Для прогноза используем резервуарную нейронную сеть. Её внутренние связи определяют, как долго прошлые измерения влияют на текущее состояние. Проверим, помогает ли эволюционный подбор структуры и параметров сети уменьшить ошибку прогноза при наличии шума. Отдельно рассмотрим участки, где напряжение переходит с одного уровня на другой.

== Характеристика диода

Начнём с одного элемента цепи. Диод Чуа задаёт связь между напряжением и током. В безразмерных переменных его вольт-амперная характеристика имеет вид

$ g(x) = m_1 x + (m_0 - m_1)/2 (abs(x + 1) - abs(x - 1)). $

Здесь $x$ — напряжение на первом конденсаторе, $g(x)$ — ток через диод. Коэффициент $m_0 = -8/7$ задаёт наклон графика между $-1$ и $1$, а $m_1 = -5/7$ — наклон на обоих внешних участках.

#let data = csv("../results/diode.csv", row-type: dictionary)
#let xs = data.map(row => float(row.x))
#let ys = data.map(row => float(row.g))
#let i = xs.position(x => x == 1.5)
#let guide = (paint: gray, thickness: 0.5pt, dash: "dashed")

#align(center, lq.diagram(
  width: 88%, height: 6cm,
  xlabel: $x$, ylabel: $g(x)$,
  xlim: (-2, 2), ylim: (-2, 2),
  lq.plot((-1, -1), (-2, 2), stroke: guide, mark: none),
  lq.plot((1, 1), (-2, 2), stroke: guide, mark: none),
  lq.plot(xs, ys, stroke: 1.3pt + rgb("#135d65"), mark: none),
  lq.plot((xs.at(i),), (ys.at(i),),
    stroke: none, mark: "o", mark-size: 4pt, color: rgb("#be502c")),
))

Пунктирные линии отмечают точки смены наклона. Между ними разность модулей равна $2x$, поэтому формула упрощается до $g(x) = m_0 x$. Правее единицы разность постоянна и равна двум. Для отмеченной точки получаем

$ g(1.5) = m_0 + m_1 (1.5 - 1) = -8/7 - 5/14 = -1.5. $

При одинаковом увеличении напряжения ток на центральном участке меняется сильнее, чем на внешних. Именно смена наклона вносит нелинейность в уравнения цепи.

#pagebreak()
#include "chua.typ"

#pagebreak()
#include "method.typ"

#pagebreak()
#include "results.typ"
