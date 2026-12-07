# FI-M1C — подтверждение helix-сигнала на закрытом CF8

Дата фиксации: 2026-12-04, до чтения содержимого CF8.

## Цель

Независимо проверить, повторяется ли положительный FI-M1P development-сигнал на следующем временном fold FI-2010. CF7 test label-5 macro-F1 helix-vs-linear был первичным discovery-контрастом. CF8 test — свежий day-9 holdout для подтверждения; CF8 train включает предшествующие дни и используется только как train. CF9 не открывать.

Это подтверждение одного шага по времени на том же benchmark, не независимый источник/рынок, не per-stock результат, не компрессия и не quantum advantage.

## Данные

Официальный BenchmarkDatasets.zip, SHA-256 cea93692a270724fa91e8f124da641db727d757e5e0f0bb85067709e9932f664. NoAuction_Zscore CF8 train/test. На каждом файле использовать первые 144 feature rows и последнюю label-5 строку. Все CF8 training events разрешены для fit; все CF8 test label-5 события — для единственной подтверждающей оценки. Численные CF8 данные до этого freeze не открывались. CF9 содержимое остаётся sealed.

Label classes: 1=рост, 2=без изменения, 3=снижение; проверить конечность, целочисленность и точное множество {1,2,3} до расчёта метрик. Не использовать future labels как features. CF8 rows агрегированы и не имеют подтверждённых stock offsets; оценка pointwise, без межграницевых окон и per-stock утверждений.

## Полностью фиксированные методы

Один и тот же RidgeClassifier, class_weight=balanced, StandardScaler, до 12,000 обучающих событий на класс, sampling seed 20261234. Scaler mean/std и helix IQR оцениваются только на CF8 train. По выбранному FI-M1P development config применить без CF8-test tuning:
- Linear: raw 144 features, alpha=0.01.
- Helix: [x, sin(2πx/T_j), cos(2πx/T_j)], T_j=0.5·IQR_j, alpha=0.01.
- Polynomial: [x,x²,x³], alpha=0.01.
- RFF: raw x + 288 Fourier features, gamma=0.25, alpha=1.0, fixed random seed 20261205.

Ни один параметр, exclusion, threshold или model family после открытия CF8 test не менять. Primary metric — macro-F1. Secondary: balanced accuracy, accuracy, confusion matrix. Результаты всех четырёх frozen models показать вместе.

Парный moving-block bootstrap по CF8 test в опубликованном порядке: блок 512 events, 2,000 resamples, seed 20261206; неполный хвост не включать в bootstrap, но включать в точечную метрику. Также один диагностический circular shift labels на 4,096 событий.

## Gate

Подтверждённый сигнал против линейной модели: helix−linear Δ macro-F1 > 0 и нижняя граница 95% paired block-bootstrap CI > 0. Это единственный confirmatory contrast. Сравнения с polynomial и RFF — заранее заданные secondary contrasts: без их прохождения вывод ограничен пользой нелинейного представления против линейного baseline и не является специфичным преимуществом Clock/helix.

CF7 threshold +0.01 не становится новой подгонкой по CF8: точный operational gate для подтверждения — положительная point estimate и CI ниже нуля исключён. Показывать и абсолютный размер эффекта, и интервал. Не делать вывода о доходности: FI метрика — классификационная, без торговых издержек/симуляции исполнения.

Сохранять hashes freeze/script/data archive, sample counts, seeds, predictions для audit, confusion matrix, runtime, CPU и peak RSS. Технические ошибки и повторы записывать; CF9 не открывать даже при отрицательном исходе. После результата решать, стоит ли строить отдельный quantum-vs-classical task-bottleneck freeze.
