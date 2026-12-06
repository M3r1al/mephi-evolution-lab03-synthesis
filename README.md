# ЛР 3. Многокритериальный маршрут доставки

Трек A. Построить набор маршрутов, учитывающий пробег, время и топливо, и сравнить его с точным фронтом. Группа 527, N = 26, Q = 2, Y = 26, вариант 3.

[Отчёт](REPORT.md) · [Параметры](config.json) · [Результаты запусков](results/runs.csv) · [График](results/front.png)

## Установка

Проверено в Python 3.10, NumPy 1.24.4 и Matplotlib 3.5.2. Из каталога этой работы выполните команды для macOS или Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

В Windows PowerShell используйте `py -3.10 -m venv .venv` и `.venv\Scripts\Activate.ps1`. Для точного повторения записанной серии можно установить проверенные версии командой `python -m pip install numpy==1.24.4 matplotlib==3.5.2`.

## Запуск

```bash
python -m unittest -v
python run.py --method nsga --seed 2606 --runs 1 --out replay
python run.py --out reproduced
```

Вторая команда повторяет один запуск. Третья воспроизводит все 20 запусков каждого метода с параметрами [config.json](config.json). Аргумент `--seed` задаёт первое целое значение seed в серии. Комплект отчётных измерений уже находится в `results/`. Время в секундах зависит от машины.

Матрица дуг включена в [roads.json](roads.json). Команда `python routes.py` заново создаёт её с seed 26226. Для проверки числа точек точного фронта выполните `python -c "from run import reference; print(len(reference()))"`.

## Файлы результатов

| Файл | Содержимое |
|---|---|
| [runs.csv](results/runs.csv) | Одна строка на метод и seed, итоговая метрика, бюджет и время |
| [summary.csv](results/summary.csv) | Лучшее, среднее, медиана, выборочное стандартное отклонение и худшее |
| [history.csv](results/history.csv) | Состояние после каждого поколения |
| [solutions.json](results/solutions.json) | Найденные решения для каждой пары «метод, seed» |
| [settings.json](results/settings.json) | Параметры конкретной серии |

## На защите

Показать три проекции фронта, назвать маршрут для срочной доставки и маршрут для экономии топлива. Объяснить, как считалось покрытие.
