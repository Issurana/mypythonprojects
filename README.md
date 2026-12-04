# Прогнозирование заболеваемости туберкулёзом в Казахстане

Практическая работа №1 к дипломной работе.
Автор: Серікова Исурана Серікқызы, группа Статистика-42, ЕНУ.

## Структура

- `data/` — исходные данные: ВОЗ (TB burden, notifications, RR-TB), World Bank (ВВП на душу, безработица), БНС (таблица 3.3.2)
- `code/` — код на Python:
  - `task1.py`, `task1_regions.py` — сбор данных → `tb_kz.csv`, `tb_kz_regions.csv`
  - `task2.py` — предобработка, графики, CAGR, корреляции, ADF/KPSS, ACF/PACF
  - `task3.py` — сравнение моделей (наивная, дрейф, экспоненциальный тренд, Хольт, ARIMA)
  - `task4.py` — прогноз до 2030 г. и сравнение с целями End TB
- `результаты/` — графики и таблицы

## Как запустить

```
python -m pip install pandas numpy matplotlib scipy statsmodels openpyxl
python code/task1.py
python code/task1_regions.py
python code/task2.py
python code/task3.py
python code/task4.py
```
