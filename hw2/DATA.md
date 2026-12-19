# Данные и воспроизведение

**Воронин Григорий Алексеевич**

Рекомендательные системы, домашнее задание № 2

## Архив Дзена

[Исходная ссылка Dropbox](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0) · [Прямое скачивание](https://dl.dropboxusercontent.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1)

Архив занимает 762 860 607 байт. SHA-256 исходного архива равен `fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3`. Для запуска нужны два сжатых CSV из архива. Отдельно распаковывать их не требуется.

Из корня репозитория в терминале macOS или Linux выполните команды ниже. При разрыве соединения запустите команду `curl` повторно для продолжения загрузки.

```bash
cd hw2
mkdir -p data
curl -fL --retry 5 -C - -o data/zen_dataset.tar.gz \
  'https://dl.dropboxusercontent.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1'
tar -xzf data/zen_dataset.tar.gz -C data \
  zen_dataset/user_ratings.gz zen_dataset/item_meta.gz
```

- `data/zen_dataset/user_ratings.gz` содержит `userId`, `trainRatings` и `testRatings`.
- `data/zen_dataset/item_meta.gz` содержит `itemId`, `title` и `content`.

Все данные остаются локально. Файл со счётчиками популярности из архива не используется.

## Окружение и запуск

Работа проверена на Python 3.13 и машине с 16 ГБ оперативной памяти. GPU не нужен. Все следующие команды выполняются из `hw2`.

```bash
python3.13 -m venv ../.venv
source ../.venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name zen-hw2 --display-name "Python (zen-hw2)"
python -m unittest discover -s tests
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1200 experiments.ipynb
```

Последняя команда перезаписывает результаты ячеек в [experiments.ipynb](experiments.ipynb). Для интерактивного запуска откройте ноутбук в редакторе с поддержкой Jupyter, выберите ядро **Python (zen-hw2)** и выполните все ячейки по порядку.

## Подвыборка и разбиение

В первом проходе по `trainRatings` подсчитываются размеры данных и выбираются пользователи с десятью или более единицами. Из их отсортированных числовых идентификаторов NumPy выбирает 12 000 без возвращения с зерном 42. Во втором проходе загружается только эта подвыборка. Поля `testRatings` сохраняются как строки до этапа оценки рекомендаций.

| Срез обучающей части | Пользователи | Публикации | Оценки |
|---|---:|---:|---:|
| Исходные данные | 75 910 | 104 503 | 42 185 503 |
| Не менее 10 единиц | 75 217 | 104 503 | 42 069 350 |
| Подвыборка | 12 000 | 103 851 | 6 697 359 |

Метки времени отсутствуют. Для каждого пользователя случайно отводится 60% на историю, 20% на обучение и остаток на валидацию. Каталог из 51 778 статей фиксируется по истории. Тестовые цели учитываются по всем новым публикациям из каталога, даже если генератор пропустил их. Параметры, порядок разбиения и потери при фильтрации приведены в ноутбуке.
