# Cafe Table Occupancy

**EN:** Detects whether cafe/restaurant tables are free or occupied from CCTV video. RF-DETR (Apache-2.0)
people detection, ByteTrack tracking, polygon table zones, a timer-based occupancy state machine with
filters for passers-by and waiters, an event log in SQLite, a FastAPI backend (REST, WebSocket, MJPEG)
and a React dashboard with a zone editor. Runs on CPU; OpenVINO makes it ~5x faster on Intel graphics.
No video is stored, only statuses. Documentation below is in Russian.

**RU:** Система по видео с камер определяет, заняты ли столики в кафе. Это каркас: рабочий минимум
и расширяемая архитектура. Своих данных пока нет, поэтому используется предобученная модель
RF-DETR (COCO). Тестировать можно на видеофайлах, веб-камере и встроенном симуляторе.

- Детекция людей: **RF-DETR** Nano / Small / Medium (Apache-2.0). Ultralytics и любые GPL/AGPL-пакеты
  не используются, подробности в [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
- Трекинг: ByteTrack из `trackers`. Зоны и формат детекций: `supervision`.
- Бэкенд: FastAPI, SQLAlchemy + SQLite, pydantic-settings, aiogram 3.
- Дашборд: React + Vite + Tailwind, редактор зон на react-konva.
- **Приватность.** В базе хранятся только статусы, счётчики и время. Видео, лица и метрики
  по сотрудникам не сохраняются. Превью по умолчанию размывает людей.

## Быстрый старт

Нужны Python 3.11 и Node.js 20+. Для фейковой камеры ещё нужен ffmpeg.

```powershell
python tasks.py setup              # .venv на Python 3.11 + backend + npm install
python tasks.py test               # тесты: без камеры, без GPU и без весов модели
.venv\Scripts\tocc run --simulate  # демо без камеры и модели
```

Затем соберите дашборд (`cd frontend; npm run build`) и откройте <http://127.0.0.1:8000>.
Для разработки фронтенда удобнее `npm run dev` и <http://localhost:5173>.

На Linux/macOS те же команды есть в `make`: `make setup`, `make test`, `make run SOURCE=0`.
На Windows `make` не нужен: везде работает `python tasks.py <команда>`.

## Команды

Продуктовые команды: CLI `tocc`. Он же используется в Docker.

| Что | Команда |
|---|---|
| Веб-камера, окно OpenCV и API на :8000 | `tocc run --source 0 --show` |
| Видеофайл | `tocc run --source data/videos/test.mp4 --camera-id cam1` |
| RTSP-камера (реальная или фейковая) | `tocc run --source rtsp://127.0.0.1:8554/cam1` |
| Камеры из `configs/settings.yaml` | `tocc run` |
| Симулятор вместо камеры и модели | `tocc run --simulate [--sim-speed 5]` |
| Разметить зоны мышкой (OpenCV) | `tocc calibrate --source data/videos/test.mp4 --camera-id cam1` |
| Прогнать логику на симуляторе | `tocc simulate --duration 1800` |
| Сравнить с ground truth | `tocc evaluate --truth gt.csv --camera-id cam1` |
| Нарезать кадры для разметки | `tocc extract-frames --video data/videos/test.mp4 --every 2` |

Задачи разработчика (`tasks.py`): `setup`, `dev` (бэкенд, фронтенд и фейковая камера одной командой,
Ctrl+C останавливает всё), `fake-camera`, `test`, `lint`, `format`, `licenses`.

Первый запуск с моделью скачивает веса RF-DETR (~350 МБ) в `~/.roboflow/models`.

> **Windows: если `tocc.exe` не запускается** («Отказано в доступе» / «Permission denied»), значит,
> Smart App Control блокирует неподписанный лаунчер, который создаёт pip. Та же команда работает
> через Python: `.venv\Scripts\python -m app.cli run ...` (вместо `tocc run ...`).

### Скорость и OpenVINO

PyTorch на CPU медленный. На процессорах Intel модель нужно один раз экспортировать в OpenVINO:

```powershell
.venv\Scripts\python -m app.cli export-model      # -> data/models/rfdetr-nano-openvino/
```

и включить в конфиге `detection.backend: openvino`, `detection.device: gpu` (встроенная графика Intel)
или `cpu`. Замер на ноутбуке с i5-13420H и Intel UHD (RF-DETR Nano, кадры 1080p, детекции одинаковые):

| Вариант | мс/кадр | к/с (только модель) |
|---|---|---|
| PyTorch, CPU | 667 | 1.5 |
| OpenVINO, CPU | 363 | 2.8 |
| OpenVINO, Intel UHD (`gpu`) | 139 | 7.2 |

В живом пайплайне (чтение видео 1080p, трекинг, зоны) с OpenVINO на встроенной графике получается
~6.7 к/с против ~0.4 к/с с PyTorch. Для ориентира по железу: нужно примерно «2 кадра/с × число камер».
Телеметрия OpenVINO в проекте выключена (`OPENVINO_TELEMETRY_OPTOUT=1`).

### Фейковая RTSP-камера

```powershell
python fake_camera/download_mediamtx.py          # один раз: MediaMTX в fake_camera/bin/
python tasks.py fake-camera data/videos/test.mp4 # видео по кругу -> rtsp://127.0.0.1:8554/cam1
tocc run --source rtsp://127.0.0.1:8554/cam1
```

Пайплайн читает фейковую камеру так же, как настоящую. Переход на реальную камеру означает
только смену `source`. Если Windows блокирует `mediamtx.exe` (Smart App Control), разрешите
его в «Безопасность Windows» или запустите фейковую камеру в Docker:
`docker compose --profile fake-camera up`.

### Таймлапс

Тестовое видео (`data/videos/test.mp4`) — 15-секундный таймлапс зала. Для него есть готовый конфиг
[configs/timelapse.yaml](configs/timelapse.yaml) (OpenVINO на встроенной графике, `clock: video`,
`time_scale: 5`, пороги под таймлапс) и черновые зоны [configs/zones/cam1.json](configs/zones/cam1.json):

```powershell
.venv\Scripts\python -m app.cli --config configs/timelapse.yaml run   # затем http://127.0.0.1:8000
```

Точность на таймлапсе мерить бессмысленно: секунда видео — это минуты жизни зала, люди смазаны.
Для оценки нужна запись с камеры клиента в реальном времени.

## Дообучение модели (гость / персонал / грязный стол)

Готовая модель RF-DETR обучена на COCO и знает «человека», но не «официанта» и не «грязный стол».
Её можно дообучить (fine-tuning, не с нуля) на публичных данных с камер в кафе. Источники, лицензии
и перевод классов лежат в [configs/datasets.yaml](configs/datasets.yaml). Сейчас используется только
SENUS (CC BY 4.0), почему именно он, написано там же.

Дообучение заменяет «голову» модели: модель, обученная только на `table_dirty`, перестаёт видеть людей.
Поэтому грязный стол учится **отдельной второй моделью**.

1. Бесплатный аккаунт на roboflow.com → Settings → API Keys → в `.env` строка `ROBOFLOW_API_KEY=...`.
2. Скачать и собрать данные (локально или в Colab):
   ```powershell
   .venv\Scripts\python -m app.cli dataset download
   .venv\Scripts\python -m app.cli dataset build table_dirty   # -> data/datasets/table_dirty
   .venv\Scripts\python -m app.cli dataset merge               # все классы -> data/datasets/merged (эксперимент)
   ```
   `build table_dirty` берёт только кадры SENUS, где размечены столы (кадры `videos_*` размечены
   только по людям и выкидываются), оставляет кадры без грязных столов как негативы и заново делит
   train / valid / test **по дням**. Так кадры одного момента с разных камер не попадают одновременно
   в обучение и в тест. Сейчас выходит 1035 / 209 / 203 кадров и 3233 рамки. Правила задаются
   в разделе `tasks:` того же файла, отчёт пишется в `REPORT.txt`.
3. Обучить в Google Colab на бесплатной видеокарте: [notebooks/finetune_colab.ipynb](notebooks/finetune_colab.ipynb),
   `TASK = "table_dirty"` (на CPU без NVIDIA обучение заняло бы дни). Главная метрика `test/mAP_50`.
   Камеры в тестовых днях те же, что в обучении, поэтому в новом кафе результат будет ниже.
4. Положить `rfdetr-nano-table_dirty.pth` в `data/models/` и включить `cleanliness.enabled: true`
   (см. «Статус „нужна уборка“» ниже). В `detection.checkpoint` эту модель **не** ставить.

Модель «гость / персонал» (`TASK = "all"`) пока экспериментальная: в SENUS размечены только головы.
Её подключение:
```yaml
detection:
  checkpoint: data/models/rfdetr-nano-all.pth
  person_classes: [guest, staff]
  staff_classes: [staff]        # модель сама отмечает персонал
```
Для скорости: `python -m app.cli export-model`, затем `backend: openvino`.

CC BY 4.0 требует указывать авторов: `dataset merge` и `dataset build` пишут `ATTRIBUTION.md`. Его нужно хранить вместе
с моделью и упоминать в документации продукта.

## Как это устроено

```
VideoSource ──► CameraWorker ─┬─ поток детекции (detect_fps, по умолчанию 2 к/с):
 (file/webcam/  (на камеру)   │    Detector ► фильтры (ignore/ghost/seated) ► Tracker
  rtsp, latest                │    ► зоны (опорная точка) ► StaffClassifier ► OccupancyStrategy
  frame only)                 │    ► StatusChange ► SQLite + EventBus ► WebSocket / бот / алерты
                              └─ поток рендера (родной FPS видео): разметка, размытие ► MJPEG
```

- **Интерфейсы** (Protocol): `VideoSource`, `Detector`, `Tracker`, `PersonFilter`,
  `StaffClassifier`, `OccupancyStrategy`, `Clock`. Модель и логику можно
  менять, не трогая пайплайн.
- **State machine** (`backend/app/occupancy/state_machine.py`) — чистая логика без CV, время
  передаётся явно:
  `FREE → CHECKING → OCCUPIED → CHECKING → FREE | NEEDS_CLEANING`, плюс `AWAY` и `UNKNOWN`
  (камера офлайн). Таймеры `enter_seconds`, `leave_seconds`, `presence_hold_seconds`. Сглаживание
  числа людей с отдельными задержками на рост, уменьшение и обнуление. Пороги можно переопределить
  для отдельного стола в файле зон (`overrides`).
- **Человек относится к столу**, если его опорная точка (`bottom_center` или `center`) лежит
  в `counting_polygon`. Полигон рисуется вокруг стола **вместе со стульями**. Если точка попала
  в несколько полигонов, выигрывает ближайший стол.
- **Источник правды — лог событий.** Сессии (`started_at`, `ended_at`, `max_people`) пересобираются
  из событий по тем же правилам, что и живые таймеры. Время без наблюдения (обрыв, падение
  процесса) занятым не считается.
- **Статус «нужна уборка»** (`cleanliness` в конфиге, по умолчанию выключен). Вторая модель
  (`table_dirty`, см. «Дообучение») раз в `check_interval_seconds` смотрит на столы **без гостей**:
  за едой она отмечает любой стол с посудой, поэтому столы с гостями не проверяются. Рамка относится
  к столу, в полигон которого попал её центр. Вердикт «грязно» / «чисто» меняется только после
  `confirm_checks` одинаковых ответов подряд. Свободный стол, который модель видит грязным, получает
  NEEDS_CLEANING, а чистым — снова FREE. После ухода гостей статус выбирается по вердикту; пока его
  нет, действует `occupancy.after_leave_status`. Ручное «стол убран» главнее модели: стол остаётся
  FREE, пока модель не увидит его чистым или не придут новые гости. Включить:
  ```yaml
  cleanliness:
    enabled: true
    checkpoint: data/models/rfdetr-nano-table_dirty.pth
  ```
  Модель вызывается редко: один раз на проверку для всех пустых столов камеры. На кадре Full HD она
  тратит ~790 мс на PyTorch (CPU) и ~140 мс на OpenVINO (встроенная графика Intel), ответы совпадают.
  Для OpenVINO: `python -m app.cli export-model --cleanliness`, затем `cleanliness.backend: openvino`. Порог `confidence` и интервалы нужно подобрать на видео клиента.
- **Обрыв камеры.** Если кадров нет дольше `source.outage_seconds`, столы получают статус UNKNOWN,
  таймеры встают на паузу, отправляется алерт `camera_offline`. После восстановления работа
  продолжается с известного состояния.

## Конфигурация

Все пороги лежат в [configs/settings.yaml](configs/settings.yaml). Любое значение можно
переопределить переменной окружения или в `.env` (см. [.env.example](.env.example)):
`TOCC_<СЕКЦИЯ>__<КЛЮЧ>`, например `TOCC_OCCUPANCY__ENTER_SECONDS=5`. Секреты (токен бота,
пароли камер) храните только в `.env`.

Зоны лежат в `configs/zones/<camera_id>.json`, пример: [configs/zones/example.json](configs/zones/example.json).
Координаты задаются в пикселях эталонного разрешения (`reference_size`) и масштабируются под
реальный кадр.

## API

| Метод | Путь |
|---|---|
| GET | `/api/health`, `/api/cameras` |
| GET | `/api/cameras/{id}/stream.mjpg`: видео с разметкой |
| GET | `/api/cameras/{id}/snapshot.jpg`: кадр для редактора зон |
| GET | `/api/tables`, `/api/tables/{camera}/{table}/history`, `/api/events/recent` |
| POST | `/api/tables/{camera}/{table}/actions` `{"action": "cleaned" \| "reserve" \| "unreserve"}` |
| GET / PUT | `/api/cameras/{id}/zones` (PUT проверяет зоны, сохраняет и сразу применяет к потоку) |
| POST | `/api/cameras/{id}/zones/validate`, `/api/cameras/{id}/zones/copy-from/{other}` |
| GET | `/api/analytics/sessions?since=…` (остальная аналитика пока отвечает 501) |
| WS | `/ws`: `hello`, `tables`, `status_change`, `camera`, `alert` |

Документация OpenAPI: <http://127.0.0.1:8000/docs>.

## Что работает и что пока заглушка

**Работает:** источники file / webcam / RTSP с переподключением; RF-DETR с ByteTrack; зоны
(валидация, масштабирование, ignore-зоны, CLI-калибровка, веб-редактор); OpenVINO (CPU / встроенная графика Intel); state machine с
таймерами, сглаживанием и `time_scale`; обработка обрыва камеры; SQLite (события, runs,
пересборка сессий, корректное закрытие после падения); REST, WebSocket и MJPEG; дашборд
(мониторинг, редактор зон, список посадок); ручные действия «стол убран» и «бронь»; статус
«нужна уборка» по второй модели (`cleanliness`); симулятор;
`evaluate`; `/status` в Telegram (только для разрешённых `chat_id`).

**Кто считается гостем** (`filters` в конфиге, [occupancy/filters.py](backend/app/occupancy/filters.py)):
- **SettledFilter**: человек засчитывается столу, только если простоял или просидел в его зоне
  неподвижно `settle_seconds`. Прохожие и официанты с подносом не считаются. Кто уже сел, остаётся
  гостем, пока не покинет зону.
- **RoamingStaffClassifier**: трек, который стоял неподвижно у ≥2 разных столов и уходил, — персонал
  (пометка закрепляется за треком). Кто просидел за одним столом `guest_confirm_seconds`, навсегда гость,
  даже если потом подошёл к друзьям.

На симуляторе с 1–3 официантами ложные посадки падают с ~13% до ~2–3% времени, без потерь настоящих
гостей: `python -m app.cli simulate --staff 2 --compare`.

**Заглушки с TODO и интерфейсом:** `SeatedFilter` (сидит/стоит по позе: у `rfdetr` есть только XLarge
keypoint-«preview», лицензия весов не подтверждена как Apache-2.0, и он в разы медленнее Nano),
цвет униформы в `RoamingStaffClassifier`, `GhostFilter`, `AWAY` по личным вещам, правила и каналы алертов, метрики аналитики, детектор для
ONNX/TensorRT (экспорт в ONNX уже есть), INT8-квантизация OpenVINO, автоподсказка зон, миграции БД
(Alembic), авторизация в API.

**Известные ограничения:** официант, неподвижно стоящий у *первого* стола дольше
`settle_seconds + enter_seconds` (~8 с), ещё не распознан как персонал и на это время «занимает» стол.
Смена ID трекером сбрасывает историю трека. Фильтры проверены на симуляторе, а не на реальной камере:
пороги нужно подобрать по записи из зала клиента. Модель «грязный стол» обучена на ~1000 кадрах
чужих кафе (test mAP@50 0.73): на демо-таймлапсе пустые столы она видит чистыми, но сценарий
«гости ушли, посуда осталась» на реальном видео ещё не проверен. Сервированный стол (приборы,
бокалы) может сойти за грязный.

## Безопасность

У API пока нет авторизации. По умолчанию он слушает только `127.0.0.1`. В Docker порт открыт
наружу, поэтому не выставляйте его в сеть заведения без reverse-proxy с авторизацией (TODO).
