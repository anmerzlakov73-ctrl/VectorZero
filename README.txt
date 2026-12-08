# VectorZero

**VectorZero** — экспериментальный высокопроизводительный игровой движок на C++20 для масштабных бесшовных открытых миров, спроектированный с прицелом на теоретический предел пропускной способности современного x86-64 железа.

## Ключевые особенности архитектуры
* **Zero-CMake & Native VS2022:** Прямая сборка через MSBuild и единый `Directory.Build.props` без сторонних систем сборки и лишних зависимостей.
* **Data-Oriented Design (DOD):** Строгая организация данных в формате Structure of Arrays (SoA), выравнивание под кэш-линии (`alignas(64)`) и полная векторизация критических циклов под **AVX2**.
* **Custom Memory Management:** Никаких динамических аллокаций в рантайме и тяжелого STL. Управление памятью поверх `VirtualAlloc` (Arena, Pool, Frame-Ring аллокаторы).
* **Lock-Free Fiber Job System:** Многопоточность с балансировкой нагрузки (work-stealing) без мьютексов в горячих путях.
* **Open-World Precision:** 64-битные мировые координаты (`double` / `int64_t`) с пересчетом относительно камеры (Camera-Relative Rendering) и стриминг чанков без десериализации (Zero-Copy).
* **GPU-Driven Pipeline:** Bindless-ресурсы, отсечение геометрии на вычислительных шейдерах (Compute Culling) и отрисовка через `ExecuteIndirect`.

## Сборка

`Directory.Build.props` держит все выходные файлы в одном месте (`Build\Bin\<Configuration>\`), поэтому собирать можно и через решение, и через отдельный проект:

```cmd
msbuild ApexCore.sln /p:Configuration=Release /p:Platform=x64
```

Пять проектов: `01_Core` (память, job system, математика, телеметрия), `02_RHI` (D3D12-обёртки: устройство, swap chain, буферы, bindless-куча, ring-буфер), `03_Renderer` (камера, GPU-сцена, отсечение, отрисовка), `05_AssetCooker` (оффлайн-компилятор шейдеров), `06_GameRuntime` (окно и главный цикл).

Оба решения — `ApexCore.sln` и `VectorZero.sln` — содержат **все пять** проектов и явные `ProjectDependencies`: `06_GameRuntime` зависит от `05_AssetCooker`, `03_Renderer`, `02_RHI` и `01_Core`. Это не косметика: `06_GameRuntime` запускает `05_AssetCooker.exe` на этапе `CookShaders`, и если решения не знают о кукере, MSBuild собирает его с параметрами по умолчанию (`Debug|x64`) — Release-сборка падала с `MSB3073` и кодом `9009` (`05_AssetCooker.exe` не найден). CI проверяет целостность решений отдельным шагом за миллисекунды.

## Шейдеры компилируются до запуска, а не в рантайме

Рантайм **не содержит `dxcompiler`**: он грузит только уже готовые DXIL-блобы из `Assets\Cooked\Shaders\`. Компиляция выполняется консольным инструментом `05_AssetCooker`, который сам подгружает `dxcompiler.dll` + `dxil.dll` (из каталога SDK Windows или из `--dxc-dir <каталог>`):

```cmd
Build\Bin\Release\AssetCooker.exe Assets\Shaders Assets\Cooked\Shaders
```

Инструмент компилирует каждый `.hlsl` в двух вариантах (Shader Model 6.6 и 6.0), пишет манифест и печатает `cooked N shader(s), M failed`. Шесть блобов — `Mesh.vs/ps`, `MeshTable.vs/ps`, `Cull.cs`, `CullArgs.cs` — обязательны: `06_GameRuntime` собирает их Pre-Build-событием (`CookShaders`), инкрементально, по списку `Inputs`/`Outputs`.

Поиск блобов в рантайме: переменная окружения `VZ_SHADER_DIR` → каталог exe → `<exe>\Shaders` → поиск вверх до `Assets\Cooked\Shaders` → текущий каталог.

## Запуск

| Команда | Что делает |
| --- | --- |
| `VectorZero.exe` | Обычное интерактивное окно: свободная камера, телеметрия в заголовке. |
| `VectorZero.exe --smoke` | Один кадр, самопроверка кадра и выход (для CI). |
| `VectorZero.exe --smoke --warp` | То же на программном растеризаторе (машины без GPU). |
| `VectorZero.exe --smoke --descriptor-table` | Переносимый путь bindless: SRV через таблицу дескрипторов, SM 6.0. |

Телеметрия живёт в заголовке окна (`/SUBSYSTEM:WINDOWS` не имеет консоли):

```
VectorZero | 10,000 objects | 1 indirect draw | 0.35 ms | 2857 fps | 1,204 visible
```

`1 indirect draw` — это буквально один `ExecuteIndirect` на весь видимый набор: число инстансов пишет GPU, CPU его не читает. Поле `visible` появляется только при включённом опросе статистики (`--smoke`); в интерактивном кадре нет ни ожидания readback, ни самого чтения.

## Коды выхода

`--smoke` возвращает номер стадии, на которой упала инициализация, — по нему сразу видно, что сломалось:

| Код | Стадия |
| --- | --- |
| 40–44 | окно, устройство, swap chain, present, ввод |
| 45–49 | рендерер, первый кадр, клавиатура, device removed, пустой кадр |
| 50 | загрузка DXIL-блобов (запускался ли `AssetCooker`?) |
| 51 | bindless-куча дескрипторов |
| 52 | корневая подпись mesh-прохода |
| 53 | pipeline state mesh-прохода |
| 54 | ring-буфер загрузки |
| 55 / 56 | вершинный буфер куба / его заливка |
| 57 | SRV сцены (куб, массив объектов) |
| 58 | генерация 10 000 объектов |
| 59 | корневая подпись и compute-PSO отсечения |
| 60 | indirect-аргументы (visible list, counter, command signature) |

Трасса старта печатается всегда (и в релизе) через `StartupTrace`, поэтому упавший прогон сам объясняет, где он остановился.

## CI

`.github/workflows/msbuild.yml` повторяет полный путь: собирает `05_AssetCooker`, компилирует шейдеры, собирает решение с `/W4 /WX` и гоняет три прогона — `--smoke`, `--smoke --descriptor-table` и интерактивный цикл (он обязан прожить несколько секунд и не упасть). Проверяются: кадр действительно нарисован (`pixels drawn`), отсечение работает (`cull: N of 10000 objects visible`, N > 0), телеметрия сформирована корректно и ровно один `ExecuteIndirect`.
