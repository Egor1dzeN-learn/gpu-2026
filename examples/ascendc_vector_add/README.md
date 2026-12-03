# Ascend C на CPU

Минимальный пример складывает два вектора из 64 чисел `float32`. Один блок загружает входы из глобальной памяти в локальную через `DataCopy`, выполняет `AscendC::Add` и копирует результат обратно. Хост запускает ядро через `ICPU_RUN_KF` и проверяет каждый элемент.

## Запуск в Linux или WSL

Нужны CMake, компилятор C++ и CANN Toolkit с библиотекой `tikicpulib`. Для этого прогона использован распакованный Toolkit 8.5.0. Из корня репозитория в Ubuntu WSL:

```bash
cann_root="$PWD/cmake-build-release/ascendc-deps/toolkit"
export LD_LIBRARY_PATH="$cann_root/lib64:$cann_root/tools/simulator/Ascend910B1/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S examples/ascendc_vector_add -B cmake-build-release/ascendc-vector-add \
    -DCANN_ROOT="$cann_root" -DCMAKE_BUILD_TYPE=Debug
cmake --build cmake-build-release/ascendc-vector-add
ctest --test-dir cmake-build-release/ascendc-vector-add -V
```

Если CANN уже установлен, выполни `source` для его `set_env.sh` и передай в `CANN_ROOT` путь к Toolkit. В примере `Ascend910B4` выбирает модель для CPU Debug. Для запуска достаточно CPU. Режим предназначен для проверки результата и отладки. [Документация Ascend C по CPU Debug](https://asc.gitcode.com/guide/programming_guide/debug_and_tuning/functional_debug/cpu_twin_debug.html)

Ожидаемая строка:

```text
PASS: 64 sums checked. c[0] = 1, c[63] = 190
```
