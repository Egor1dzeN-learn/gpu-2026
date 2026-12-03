# Лабораторная работа 4. Matmul на Ascend C

## Цель

Реализовать наивное умножение матриц на Ascend C и проверить его на квадратных матрицах.

## Формула

`C[row, col] = Σ A[row, depth] · B[depth, col]` по `depth = 0 … K−1`. Матрицы `A[M, K]`, `B[K, N]` и `C[M, N]` хранятся построчно в FP32. [Умножение матриц](https://en.wikipedia.org/wiki/Matrix_multiplication)

## Реализация

Один блок вычисляет всю матрицу тремя вложенными циклами. Внешние циклы перебирают строку и столбец результата. Внутренний цикл накапливает скалярное произведение строки `A` и столбца `B` в `float`, после чего результат записывается в глобальную память.

Элементы `A` и `B` читаются из глобальной памяти через `GlobalTensor::GetValue`, а результат записывается через `SetValue`. Размеры `M, K, N` передаются с хоста при запуске.

Расчёт одного элемента:

```cpp
float sum = 0.0f;
for (int depth = 0; depth < k; ++depth) {
    sum += input_a.GetValue(row * k + depth) * input_b.GetValue(depth * n + col);
}
output.SetValue(row * n + col, sum);
```

## Сборка и запуск

Использован CANN 8.5.0, GNU C++ 13.3 и Ubuntu 24.04 в WSL2. Команды для локальной копии CANN выполняются из корня репозитория в Ubuntu.

```bash
cann_root="$PWD/cmake-build-release/ascendc-deps/toolkit"
export LD_LIBRARY_PATH="$cann_root/lib64:$cann_root/tools/simulator/Ascend910B1/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S . -B cmake-build-release/ascendc-labs -DGPU2026_ASCEND_CPU_DEBUG=ON \
    -DCANN_ROOT="$cann_root" -DCMAKE_BUILD_TYPE=Debug
cmake --build cmake-build-release/ascendc-labs --target lab_4
ctest --test-dir cmake-build-release/ascendc-labs -V -R lab_4_matmul
```

CTest запускает `lab_4` без аргументов. На больших матрицах проверка в CPU Debug может выполняться долго, поскольку наивное ядро и эталон выполняют порядка `N³` операций.

```bash
cmake-build-release/ascendc-labs/tasks/lab_4/lab_4
```

## Корректность

Эталон на хосте накапливает каждое скалярное произведение в `double`. Проверяются все элементы `C`. Абсолютный допуск равен `2e-6 · K`. Относительная ошибка считается с нижней границей знаменателя `1e-7`.

## Результаты проверки

Тесты в CPU Debug для квадратных матриц размером от 128 до 2048 пройдены.

[Исходный код](../../tasks/lab_4)
