# СКМиТ · Задача 1 · Вариант 8

Федоров Артем Максимович, группа 617, ВМК МГУ. [Отчёт в PDF](report.pdf)

Решаем уравнение Пуассона с граничным условием Дирихле в Г-образной области. Квадрат Π = (−1.2, 1.2)² охватывает её с запасом 0.2. Долю ячейки внутри области находим по площади пересечения. Для поправки к sin(x+y) используем метод сопряжённых градиентов с диагональным предобусловливателем.

В ветке [sequential](https://github.com/Dont4rootMe/skmit-variant8/tree/sequential) расположен отдельный последовательный решатель. В текущей ветке файл `main.cpp` собирается в четырёх вариантах. Для сравнения времени используется `solver_seq`, собранный без MPI и OpenMP. В `solver_cuda.cu` один MPI-процесс обслуживает одну видеокарту. Скаляры суммируются через регистры внутри warp и промежуточный массив в глобальной памяти. Соседи обмениваются только краями блоков через буферы хоста.

## Сборка

В корне репозитория на IBM Polus для CPU использовался GCC 9.3.1, для CUDA 10.2 — GCC 7 и MPI-обёртка `mpicc`. В скобках запускаются отдельные оболочки.

```bash
module load OpenMPI/4.0.0
( source /opt/rh/devtoolset-9/enable && make -j4 serial openmp mpi hybrid )
( source /opt/rh/devtoolset-7/enable && export PATH=/usr/local/cuda-10.2/bin:$PATH && make cuda ARCH=sm_60 HOST_COMP=mpicc )
```

Для другой архитектуры можно передать `ARCH=sm_35`. Нужен nvcc с поддержкой этой цели. Каждое выполнение `make cuda` пересобирает GPU-программу. Для одной последовательной версии достаточно `make serial` и компилятора C++11.

## Контрольная задача

Следующие команды выполняются на выделенном вычислительном узле, где видны две карты. Если LSF задаёт список `CUDA_VISIBLE_DEVICES`, сценарий `gpu_rank.sh` до запуска решателя выбирает из этого списка карту по локальному номеру процесса. Передача идёт через память CPU, поэтому поддержку CUDA внутри Open MPI отключаем.

```bash
export LD_LIBRARY_PATH=/usr/local/cuda-10.2/lib64:$LD_LIBRARY_PATH
bin/solver_seq --M 80 --N 80 --delta 1e-8 --solution seq.csv --output seq.json
export OMPI_MCA_opal_cuda_support=false
mpirun -np 1 bash manual/gpu_rank.sh bin/solver_mpi_cuda --M 80 --N 80 --delta 1e-8 --solution one.csv --output one.json
mpirun -np 2 bash manual/gpu_rank.sh bin/solver_mpi_cuda --M 80 --N 80 --delta 1e-8 --solution two.csv --output two.json
```

`M` и `N` задают число интервалов. По умолчанию решатель проверяет норму приращения. Для обычного решения опустите `--steps`. Ключ `--steps K` с целым K от 1 до (M−1)(N−1) нужен для сравнения стоимости одних и тех же K итераций на больших сетках. В этом режиме `converged` остаётся ложным. Ключ `--test-manufactured` включает тест с известным решением.

## Серия измерений через LSF

Команды рассчитаны на свежую копию репозитория после сборки. Каталог с данными сохраняется после завершения заданий. Повторный запуск пропускает уже записанные успешные расчёты. Для новой серии с изменённой программой нужен отдельный каталог.

```bash
mkdir -p received/v8_mpi_gpu/logs
sha256sum main.cpp bin/solver_seq bin/solver_omp bin/solver_mpi bin/solver_hybrid manual/mpi_gpu.sh manual/mpi_gpu.py > received/v8_mpi_gpu/cpu.sha256
sha256sum solver_cuda.cu bin/solver_mpi_cuda manual/mpi_gpu.sh manual/mpi_gpu.py manual/gpu_rank.sh > received/v8_mpi_gpu/gpu.sha256
sha256sum manual/mpi_capacity_cpu.lsf manual/mpi_capacity_gpu.lsf manual/mpi_capacity.py manual/gpu_rank.sh > received/v8_mpi_gpu/capacity.sha256
bsub < manual/mpi_cpu.lsf
bsub < manual/mpi_cuda.lsf
bsub < manual/mpi_capacity_cpu.lsf
bsub < manual/mpi_capacity_gpu.lsf
bjobs -a
```

Для отдельной GPU-серии в сценарии сразу указаны два CPU-слота и две эксклюзивные карты. В исходной заявке запрашивался весь узел, затем запрос CPU для этой серии был уменьшен в LSF. Для каждой CPU-серии запрашивается целый узел.

В проверках сохраняются полные поля. На сетке 800×1200 выполняется решение до сходимости. На сетке 12600×18900 выполняется 24 шага. Массивы помещаются на одной карте. Серия на 17832×26748 использует почти всю память двух P100. Все четыре CPU-версии выполняются на одном полном узле, а MPI + CUDA на двух GPU выделяется отдельной заявкой. Для сопоставления использованы четыре шага. Отдельно сохранён более длинный опыт на 17820×26730 с 16 итерациями. Последовательный запуск в нём превысил 16 минут. При исчерпании лимита LSF повторная отправка того же сценария продолжит серию с первой незавершённой конфигурации. Времена в JSON приведены в секундах. Пересекающиеся интервалы и максимумы по разным процессам не складываются.

После завершения четырёх заданий перенесите каталог `received/v8_mpi_gpu` на машину с Python 3.10+ и NumPy. Из корня проекта выполните

```bash
python3 tools/validate_mpi_gpu.py
```

Файл `received/v8_mpi_gpu/validation.json` содержит сравнение полей с последовательной версией, отдельное прямое решение системы 9×11, проверки геометрии, невязок, идентификаторов устройств и таблицы времени по повторениям.
