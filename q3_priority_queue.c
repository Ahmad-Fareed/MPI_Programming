/*
 * Question 3: Concurrent Distributed Priority Queue using 
 *             Message Passing and Non-Blocking Operations
 *
 * This program implements a lock-free, message-driven priority queue
 * distributed across P MPI processes.
 *
 * How it works:
 *   - Each non-root process generates K random tasks with priorities
 *   - Tasks are sent to the root process (rank 0)
 *   - Root maintains a binary min-heap and inserts tasks as they arrive
 *   - Three collection strategies are compared:
 *       1. Blocking: root receives one at a time using MPI_Recv
 *       2. Non-blocking with polling: root posts MPI_Irecv and polls with MPI_Test
 *       3. Non-blocking with batching: root receives in batches using MPI_Waitsome
 *
 * Compile: mpicc -o q3 q3_priority_queue.c
 * Run:     mpirun -np <P> ./q3
 *          Example: mpirun -np 8 ./q3
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// how many tasks each process generates
#define K 50

// max total tasks the root can handle
#define MAX_TASKS 10000

// tags for communication
#define TAG_TASK 700
#define TAG_DONE 701

// ---------- a simple task: has a priority and a payload ----------
typedef struct {
    int priority;   // lower number = higher priority
    int payload;    // some data associated with the task
} Task;

// ---------- binary min-heap for the priority queue ----------
// the root uses this to keep tasks sorted by priority
typedef struct {
    Task data[MAX_TASKS];
    int size;
} MinHeap;

// swap two tasks in the heap
void heap_swap(Task *a, Task *b) {
    Task temp = *a;
    *a = *b;
    *b = temp;
}

// push a task into the heap (bubble up)
void heap_push(MinHeap *h, Task t) {
    if (h->size >= MAX_TASKS) return;  // heap is full, just skip
    h->data[h->size] = t;
    int idx = h->size;
    h->size++;

    // bubble up: move the new task up until heap property is restored
    while (idx > 0) {
        int parent = (idx - 1) / 2;
        if (h->data[parent].priority > h->data[idx].priority) {
            heap_swap(&h->data[parent], &h->data[idx]);
            idx = parent;
        } else {
            break;
        }
    }
}

// pop the minimum task from the heap (bubble down)
Task heap_pop(MinHeap *h) {
    Task min_task = h->data[0];
    h->size--;
    h->data[0] = h->data[h->size];

    // bubble down: move the root down until heap property is restored
    int idx = 0;
    while (1) {
        int left = 2 * idx + 1;
        int right = 2 * idx + 2;
        int smallest = idx;

        if (left < h->size && h->data[left].priority < h->data[smallest].priority)
            smallest = left;
        if (right < h->size && h->data[right].priority < h->data[smallest].priority)
            smallest = right;

        if (smallest != idx) {
            heap_swap(&h->data[idx], &h->data[smallest]);
            idx = smallest;
        } else {
            break;
        }
    }
    return min_task;
}

// ---------- method 1: blocking collection ----------
// root just does MPI_Recv in a loop, one task at a time
// simple but root is stuck waiting most of the time
double blocking_collect(int rank, int P, Task *local_tasks, MinHeap *heap) {
    int i;
    MPI_Status status;
    double t_start, t_end;

    MPI_Barrier(MPI_COMM_WORLD);
    t_start = MPI_Wtime();

    if (rank == 0) {
        // root receives K tasks from each of the P-1 workers
        int total_expected = (P - 1) * K;
        Task incoming;

        for (i = 0; i < total_expected; i++) {
            MPI_Recv(&incoming, 2, MPI_INT, MPI_ANY_SOURCE, TAG_TASK,
                     MPI_COMM_WORLD, &status);
            heap_push(heap, incoming);
        }
    } else {
        // workers send their K tasks to root one by one
        for (i = 0; i < K; i++) {
            MPI_Send(&local_tasks[i], 2, MPI_INT, 0, TAG_TASK, MPI_COMM_WORLD);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    t_end = MPI_Wtime();
    return t_end - t_start;
}

// ---------- method 2: non-blocking with polling ----------
// root posts non-blocking receives and polls them with MPI_Test
// allows root to do other work (like heap insertions) between polls
double nonblocking_polling(int rank, int P, Task *local_tasks, MinHeap *heap) {
    int i;
    double t_start, t_end;
    double busy_time = 0.0;    // time spent doing actual work
    double total_time = 0.0;

    MPI_Barrier(MPI_COMM_WORLD);
    t_start = MPI_Wtime();

    if (rank == 0) {
        int total_expected = (P - 1) * K;
        int received = 0;

        // post a batch of non-blocking receives
        int batch = (total_expected < 64) ? total_expected : 64;
        MPI_Request *reqs = (MPI_Request *)malloc(batch * sizeof(MPI_Request));
        Task *buffers = (Task *)malloc(batch * sizeof(Task));
        int *active = (int *)calloc(batch, sizeof(int));  // 1 if this slot has a pending recv

        // post initial receives
        for (i = 0; i < batch; i++) {
            MPI_Irecv(&buffers[i], 2, MPI_INT, MPI_ANY_SOURCE, TAG_TASK,
                       MPI_COMM_WORLD, &reqs[i]);
            active[i] = 1;
        }

        // poll loop: keep checking until all tasks received
        while (received < total_expected) {
            for (i = 0; i < batch; i++) {
                if (!active[i]) continue;

                int flag = 0;
                MPI_Status status;
                MPI_Test(&reqs[i], &flag, &status);

                if (flag) {
                    // got a task, insert into heap
                    double work_start = MPI_Wtime();
                    heap_push(heap, buffers[i]);
                    busy_time += MPI_Wtime() - work_start;

                    received++;

                    // repost receive if we still expect more
                    if (received + batch - 1 < total_expected) {
                        MPI_Irecv(&buffers[i], 2, MPI_INT, MPI_ANY_SOURCE, TAG_TASK,
                                   MPI_COMM_WORLD, &reqs[i]);
                        active[i] = 1;
                    } else {
                        active[i] = 0;
                    }
                }
            }

            // small software backoff to reduce polling congestion
            // just a tiny delay so we dont hammer the network
            volatile int backoff;
            for (backoff = 0; backoff < 100; backoff++);
        }

        free(reqs);
        free(buffers);
        free(active);
    } else {
        // workers send tasks
        for (i = 0; i < K; i++) {
            MPI_Send(&local_tasks[i], 2, MPI_INT, 0, TAG_TASK, MPI_COMM_WORLD);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    total_time = MPI_Wtime() - t_start;

    // root reports cpu utilization (busy vs idle)
    if (rank == 0) {
        double utilization = (total_time > 0) ? (busy_time / total_time) * 100.0 : 0.0;
        printf("  [Polling] CPU utilization: %.2f%% productive, %.2f%% busy-waiting\n",
               utilization, 100.0 - utilization);
    }

    return total_time;
}

// ---------- method 3: non-blocking with batching ----------
// root posts multiple non-blocking receives and uses MPI_Waitsome
// to process them in batches as they complete
double nonblocking_batching(int rank, int P, Task *local_tasks, MinHeap *heap) {
    int i;
    double t_start, t_end;
    double busy_time = 0.0;
    double total_time = 0.0;

    MPI_Barrier(MPI_COMM_WORLD);
    t_start = MPI_Wtime();

    if (rank == 0) {
        int total_expected = (P - 1) * K;
        int received = 0;

        // post all receives at once
        MPI_Request *reqs = (MPI_Request *)malloc(total_expected * sizeof(MPI_Request));
        Task *buffers = (Task *)malloc(total_expected * sizeof(Task));
        int *indices = (int *)malloc(total_expected * sizeof(int));
        MPI_Status *statuses = (MPI_Status *)malloc(total_expected * sizeof(MPI_Status));

        for (i = 0; i < total_expected; i++) {
            MPI_Irecv(&buffers[i], 2, MPI_INT, MPI_ANY_SOURCE, TAG_TASK,
                       MPI_COMM_WORLD, &reqs[i]);
        }

        // process in batches using MPI_Waitsome
        while (received < total_expected) {
            int outcount;
            MPI_Waitsome(total_expected, reqs, &outcount, indices, statuses);

            if (outcount == MPI_UNDEFINED) break;  // something went wrong

            // insert all completed tasks into the heap
            double work_start = MPI_Wtime();
            for (i = 0; i < outcount; i++) {
                heap_push(heap, buffers[indices[i]]);
            }
            busy_time += MPI_Wtime() - work_start;

            received += outcount;
        }

        free(reqs);
        free(buffers);
        free(indices);
        free(statuses);
    } else {
        // workers send tasks with small random delays for realism
        for (i = 0; i < K; i++) {
            MPI_Send(&local_tasks[i], 2, MPI_INT, 0, TAG_TASK, MPI_COMM_WORLD);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    total_time = MPI_Wtime() - t_start;

    if (rank == 0) {
        double utilization = (total_time > 0) ? (busy_time / total_time) * 100.0 : 0.0;
        printf("  [Batching] CPU utilization: %.2f%% productive, %.2f%% busy-waiting\n",
               utilization, 100.0 - utilization);
    }

    return total_time;
}

int main(int argc, char *argv[]) {
    int rank, P;
    int i;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    // each non-root process generates K random tasks
    Task *local_tasks = (Task *)malloc(K * sizeof(Task));
    srand(rank * 9999 + 42);
    for (i = 0; i < K; i++) {
        local_tasks[i].priority = rand() % 1000;  // random priority 0-999
        local_tasks[i].payload = rank * 1000 + i;  // unique payload per task
    }

    // three separate heaps for three methods (so results dont mix)
    MinHeap heap1 = {.size = 0};
    MinHeap heap2 = {.size = 0};
    MinHeap heap3 = {.size = 0};

    // ==================== RUN ALL THREE METHODS ====================
    double t_blocking = blocking_collect(rank, P, local_tasks, &heap1);

    MPI_Barrier(MPI_COMM_WORLD);

    double t_polling = nonblocking_polling(rank, P, local_tasks, &heap2);

    MPI_Barrier(MPI_COMM_WORLD);

    double t_batching = nonblocking_batching(rank, P, local_tasks, &heap3);

    // ==================== PRINT SORTED PRIORITY LIST ====================
    if (rank == 0) {
        printf("\n============================================\n");
        printf("  Final Globally Sorted Priority List\n");
        printf("  (from heap3 - batching method)\n");
        printf("============================================\n");

        // print first 20 tasks to keep output manageable
        int print_count = (heap3.size < 20) ? heap3.size : 20;
        printf("  Showing top %d of %d tasks:\n", print_count, heap3.size);
        printf("  %-10s %-10s\n", "Priority", "Payload");
        printf("  --------------------\n");

        MinHeap temp_heap = heap3;  // copy so we can pop without losing data
        for (i = 0; i < print_count; i++) {
            Task t = heap_pop(&temp_heap);
            printf("  %-10d %-10d\n", t.priority, t.payload);
        }
        if (heap3.size > 20) {
            printf("  ... and %d more tasks\n", heap3.size - 20);
        }

        // ==================== THROUGHPUT COMPARISON ====================
        printf("\n============================================\n");
        printf("  Throughput Statistics (P=%d, K=%d)\n", P, K);
        printf("============================================\n");

        int total_tasks = (P - 1) * K;
        printf("  Total tasks collected: %d\n\n", total_tasks);
        printf("  %-25s %12s %12s\n", "Method", "Time (sec)", "Tasks/sec");
        printf("  ------------------------------------------------\n");
        printf("  %-25s %12.6f %12.1f\n", "Blocking",
               t_blocking, total_tasks / (t_blocking > 0 ? t_blocking : 1e-9));
        printf("  %-25s %12.6f %12.1f\n", "Non-blocking (polling)",
               t_polling, total_tasks / (t_polling > 0 ? t_polling : 1e-9));
        printf("  %-25s %12.6f %12.1f\n", "Non-blocking (batching)",
               t_batching, total_tasks / (t_batching > 0 ? t_batching : 1e-9));
        printf("============================================\n");
    }

    // cleanup
    free(local_tasks);

    MPI_Finalize();
    return 0;
}
