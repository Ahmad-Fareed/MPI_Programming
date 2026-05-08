/*
 * Question 1: Hierarchical Tree-Based Broadcast and Reduction on a Large Cluster
 * 
 * This program builds a logical k-ary tree over P processes and implements:
 *   - Tree-based broadcast (root sends data down the tree level by level)
 *   - Tree-based reduction (leaves send data up the tree, summing at each node)
 *   - Naive broadcast (root sends directly to every process one by one)
 *   - Naive reduction (every process sends directly to root)
 * 
 * It then compares performance (wall-clock time) of tree vs naive approaches
 * for varying P and k values.
 *
 * Compile: mpicc -o q1 q1_tree_broadcast_reduce.c -lm
 * Run:     mpirun -np <P> ./q1 <k>
 *          Example: mpirun -np 16 ./q1 4
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// size of the local array each process holds
#define N 1000

// ---------- helper: figure out parent in a k-ary tree ----------
// in a k-ary tree rooted at 'root', the parent of node 'me' is:
//   parent = root + floor((me_relative - 1) / k)
// where me_relative is my position if root is treated as 0
int get_parent(int me, int root, int k, int P) {
    // shift ranks so root becomes 0
    int shifted = (me - root + P) % P;
    if (shifted == 0) return -1;  // root has no parent
    int parent_shifted = (shifted - 1) / k;
    return (parent_shifted + root) % P;
}

// ---------- helper: figure out children in a k-ary tree ----------
// children of node 'me' are at positions: k*shifted+1 ... k*shifted+k
// returns actual count of valid children
int get_children(int me, int root, int k, int P, int *children) {
    int shifted = (me - root + P) % P;
    int count = 0;
    int i;
    for (i = 1; i <= k; i++) {
        int child_shifted = k * shifted + i;
        if (child_shifted < P) {
            children[count] = (child_shifted + root) % P;
            count++;
        }
    }
    return count;
}

// ---------- print the k-ary tree structure ----------
// only root prints this so we see the tree layout in the output
// shows each level of the tree with parent -> children connections
void print_tree(int root, int k, int P) {
    int i, level;
    int children[64];
    int num_children;

    printf("\n============================================\n");
    printf("  %d-ary Tree Structure (P=%d, root=%d)\n", k, P, root);
    printf("============================================\n");

    // print each node and its children
    // go level by level using BFS style
    int *queue = (int *)malloc(P * sizeof(int));
    int front = 0, back = 0;
    int *visited = (int *)calloc(P, sizeof(int));

    queue[back++] = root;
    visited[root] = 1;
    int current_level_end = back;  // tracks where current level ends
    level = 0;

    printf("\n  Level 0 (Root)\n");
    printf("  [%d]\n", root);

    while (front < back) {
        // check if we moved to next level
        if (front == current_level_end) {
            level++;
            current_level_end = back;
            if (front < back) {
                printf("\n  Level %d\n", level);
            }
        }

        int node = queue[front++];
        num_children = get_children(node, root, k, P, children);

        if (num_children > 0) {
            printf("  [%d] -> ", node);
            for (i = 0; i < num_children; i++) {
                printf("[%d] ", children[i]);
                if (!visited[children[i]]) {
                    queue[back++] = children[i];
                    visited[children[i]] = 1;
                }
            }
            printf("\n");
        }
    }

    printf("\n  Total nodes: %d, Fan-out: %d, Depth: %d\n", P, k, level);
    printf("============================================\n\n");

    free(queue);
    free(visited);
}

// ---------- tree-based broadcast ----------
// root sends B array down the tree level by level
// each node receives from parent, then forwards to its children
void tree_broadcast(double *B, int size, int root, int rank, int P, int k) {
    int parent = get_parent(rank, root, k, P);
    int children[64];  // max k children, 64 is more than enough
    int num_children = get_children(rank, root, k, P, children);
    int i;

    // if i'm not the root, receive data from my parent first
    if (rank != root) {
        MPI_Recv(B, size, MPI_DOUBLE, parent, 100, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // now send data to all my children
    for (i = 0; i < num_children; i++) {
        MPI_Send(B, size, MPI_DOUBLE, children[i], 100, MPI_COMM_WORLD);
    }
}

// ---------- tree-based reduction ----------
// leaves send their local data up, each internal node sums children's data with its own
// final sum ends up at root in result array
void tree_reduction(double *local_data, double *result, int size, int root, int rank, int P, int k) {
    int parent = get_parent(rank, root, k, P);
    int children[64];
    int num_children = get_children(rank, root, k, P, children);
    int i, j;

    // start with my own local data
    memcpy(result, local_data, size * sizeof(double));

    // temp buffer to receive children's partial sums
    double *temp = (double *)malloc(size * sizeof(double));

    // receive from each child and add to my running sum
    for (i = 0; i < num_children; i++) {
        MPI_Recv(temp, size, MPI_DOUBLE, children[i], 200, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (j = 0; j < size; j++) {
            result[j] += temp[j];
        }
    }

    // send my accumulated sum to my parent (unless i'm root)
    if (rank != root) {
        MPI_Send(result, size, MPI_DOUBLE, parent, 200, MPI_COMM_WORLD);
    }

    free(temp);
}

// ---------- naive broadcast ----------
// root just sends to every other process one by one (flat/linear)
void naive_broadcast(double *B, int size, int root, int rank, int P) {
    int i;
    if (rank == root) {
        // root sends to everyone
        for (i = 0; i < P; i++) {
            if (i != root) {
                MPI_Send(B, size, MPI_DOUBLE, i, 300, MPI_COMM_WORLD);
            }
        }
    } else {
        // everyone else just receives from root
        MPI_Recv(B, size, MPI_DOUBLE, root, 300, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
}

// ---------- naive reduction ----------
// every process sends its data directly to root, root sums them all up
void naive_reduction(double *local_data, double *result, int size, int root, int rank, int P) {
    int i, j;
    double *temp = (double *)malloc(size * sizeof(double));

    if (rank == root) {
        // start with root's own data
        memcpy(result, local_data, size * sizeof(double));

        // receive from everyone else and accumulate
        for (i = 0; i < P; i++) {
            if (i != root) {
                MPI_Recv(temp, size, MPI_DOUBLE, i, 400, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                for (j = 0; j < size; j++) {
                    result[j] += temp[j];
                }
            }
        }
    } else {
        // non-root processes just send their data to root
        MPI_Send(local_data, size, MPI_DOUBLE, root, 400, MPI_COMM_WORLD);
    }

    free(temp);
}

int main(int argc, char *argv[]) {
    int rank, P;
    int root = 0;
    int k = 2;  // default fan-out is binary tree
    int i;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    // read k from command line if provided
    if (argc > 1) {
        k = atoi(argv[1]);
        if (k < 2) k = 2;  // at least binary
    }

    // print tree structure from root process only
    if (rank == root) {
        print_tree(root, k, P);
    }

    // each process creates a local array filled with random values
    double *A_local = (double *)malloc(N * sizeof(double));
    double *B = (double *)malloc(N * sizeof(double));            // for broadcast
    double *A_sum = (double *)calloc(N, sizeof(double));         // for reduction result
    double *A_sum_naive = (double *)calloc(N, sizeof(double));   // for naive reduction result

    // seed differently for each process so we get different values
    srand(rank * 12345 + 67890);
    for (i = 0; i < N; i++) {
        A_local[i] = (double)(rand() % 1000) / 10.0;
    }

    // root prepares broadcast data
    if (rank == root) {
        for (i = 0; i < N; i++) {
            B[i] = (double)(i + 1);  // simple test data: 1, 2, 3, ...
        }
    }

    // ---------- compute serial sum at root for correctness check ----------
    // gather all local arrays to root and compute the expected sum
    double *all_data = NULL;
    double *serial_sum = NULL;
    if (rank == root) {
        all_data = (double *)malloc(P * N * sizeof(double));
        serial_sum = (double *)calloc(N, sizeof(double));
    }
    MPI_Gather(A_local, N, MPI_DOUBLE, all_data, N, MPI_DOUBLE, root, MPI_COMM_WORLD);
    if (rank == root) {
        int p, j;
        for (p = 0; p < P; p++) {
            for (j = 0; j < N; j++) {
                serial_sum[j] += all_data[p * N + j];
            }
        }
    }

    double t_start, t_end;

    // ==================== TREE BROADCAST ====================
    MPI_Barrier(MPI_COMM_WORLD);
    t_start = MPI_Wtime();
    tree_broadcast(B, N, root, rank, P, k);
    MPI_Barrier(MPI_COMM_WORLD);
    double t_tree_bcast = MPI_Wtime() - t_start;

    // ==================== NAIVE BROADCAST ====================
    // reset B for non-root processes
    if (rank != root) {
        memset(B, 0, N * sizeof(double));
    }
    if (rank == root) {
        for (i = 0; i < N; i++) B[i] = (double)(i + 1);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    t_start = MPI_Wtime();
    naive_broadcast(B, N, root, rank, P);
    MPI_Barrier(MPI_COMM_WORLD);
    double t_naive_bcast = MPI_Wtime() - t_start;

    // ==================== TREE REDUCTION ====================
    MPI_Barrier(MPI_COMM_WORLD);
    t_start = MPI_Wtime();
    tree_reduction(A_local, A_sum, N, root, rank, P, k);
    MPI_Barrier(MPI_COMM_WORLD);
    double t_tree_reduce = MPI_Wtime() - t_start;

    // ==================== NAIVE REDUCTION ====================
    MPI_Barrier(MPI_COMM_WORLD);
    t_start = MPI_Wtime();
    naive_reduction(A_local, A_sum_naive, N, root, rank, P);
    MPI_Barrier(MPI_COMM_WORLD);
    double t_naive_reduce = MPI_Wtime() - t_start;

    // ==================== CORRECTNESS CHECK ====================
    if (rank == root) {
        // check if tree reduction result matches the serial sum
        int correct = 1;
        for (i = 0; i < N; i++) {
            // floating point comparison with small tolerance
            if (fabs(A_sum[i] - serial_sum[i]) > 1e-6) {
                correct = 0;
                break;
            }
        }
        printf("Tree Collectives: %s\n", correct ? "CORRECT" : "INCORRECT");

        // also verify naive reduction
        int naive_correct = 1;
        for (i = 0; i < N; i++) {
            if (fabs(A_sum_naive[i] - serial_sum[i]) > 1e-6) {
                naive_correct = 0;
                break;
            }
        }
        printf("Naive Collectives: %s\n", naive_correct ? "CORRECT" : "INCORRECT");
    }

    // ==================== PERFORMANCE SUMMARY ====================
    // collect max times at root (max across all processes = actual wall time)
    double times[4] = {t_tree_bcast, t_naive_bcast, t_tree_reduce, t_naive_reduce};
    double max_times[4];
    MPI_Reduce(times, max_times, 4, MPI_DOUBLE, MPI_MAX, root, MPI_COMM_WORLD);

    if (rank == root) {
        printf("\n============================================\n");
        printf("  Performance Summary (P=%d, k=%d, N=%d)\n", P, k, N);
        printf("============================================\n");
        printf("  %-25s %12s\n", "Operation", "Time (sec)");
        printf("  -----------------------------------------\n");
        printf("  %-25s %12.6f\n", "Tree Broadcast", max_times[0]);
        printf("  %-25s %12.6f\n", "Naive Broadcast", max_times[1]);
        printf("  %-25s %12.6f\n", "Tree Reduction", max_times[2]);
        printf("  %-25s %12.6f\n", "Naive Reduction", max_times[3]);
        printf("============================================\n");
    }

    // cleanup
    free(A_local);
    free(B);
    free(A_sum);
    free(A_sum_naive);
    if (rank == root) {
        free(all_data);
        free(serial_sum);
    }

    MPI_Finalize();
    return 0;
}
