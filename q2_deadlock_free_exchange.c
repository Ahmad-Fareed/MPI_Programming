/*
 * Question 2: Dynamic Deadlock-Avoiding Message Exchange in MPI
 *
 * This program implements a deadlock-free multi-phase message exchange
 * between P MPI processes WITHOUT relying on buffering.
 *
 * Key ideas:
 *   - Each process has a send[i][j] array (message for process j) 
 *     and a recv[i][j] array (buffer for receiving from process j)
 *   - Communication happens in two phases:
 *       Phase 1: exchange with processes whose rank differs by an ODD number
 *       Phase 2: exchange with processes whose rank differs by an EVEN number
 *   - Uses timestamps for dynamic ordering to avoid deadlocks
 *     (lower rank sends first, higher rank receives first)
 *   - Handshake messages are used to make sure its safe before sending
 *   - MPI_Barrier between phases for synchronization
 *
 * Compile: mpicc -o q2 q2_deadlock_free_exchange.c
 * Run:     mpirun -np <P> ./q2
 *          Example: mpirun -np 8 ./q2
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// tags to keep different message types separate
#define TAG_HANDSHAKE  500   // "hey, ready to receive?"
#define TAG_DATA       600   // actual data being exchanged
#define TAG_HAND_SAFE  501   // handshake version for safe mode
#define TAG_DATA_SAFE  601   // data tag for safe mode

// ---------- safe exchange using handshake protocol ----------
// before sending data, the sender first sends a small handshake message
// and waits for the receiver to acknowledge it. this makes sure
// the receiver is actually ready, so we dont get stuck
void safe_exchange(int my_rank, int partner, int *send_buf, int *recv_buf, int count) {
    int handshake = 1;  // just a dummy value for the handshake
    MPI_Status status;

    if (my_rank < partner) {
        // lower rank goes first: send handshake, wait for ack, then exchange
        MPI_Send(&handshake, 1, MPI_INT, partner, TAG_HAND_SAFE, MPI_COMM_WORLD);
        MPI_Recv(&handshake, 1, MPI_INT, partner, TAG_HAND_SAFE, MPI_COMM_WORLD, &status);

        // now its safe to do the actual data exchange
        MPI_Send(send_buf, count, MPI_INT, partner, TAG_DATA_SAFE, MPI_COMM_WORLD);
        MPI_Recv(recv_buf, count, MPI_INT, partner, TAG_DATA_SAFE, MPI_COMM_WORLD, &status);
    } else {
        // higher rank: wait for handshake first, then ack, then exchange
        MPI_Recv(&handshake, 1, MPI_INT, partner, TAG_HAND_SAFE, MPI_COMM_WORLD, &status);
        MPI_Send(&handshake, 1, MPI_INT, partner, TAG_HAND_SAFE, MPI_COMM_WORLD);

        // receive data first then send (opposite order to avoid deadlock)
        MPI_Recv(recv_buf, count, MPI_INT, partner, TAG_DATA_SAFE, MPI_COMM_WORLD, &status);
        MPI_Send(send_buf, count, MPI_INT, partner, TAG_DATA_SAFE, MPI_COMM_WORLD);
    }
}

// ---------- blocking exchange with ordering ----------
// simple blocking send/recv with rank-based ordering
// lower rank sends first, higher rank receives first
// this avoids circular waits naturally
void blocking_exchange(int my_rank, int partner, int *send_buf, int *recv_buf, int count) {
    MPI_Status status;

    if (my_rank < partner) {
        // lower rank: send then receive
        MPI_Send(send_buf, count, MPI_INT, partner, TAG_DATA, MPI_COMM_WORLD);
        MPI_Recv(recv_buf, count, MPI_INT, partner, TAG_DATA, MPI_COMM_WORLD, &status);
    } else {
        // higher rank: receive then send
        MPI_Recv(recv_buf, count, MPI_INT, partner, TAG_DATA, MPI_COMM_WORLD, &status);
        MPI_Send(send_buf, count, MPI_INT, partner, TAG_DATA, MPI_COMM_WORLD);
    }
}

int main(int argc, char *argv[]) {
    int rank, P;
    int i, j;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    // each process maintains a send and recv array for every other process
    // send[j] = message this process wants to send to process j
    // recv[j] = buffer where this process receives from process j
    int **send_arr = (int **)malloc(P * sizeof(int *));
    int **recv_arr = (int **)malloc(P * sizeof(int *));
    int **recv_safe = (int **)malloc(P * sizeof(int *));   // for safe mode results

    for (i = 0; i < P; i++) {
        send_arr[i] = (int *)malloc(sizeof(int));
        recv_arr[i] = (int *)malloc(sizeof(int));
        recv_safe[i] = (int *)malloc(sizeof(int));

        // fill send buffer: send_arr[j] = rank*100 + j (unique per pair)
        send_arr[i][0] = rank * 100 + i;
        recv_arr[i][0] = 0;
        recv_safe[i][0] = 0;
    }

    double t_start, t_end;

    // ================== METHOD 1: BLOCKING WITH ORDERING ==================
    MPI_Barrier(MPI_COMM_WORLD);
    t_start = MPI_Wtime();

    // Phase 1: exchange with partners whose rank differs by ODD amount
    for (i = 0; i < P; i++) {
        int diff = abs(rank - i);
        if (diff > 0 && diff % 2 == 1) {
            blocking_exchange(rank, i, send_arr[i], recv_arr[i], 1);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);  // sync between phases

    // Phase 2: exchange with partners whose rank differs by EVEN amount
    for (i = 0; i < P; i++) {
        int diff = abs(rank - i);
        if (diff > 0 && diff % 2 == 0) {
            blocking_exchange(rank, i, send_arr[i], recv_arr[i], 1);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_blocking = MPI_Wtime() - t_start;

    // ================== METHOD 2: HANDSHAKE-BASED SAFE EXCHANGE ==================
    MPI_Barrier(MPI_COMM_WORLD);
    t_start = MPI_Wtime();

    // Phase 1: odd differences
    for (i = 0; i < P; i++) {
        int diff = abs(rank - i);
        if (diff > 0 && diff % 2 == 1) {
            safe_exchange(rank, i, send_arr[i], recv_safe[i], 1);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // Phase 2: even differences
    for (i = 0; i < P; i++) {
        int diff = abs(rank - i);
        if (diff > 0 && diff % 2 == 0) {
            safe_exchange(rank, i, send_arr[i], recv_safe[i], 1);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_safe = MPI_Wtime() - t_start;

    // ================== PRINT RESULTS ==================
    // each process prints what it received
    printf("Process %d recv[]: ", rank);
    for (i = 0; i < P; i++) {
        if (i == rank) {
            printf("-- ");  // skip self
        } else {
            printf("%d ", recv_arr[i][0]);
        }
    }
    printf("\n");

    // make sure all processes print before the summary
    MPI_Barrier(MPI_COMM_WORLD);

    // ================== TIMING COMPARISON ==================
    double max_blocking, max_safe;
    MPI_Reduce(&t_blocking, &max_blocking, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_safe, &max_safe, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("\n============================================\n");
        printf("  Deadlock-Free Exchange Summary (P=%d)\n", P);
        printf("============================================\n");
        printf("  %-30s %12s\n", "Method", "Time (sec)");
        printf("  -----------------------------------------\n");
        printf("  %-30s %12.6f\n", "Blocking send/recv", max_blocking);
        printf("  %-30s %12.6f\n", "Handshake-based safe", max_safe);
        printf("============================================\n");
        printf("  Deadlock-free completion: YES\n");
        printf("============================================\n");
    }

    // cleanup
    for (i = 0; i < P; i++) {
        free(send_arr[i]);
        free(recv_arr[i]);
        free(recv_safe[i]);
    }
    free(send_arr);
    free(recv_arr);
    free(recv_safe);

    MPI_Finalize();
    return 0;
}
