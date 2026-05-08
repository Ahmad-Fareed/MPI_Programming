# 🚀 PDC Assignment 04 — MPI Programming

> **Parallel & Distributed Computing** | 6th Semester | Roll No: 23F-3008

[![Language](https://img.shields.io/badge/Language-C-blue?style=flat-square&logo=c)](https://en.wikipedia.org/wiki/C_(programming_language))
[![MPI](https://img.shields.io/badge/Framework-MPI-orange?style=flat-square)](https://www.mpi-forum.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey?style=flat-square&logo=windows)](https://www.microsoft.com/)
[![License](https://img.shields.io/badge/License-Academic-green?style=flat-square)](#)

---

## 📋 Overview

This repository contains solutions for **PDC Assignment 04 (Section C — MPI Code)**. All three questions implement advanced MPI concepts including tree-based collectives, deadlock avoidance, and distributed data structures using non-blocking communication.

---

## 📂 Project Structure

```
📦 PDC-Assignment-04-MPI
 ├── 📄 q1_tree_broadcast_reduce.c    → Hierarchical Tree-Based Broadcast & Reduction
 ├── 📄 q2_deadlock_free_exchange.c   → Dynamic Deadlock-Avoiding Message Exchange
 ├── 📄 q3_priority_queue.c           → Concurrent Distributed Priority Queue
 ├── 📄 sal.h                         → MinGW compatibility header for MS-MPI
 ├── 📄 .gitignore
 └── 📄 README.md
```

---

## 📝 Questions & Solutions

### Question 1 — Hierarchical Tree-Based Broadcast & Reduction `[10 Marks]`

<details>
<summary><b>🔍 Click to expand details</b></summary>

#### 💡 What it does
Builds a logical **k-ary tree** over P MPI processes and uses it to perform broadcast and reduction operations. In tree-based broadcast, the root sends data down the tree level by level instead of sending to every process directly. In tree-based reduction, each process sends its local array upward through the tree and partial sums are computed at each level until the final sum reaches the root.

#### ⚙️ Features
- Tree-based broadcast (root → children → grandchildren)
- Tree-based reduction (leaves → parents → root with summing)
- Naive broadcast (root sends to everyone one-by-one)
- Naive reduction (everyone sends directly to root)
- **Visual tree structure** printed in output
- Correctness validation against serial sum
- Performance comparison table

#### ▶️ Run
```bash
mpiexec -n 8 ./q1.exe 4     # 8 processes, 4-ary tree
mpiexec -n 16 ./q1.exe 2    # 16 processes, binary tree
```

#### 📊 Sample Output
```
============================================
  4-ary Tree Structure (P=8, root=0)
============================================

  Level 0 (Root)
  [0]
  [0] -> [1] [2] [3] [4]

  Level 1
  [1] -> [5] [6] [7]

  Total nodes: 8, Fan-out: 4, Depth: 2
============================================

Tree Collectives: CORRECT
Naive Collectives: CORRECT

============================================
  Performance Summary (P=8, k=4, N=1000)
============================================
  Operation                   Time (sec)
  -----------------------------------------
  Tree Broadcast                0.001013
  Naive Broadcast               0.000970
  Tree Reduction                0.000350
  Naive Reduction               0.000349
============================================
```

</details>

---

### Question 2 — Dynamic Deadlock-Avoiding Message Exchange `[10 Marks]`

<details>
<summary><b>🔍 Click to expand details</b></summary>

#### 💡 What it does
Implements a **deadlock-free multi-phase message exchange** protocol between P MPI processes without relying on buffering. Communication is split into two phases — first with processes whose ranks differ by an odd number, then by an even number. Uses rank-based ordering (lower rank sends first) and a handshake protocol to ensure safety.

#### ⚙️ Features
- Two-phase communication schedule (odd/even rank differences)
- Blocking send/recv with rank-based ordering
- Handshake-based safe exchange protocol
- MPI_Barrier synchronization between phases
- Time comparison of both methods

#### ▶️ Run
```bash
mpiexec -n 8 ./q2.exe
mpiexec -n 16 ./q2.exe
```

#### 📊 Sample Output
```
Process 0 recv[]: -- 100 200 300 400 500 600 700
Process 1 recv[]: 1 -- 201 301 401 501 601 701
Process 2 recv[]: 2 102 -- 302 402 502 602 702
...

============================================
  Deadlock-Free Exchange Summary (P=8)
============================================
  Method                           Time (sec)
  -----------------------------------------
  Blocking send/recv                 0.006035
  Handshake-based safe               0.027393
============================================
  Deadlock-free completion: YES
============================================
```

</details>

---

### Question 3 — Concurrent Distributed Priority Queue `[10 Marks]`

<details>
<summary><b>🔍 Click to expand details</b></summary>

#### 💡 What it does
Implements a **lock-free, message-driven priority queue** distributed across P MPI processes. Each worker process generates random tasks with priorities and sends them to the root. The root maintains a **binary min-heap** and inserts tasks as they arrive. Three different collection strategies are compared for throughput and CPU utilization.

#### ⚙️ Features
- Blocking collection (MPI_Recv in a loop)
- Non-blocking with polling (MPI_Irecv + MPI_Test)
- Non-blocking with batching (MPI_Irecv + MPI_Waitsome)
- Binary min-heap for sorted task management
- Software backoff for congestion control
- CPU utilization reporting (productive vs busy-waiting)
- Throughput statistics (tasks/sec)

#### ▶️ Run
```bash
mpiexec -n 8 ./q3.exe
mpiexec -n 16 ./q3.exe
```

#### 📊 Sample Output
```
  [Polling] CPU utilization: 4.58% productive, 95.42% busy-waiting
  [Batching] CPU utilization: 1.45% productive, 98.55% busy-waiting

============================================
  Final Globally Sorted Priority List
============================================
  Showing top 20 of 350 tasks:
  Priority   Payload
  --------------------
  4          6047
  5          1039
  6          3003
  ...

============================================
  Throughput Statistics (P=8, K=50)
============================================
  Total tasks collected: 350

  Method                      Time (sec)    Tasks/sec
  ------------------------------------------------
  Blocking                      0.001140     307098.4
  Non-blocking (polling)        0.001195     292838.0
  Non-blocking (batching)       0.003229     108399.4
============================================
```

</details>

---

## 🛠️ Setup & Compilation

### Prerequisites

| Requirement | Version |
|-------------|---------|
| GCC (MinGW) | 6.3.0+ |
| MS-MPI Runtime | [Download](https://www.microsoft.com/en-us/download/details.aspx?id=105289) |
| MS-MPI SDK | [Download](https://www.microsoft.com/en-us/download/details.aspx?id=105289) |

### Compile

```bash
# Question 1
gcc -o q1.exe q1_tree_broadcast_reduce.c -I. -I"C:\Program Files (x86)\Microsoft SDKs\MPI\Include" -L"C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x86" -lmsmpi -lm

# Question 2
gcc -o q2.exe q2_deadlock_free_exchange.c -I. -I"C:\Program Files (x86)\Microsoft SDKs\MPI\Include" -L"C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x86" -lmsmpi

# Question 3
gcc -o q3.exe q3_priority_queue.c -I. -I"C:\Program Files (x86)\Microsoft SDKs\MPI\Include" -L"C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x86" -lmsmpi
```

> 💡 **Note:** The `sal.h` file in this repo is a MinGW compatibility stub. It's needed because MS-MPI headers reference Visual Studio's `sal.h` which MinGW doesn't include.

### Run

```bash
mpiexec -n <num_processes> .\q1.exe <k>    # k = tree fan-out (2, 4, 8)
mpiexec -n <num_processes> .\q2.exe
mpiexec -n <num_processes> .\q3.exe
```

---

## 🔑 Key MPI Concepts Used

| Concept | Q1 | Q2 | Q3 |
|---------|:--:|:--:|:--:|
| `MPI_Send` / `MPI_Recv` | ✅ | ✅ | ✅ |
| `MPI_Irecv` (Non-blocking) | — | — | ✅ |
| `MPI_Test` (Polling) | — | — | ✅ |
| `MPI_Waitsome` (Batching) | — | — | ✅ |
| `MPI_Barrier` | ✅ | ✅ | ✅ |
| `MPI_Reduce` | ✅ | ✅ | — |
| `MPI_Gather` | ✅ | — | — |
| Tree-based Collectives | ✅ | — | — |
| Deadlock Avoidance | — | ✅ | — |
| Binary Heap | — | — | ✅ |

---

## 👤 Author

**Roll Number:** 23F-3008  
**Course:** Parallel & Distributed Computing  
**Semester:** 6th  
**Assignment:** 04 — Section C (MPI Code)

---

<p align="center">
  <i>⭐ If this helped you, consider giving it a star!</i>
</p>
