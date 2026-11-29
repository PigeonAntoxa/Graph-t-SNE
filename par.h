#pragma once
// par.h -- ONE parallel-for, four backends. Pick at compile time:
//   -DPAR_OMP  (OpenMP)   -DPAR_PTHREADS (Pthreads)   -DPAR_CILK (OpenCilk)   default: sequential
// pfor(n, chunk, f): splits [0,n) into chunks of `chunk` elements; chunks are handed to threads
// DYNAMICALLY (a thread takes the next chunk when it is free); f(lo,hi) handles [lo,hi).
// Threads: OMP_NUM_THREADS (omp), NT (pthreads), CILK_NWORKERS (cilk).
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <atomic>
#include <chrono>

static inline double wtime() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

#if defined(PAR_OMP)
#include <omp.h>
#define PAR_NAME "omp"
static inline int par_threads() { return omp_get_max_threads(); }
template <class F> static void pfor(int64_t n, int64_t chunk, F f) {
  int64_t nc = (n + chunk - 1) / chunk;
  #pragma omp parallel for schedule(dynamic, 1)
  for (int64_t c = 0; c < nc; c++) f(c * chunk, std::min(n, (c + 1) * chunk));
}

#elif defined(PAR_PTHREADS)
#include <pthread.h>
#include <unistd.h>
#define PAR_NAME "pthreads"
static inline int par_threads() {
  static int t = [] {
    const char* s = getenv("NT"); int v = s ? atoi(s) : 0;
    if (v < 1) v = (int)sysconf(_SC_NPROCESSORS_ONLN);
    return v < 1 ? 1 : v;
  }();
  return t;
}
template <class F> struct PArgs { F* f; std::atomic<int64_t>* next; int64_t n, chunk; };
template <class F> static void* pworker(void* v) {
  PArgs<F>* a = (PArgs<F>*)v;
  for (;;) {                                         // grab the next chunk from a shared counter
    int64_t lo = a->next->fetch_add(a->chunk);
    if (lo >= a->n) break;
    (*a->f)(lo, std::min(a->n, lo + a->chunk));
  }
  return nullptr;
}
template <class F> static void pfor(int64_t n, int64_t chunk, F f) {
  int T = par_threads();
  if (T <= 1 || n <= chunk) { for (int64_t lo = 0; lo < n; lo += chunk) f(lo, std::min(n, lo + chunk)); return; }
  std::atomic<int64_t> next(0); PArgs<F> a{&f, &next, n, chunk};
  std::vector<pthread_t> th(T - 1);                  // spawn T-1 threads; the caller is the T-th
  for (int t = 0; t < T - 1; t++) pthread_create(&th[t], nullptr, pworker<F>, &a);
  pworker<F>(&a);
  for (int t = 0; t < T - 1; t++) pthread_join(th[t], nullptr);
}

#elif defined(PAR_CILK)
#include <cilk/cilk.h>
#include <cilk/cilk_api.h>
#define PAR_NAME "cilk"
static inline int par_threads() { return __cilkrts_get_nworkers(); }
template <class F> static void pfor(int64_t n, int64_t chunk, F f) {
  int64_t nc = (n + chunk - 1) / chunk;
  #pragma cilk grainsize 1
  cilk_for (int64_t c = 0; c < nc; c++) f(c * chunk, std::min(n, (c + 1) * chunk));
}

#else
#define PAR_NAME "seq"
static inline int par_threads() { return 1; }
template <class F> static void pfor(int64_t n, int64_t chunk, F f) {
  for (int64_t lo = 0; lo < n; lo += chunk) f(lo, std::min(n, lo + chunk));
}
#endif
