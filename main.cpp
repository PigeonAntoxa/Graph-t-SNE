// main.cpp -- sequential driver: reads graph, Y0, ref; computes the gradient pieces; prints times and errors.
// usage: ./tsne_seq data/k49_norm_10NN [L]
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include "tsne_core.h"
extern "C" {
#include "data.h"
}

static double now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
// max|x - ref| / max|ref|
static double relmax(const double* x, const double* r, size_t m) {
  double num = 0, den = 0;
  for (size_t i = 0; i < m; i++) { num = std::max(num, std::fabs(x[i]-r[i])); den = std::max(den, std::fabs(r[i])); }
  return num/den;
}

int main(int argc, char** argv) {
  const char* base = argc > 1 ? argv[1] : "data/k49_norm_10NN";
  int L = argc > 2 ? atoi(argv[2]) : 7;

  graph_t W; state_t S; ref_t R;
  int r1 = read_graph(base, &W), r2 = read_state(base, &S), r3 = read_ref(base, &R);
  printf("read rc = %d %d %d; n = %ld nnz = %ld\n", r1, r2, r3, (long)W.n, (long)W.nnz);
  if (W.n != S.n || W.n != R.n) { fprintf(stderr, "size mismatch\n"); return 1; }

  Graph G; G.n = (int)W.n;
  G.rp.assign(W.colptr, W.colptr + W.n + 1);
  G.ci.assign(W.row, W.row + W.nnz);               // int64 -> int
  G.w.assign(W.val, W.val + W.nnz);
  for (int i = 0; i < G.n; i++)                      // compute_P needs sorted columns
    if (!std::is_sorted(G.ci.begin()+G.rp[i], G.ci.begin()+G.rp[i+1])) { fprintf(stderr, "unsorted row %d\n", i); return 1; }

  int n = G.n; double u = S.u, theta = S.theta;
  std::vector<double> beta, P(0), Fa(2*(size_t)n), Fr(2*(size_t)n), grad(2*(size_t)n);
  Tree T;

  double t0 = now(); compute_P(G, u, beta, P);                       double t1 = now();
  attraction(G, P, S.Y0, Fa.data());                                  double t2 = now();
  build_tree(S.Y0, n, L, T);                                          double t3 = now();
  double Z = repulsion(T, n, theta, Fr.data());                       double t4 = now();
  for (int i = 0; i < 2*n; i++) grad[i] = 4.0*(Fa[i] - Fr[i]);

  printf("times [s]: P %.4f | attr %.4f | build+COM %.4f | walk %.4f   (L=%d)\n", t1-t0, t2-t1, t3-t2, t4-t3, L);
  double eb = 0; for (int i = 0; i < n; i++) eb = std::max(eb, std::fabs(beta[i]-R.beta[i]));
  printf("beta   max abs diff : %.3e   (beta[0]=%.5f, ref %.5f)\n", eb, beta[0], R.beta[0]);
  printf("Fattr  rel max err  : %.3e   (F[0]=%.5e,%.5e  ref %.5e,%.5e)\n",
         relmax(Fa.data(), R.Fattr, 2*(size_t)n), Fa[0], Fa[1], R.Fattr[0], R.Fattr[1]);
  printf("Frep   rel max err  : %.3e   (F[0]=%.5e,%.5e  ref %.5e,%.5e)\n",
         relmax(Fr.data(), R.Frep, 2*(size_t)n), Fr[0], Fr[1], R.Frep[0], R.Frep[1]);
  printf("Z      rel err      : %.3e   (Z=%.6e, ref %.6e)\n", std::fabs(Z-R.Z)/R.Z, Z, R.Z);
  free_graph(&W);
  return 0;
}
