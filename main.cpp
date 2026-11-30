// main.cpp -- driver for all backends.   usage: ./tsne_<backend> data/<graph> [L=7] [reps=1] [direct|cross]
// Prints per-phase times as CSV lines ("CSV,..."), errors against the reference, and saves beta/Fattr/Frep/Z to out/.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <random>
#include <numeric>
#include "tsne_core.h"
extern "C" {
#include "data.h"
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
  int reps = argc > 3 ? atoi(argv[3]) : 1;
  bool direct = argc > 4 && !strcmp(argv[4], "direct");
  bool cross  = argc > 4 && !strcmp(argv[4], "cross");   // BH vs direct on random subsets of Y0 (find the crossover n)
  std::string name = base; { size_t s = name.rfind('/'); if (s != std::string::npos) name = name.substr(s+1); }

  graph_t W; state_t S; ref_t R;
  int r1 = read_graph(base, &W), r2 = read_state(base, &S), r3 = read_ref(base, &R);
  if (r1 || r2 || r3) { fprintf(stderr, "read failed (%d %d %d)\n", r1, r2, r3); return 1; }
  if (W.n != S.n || W.n != R.n) { fprintf(stderr, "size mismatch\n"); return 1; }

  Graph G; G.n = (int)W.n;
  G.rp.assign(W.colptr, W.colptr + W.n + 1);
  G.ci.assign(W.row, W.row + W.nnz);                 // int64 -> int
  G.w.assign(W.val, W.val + W.nnz);
  for (int i = 0; i < G.n; i++)                      // compute_P needs sorted columns
    if (!std::is_sorted(G.ci.begin()+G.rp[i], G.ci.begin()+G.rp[i+1])) { fprintf(stderr, "unsorted row %d\n", i); return 1; }

  int n = G.n; double u = S.u, theta = S.theta;
  printf("%s: n=%d nnz=%ld u=%g theta=%g | backend=%s threads=%d L=%d\n", name.c_str(), n, (long)W.nnz, u, theta, PAR_NAME, par_threads(), L);
  std::vector<double> beta, P, Fa(2*(size_t)n), Fr(2*(size_t)n);
  double Z = 0;
  for (int rep = 0; rep < reps; rep++) {
    Tree T;
    double t0 = wtime(); compute_P(G, u, beta, P);
    double t1 = wtime(); attraction(G, P, S.Y0, Fa.data());
    double t2 = wtime(); build_tree(S.Y0, n, L, T);
    double t3 = wtime(); Z = repulsion(T, n, theta, Fr.data());
    double t4 = wtime();
    printf("CSV,%s,%s,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", name.c_str(), PAR_NAME, par_threads(), L, rep,
           t1-t0, t2-t1, T.t_build, T.t_com, t4-t3);
  }
  // header of the CSV columns: graph,backend,threads,L,rep,t_P,t_attr,t_build,t_com,t_walk

  double eb = 0; for (int i = 0; i < n; i++) eb = std::max(eb, std::fabs(beta[i]-R.beta[i]));
  printf("beta  max abs diff: %.3e | Fattr rel max err: %.3e | Frep rel max err: %.3e | Z rel err: %.3e\n",
         eb, relmax(Fa.data(), R.Fattr, 2*(size_t)n), relmax(Fr.data(), R.Frep, 2*(size_t)n), std::fabs(Z-R.Z)/R.Z);

  if (direct) {
    std::vector<double> Fd(2*(size_t)n);
    double t0 = wtime(); double Zd = repulsion_direct(S.Y0, n, Fd.data()); double t1 = wtime();
    printf("CSV_DIRECT,%s,%s,%d,%.6f\n", name.c_str(), PAR_NAME, par_threads(), t1-t0);
    printf("direct: Frep err vs ref %.3e | BH vs direct: Frep %.3e, Z %.3e\n",
           relmax(Fd.data(), R.Frep, 2*(size_t)n), relmax(Fr.data(), Fd.data(), 2*(size_t)n), std::fabs(Z-Zd)/Zd);
  }

  if (cross) {
    std::vector<int> idx(n); std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(1); std::shuffle(idx.begin(), idx.end(), rng);
    for (int ns = n; ns >= 64; ns /= 2) {
      std::vector<double> Ysub(2*(size_t)ns), F1(2*(size_t)ns);
      for (int i = 0; i < ns; i++) { Ysub[2*i] = S.Y0[2*idx[i]]; Ysub[2*i+1] = S.Y0[2*idx[i]+1]; }
      int Ls = std::max(1, (int)std::lround(std::log((double)ns/8.0)/std::log(4.0)));   // ~8 points per leaf
      int r = ns > 8000 ? 1 : 5;
      double tb = 1e300, td = 1e300;
      for (int k = 0; k < r; k++) {
        Tree T; double a = wtime(); build_tree(Ysub.data(), ns, Ls, T); repulsion(T, ns, theta, F1.data()); tb = std::min(tb, wtime()-a);
        a = wtime(); repulsion_direct(Ysub.data(), ns, F1.data()); td = std::min(td, wtime()-a);
      }
      printf("CSV_CROSS,%s,%s,%d,%d,%d,%.6f,%.6f\n", name.c_str(), PAR_NAME, par_threads(), ns, Ls, tb, td);
    }
  }

  { // save results (binary: int64 n, double Z, then beta[n], Fattr[2n], Frep[2n] normalized by Z)
    if (system("mkdir -p out")) {}
    std::string fn = "out/" + name + "." + PAR_NAME + ".bin";
    FILE* f = fopen(fn.c_str(), "wb");
    if (f) {
      int64_t nn = n; fwrite(&nn, 8, 1, f); fwrite(&Z, 8, 1, f);
      fwrite(beta.data(), 8, n, f); fwrite(Fa.data(), 8, 2*(size_t)n, f); fwrite(Fr.data(), 8, 2*(size_t)n, f); fclose(f);
    }
  }
  free_graph(&W);
  return 0;
}
