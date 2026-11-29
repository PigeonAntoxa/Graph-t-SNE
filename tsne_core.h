#pragma once
// tsne_core.h -- Homework 1 (PDS 2026): P, attraction, quadtree, Barnes-Hut. Parallelism comes from pfor (par.h).
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include "par.h"

struct Graph { int n; std::vector<int64_t> rp; std::vector<int> ci; std::vector<double> w; }; // CSR, columns sorted

// ---------- Phase 1: beta and P ----------
// (a) beta_i by bisection, rows are independent  (b) symmetrize p_ij = (p_{j|i}+p_{i|j})/(2n)
void compute_P(const Graph& G, double u, std::vector<double>& beta, std::vector<double>& P) {
  int n = G.n; int64_t nnz = G.rp[n];
  std::vector<double> pc(nnz);                       // p_{j|i}
  beta.assign(n, 0.0);
  pfor(n, 64, [&](int64_t lo, int64_t hi) {
    std::vector<double> t;
    for (int64_t i = lo; i < hi; i++) {
      int64_t a = G.rp[i]; int d = (int)(G.rp[i+1] - a);
      double wmax = 0; for (int k = 0; k < d; k++) wmax = std::max(wmax, G.w[a+k]);
      t.resize(d); bool equal = true;
      for (int k = 0; k < d; k++) { t[k] = std::log(G.w[a+k]/wmax); if (t[k] != 0) equal = false; }
      if (d <= u || equal) { for (int k = 0; k < d; k++) pc[a+k] = 1.0/d; continue; }  // beta = 0
      double target = std::log(u), lo_b = 0, hi_b = INFINITY, b = 1;
      for (int it = 0; it < 200; it++) {
        double S = 0, T = 0;
        for (int k = 0; k < d; k++) { double e = std::exp(b*t[k]); S += e; T += e*t[k]; }
        double H = std::log(S) - b*T/S;              // entropy, decreasing in b
        if (std::fabs(H - target) < 1e-5) break;
        if (H > target) { lo_b = b; b = std::isinf(hi_b) ? 2*b : 0.5*(lo_b+hi_b); }
        else            { hi_b = b; b = 0.5*(lo_b+hi_b); }
      }
      beta[i] = b;
      double S = 0; for (int k = 0; k < d; k++) { pc[a+k] = std::exp(b*t[k]); S += pc[a+k]; }
      for (int k = 0; k < d; k++) pc[a+k] /= S;
    }
  });
  P.resize(nnz);
  pfor(n, 256, [&](int64_t lo, int64_t hi) {
    for (int64_t i = lo; i < hi; i++)
      for (int64_t e = G.rp[i]; e < G.rp[i+1]; e++) {
        int j = G.ci[e];
        int64_t e2 = std::lower_bound(G.ci.begin()+G.rp[j], G.ci.begin()+G.rp[j+1], (int)i) - G.ci.begin();
        P[e] = (pc[e] + pc[e2]) / (2.0*n);
      }
  });
}

// ---------- Phase 2: attraction (Y interleaved x0,y0,x1,y1,...). Row i writes only Fa[2i..2i+1]: no races ----------
void attraction(const Graph& G, const std::vector<double>& P, const double* Y, double* Fa) {
  pfor(G.n, 256, [&](int64_t lo, int64_t hi) {
    for (int64_t i = lo; i < hi; i++) {
      double xi = Y[2*i], yi = Y[2*i+1], fx = 0, fy = 0;
      for (int64_t e = G.rp[i]; e < G.rp[i+1]; e++) {
        int j = G.ci[e];
        double dx = xi - Y[2*j], dy = yi - Y[2*j+1];
        double q = P[e] / (1.0 + dx*dx + dy*dy);
        fx += q*dx; fy += q*dy;
      }
      Fa[2*i] = fx; Fa[2*i+1] = fy;
    }
  });
}

// ---------- Phase 3: fixed-depth quadtree, leaves in Morton order ----------
static inline uint32_t spread(uint32_t x) {
  x &= 0xFFFF; x = (x|(x<<8))&0x00FF00FF; x = (x|(x<<4))&0x0F0F0F0F;
  x = (x|(x<<2))&0x33333333; x = (x|(x<<1))&0x55555555; return x;
}
struct Tree {
  int L = 0; double x0 = 0, y0 = 0, S = 1;
  std::vector<std::vector<int>> cnt;                 // cnt[l][k]: points in cell k of level l (children of k: 4k..4k+3)
  std::vector<std::vector<double>> sx, sy;           // coordinate sums (center of mass = sum/cnt)
  std::vector<int> start, perm;                      // leaf offsets; sorted position -> original index
  std::vector<double> Ys, diag2;
  double t_build = 0, t_com = 0;                     // seconds: tree build / centers of mass
};
void build_tree(const double* Y, int n, int L, Tree& T) {
  double ta = wtime();
  T.L = L;
  const int64_t CH = 4096, nc = (n + CH - 1) / CH;
  std::vector<double> pm(4*nc);                      // bounding box: per-chunk partial results, then a tiny reduction
  pfor(n, CH, [&](int64_t lo, int64_t hi) {
    double a = 1e300, b = 1e300, c = -1e300, d = -1e300;
    for (int64_t i = lo; i < hi; i++) {
      a = std::min(a, Y[2*i]); c = std::max(c, Y[2*i]); b = std::min(b, Y[2*i+1]); d = std::max(d, Y[2*i+1]);
    }
    int64_t k = lo / CH; pm[4*k] = a; pm[4*k+1] = b; pm[4*k+2] = c; pm[4*k+3] = d;
  });
  double mnx = 1e300, mny = 1e300, mxx = -1e300, mxy = -1e300;
  for (int64_t k = 0; k < nc; k++) {
    mnx = std::min(mnx, pm[4*k]); mny = std::min(mny, pm[4*k+1]); mxx = std::max(mxx, pm[4*k+2]); mxy = std::max(mxy, pm[4*k+3]);
  }
  T.x0 = mnx; T.y0 = mny;
  T.S = std::max(mxx-mnx, mxy-mny) * (1 + 1e-9); if (T.S <= 0) T.S = 1;
  int side = 1 << L; size_t nleaf = (size_t)1 << (2*L);
  std::vector<uint32_t> key(n);
  pfor(n, CH, [&](int64_t lo, int64_t hi) {          // leaf id of every point (Morton code)
    for (int64_t i = lo; i < hi; i++) {
      int ix = std::min(side-1, (int)((Y[2*i]   - T.x0)/T.S*side));
      int iy = std::min(side-1, (int)((Y[2*i+1] - T.y0)/T.S*side));
      key[i] = spread(ix) | (spread(iy) << 1);
    }
  });
  std::vector<int> cntv(nleaf, 0);                   // counting sort: histogram (atomic increments)
  pfor(n, CH, [&](int64_t lo, int64_t hi) {
    for (int64_t i = lo; i < hi; i++) __atomic_fetch_add(&cntv[key[i]], 1, __ATOMIC_RELAXED);
  });
  T.start.assign(nleaf+1, 0);                        // prefix sum over 4^L leaves (sequential, small)
  for (size_t k = 0; k < nleaf; k++) T.start[k+1] = T.start[k] + cntv[k];
  std::vector<int> pos(T.start.begin(), T.start.end()-1);
  T.perm.resize(n);
  pfor(n, CH, [&](int64_t lo, int64_t hi) {          // scatter (atomic slot reservation)
    for (int64_t i = lo; i < hi; i++) { int p = __atomic_fetch_add(&pos[key[i]], 1, __ATOMIC_RELAXED); T.perm[p] = (int)i; }
  });
  pfor((int64_t)nleaf, 1024, [&](int64_t lo, int64_t hi) {   // sort inside leaves => same order in every run => deterministic sums
    for (int64_t k = lo; k < hi; k++)
      if (T.start[k+1] - T.start[k] > 1) std::sort(T.perm.begin()+T.start[k], T.perm.begin()+T.start[k+1]);
  });
  T.Ys.resize(2*(size_t)n);
  pfor(n, CH, [&](int64_t lo, int64_t hi) {
    for (int64_t p = lo; p < hi; p++) { int i = T.perm[p]; T.Ys[2*p] = Y[2*i]; T.Ys[2*p+1] = Y[2*i+1]; }
  });
  double tb = wtime(); T.t_build = tb - ta;

  T.cnt.assign(L+1, {}); T.sx.assign(L+1, {}); T.sy.assign(L+1, {});     // centers of mass
  T.cnt[L].resize(nleaf); T.sx[L].resize(nleaf); T.sy[L].resize(nleaf);
  pfor((int64_t)nleaf, 1024, [&](int64_t lo, int64_t hi) {
    for (int64_t k = lo; k < hi; k++) {
      double a = 0, b = 0;
      for (int p = T.start[k]; p < T.start[k+1]; p++) { a += T.Ys[2*p]; b += T.Ys[2*p+1]; }
      T.cnt[L][k] = T.start[k+1] - T.start[k]; T.sx[L][k] = a; T.sy[L][k] = b;
    }
  });
  for (int l = L-1; l >= 0; l--) {                   // bottom-up, level by level
    size_t m = (size_t)1 << (2*l);
    T.cnt[l].resize(m); T.sx[l].resize(m); T.sy[l].resize(m);
    pfor((int64_t)m, 1024, [&](int64_t lo, int64_t hi) {
      for (int64_t k = lo; k < hi; k++) {
        int c = 0; double a = 0, b = 0;
        for (int q = 0; q < 4; q++) { c += T.cnt[l+1][4*k+q]; a += T.sx[l+1][4*k+q]; b += T.sy[l+1][4*k+q]; }
        T.cnt[l][k] = c; T.sx[l][k] = a; T.sy[l][k] = b;
      }
    });
  }
  T.diag2.resize(L+1);
  for (int l = 0; l <= L; l++) { double s = T.S/(double)(1<<l); T.diag2[l] = 2*s*s; }
  T.t_com = wtime() - tb;
}

// ---------- Phase 4: Barnes-Hut walk ----------
static void walk(const Tree& T, int l, uint32_t k, int p, double xi, double yi,
                 double theta2, double& fx, double& fy, double& z) {
  int c = T.cnt[l][k]; if (!c) return;
  double dx = xi - T.sx[l][k]/c, dy = yi - T.sy[l][k]/c, d2 = dx*dx + dy*dy;
  if (T.diag2[l] < theta2*d2) {                      // accept the whole cell
    double q = 1.0/(1.0 + d2); z += c*q; double m = c*q*q; fx += m*dx; fy += m*dy; return;
  }
  if (l == T.L) {                                    // leaf: point by point
    for (int s = T.start[k]; s < T.start[k+1]; s++) {
      if (s == p) continue;                          // skip self (sorted index)
      double ex = xi - T.Ys[2*s], ey = yi - T.Ys[2*s+1];
      double q = 1.0/(1.0 + ex*ex + ey*ey); z += q; fx += q*q*ex; fy += q*q*ey;
    }
    return;
  }
  for (uint32_t c4 = 0; c4 < 4; c4++) walk(T, l+1, 4*k+c4, p, xi, yi, theta2, fx, fy, z);
}
// Frep is normalized (divided by Z); returns Z. Per-point z_i summed in fixed order => same Z in every backend.
double repulsion(const Tree& T, int n, double theta, double* Frep) {
  std::vector<double> zi(n);
  double th2 = theta*theta;
  pfor(n, 64, [&](int64_t lo, int64_t hi) {          // each point is independent; writes only its own slots
    for (int64_t p = lo; p < hi; p++) {
      double fx = 0, fy = 0, z = 0;
      walk(T, 0, 0, (int)p, T.Ys[2*p], T.Ys[2*p+1], th2, fx, fy, z);
      int i = T.perm[p]; Frep[2*i] = fx; Frep[2*i+1] = fy; zi[i] = z;
    }
  });
  double Z = 0; for (int i = 0; i < n; i++) Z += zi[i];
  pfor(2*(int64_t)n, 4096, [&](int64_t lo, int64_t hi) { for (int64_t i = lo; i < hi; i++) Frep[i] /= Z; });
  return Z;
}

// Exact O(n^2) repulsion (for the Barnes-Hut vs direct comparison). Normalized like repulsion().
double repulsion_direct(const double* Y, int n, double* Frep) {
  std::vector<double> zi(n);
  pfor(n, 16, [&](int64_t lo, int64_t hi) {
    for (int64_t i = lo; i < hi; i++) {
      double xi = Y[2*i], yi = Y[2*i+1], fx = 0, fy = 0, z = 0;
      for (int j = 0; j < n; j++) {
        if (j == i) continue;
        double dx = xi - Y[2*j], dy = yi - Y[2*j+1];
        double q = 1.0/(1.0 + dx*dx + dy*dy); z += q; fx += q*q*dx; fy += q*q*dy;
      }
      Frep[2*i] = fx; Frep[2*i+1] = fy; zi[i] = z;
    }
  });
  double Z = 0; for (int i = 0; i < n; i++) Z += zi[i];
  for (int i = 0; i < 2*n; i++) Frep[i] /= Z;
  return Z;
}
// gradient = 4 * (Fa - Frep)
