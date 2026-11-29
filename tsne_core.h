#pragma once
// tsne_core.h -- sequential reference implementation (Homework 1, PDS 2026)
// Phases: compute_P, attraction, build_tree (+centers of mass), repulsion (Barnes-Hut walk)
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>

struct Graph { int n; std::vector<int64_t> rp; std::vector<int> ci; std::vector<double> w; }; // CSR, columns sorted

// ---------- Phase 1: beta and P ----------
void compute_P(const Graph& G, double u, std::vector<double>& beta, std::vector<double>& P) {
  int n = G.n; int64_t nnz = G.rp[n];
  std::vector<double> pc(nnz);                       // p_{j|i}
  beta.assign(n, 0.0);
  std::vector<double> t;
  for (int i = 0; i < n; i++) {                      // parallel over rows later
    int64_t a = G.rp[i]; int d = (int)(G.rp[i+1] - a);
    double wmax = 0; for (int k = 0; k < d; k++) wmax = std::max(wmax, G.w[a+k]);
    t.resize(d); bool equal = true;
    for (int k = 0; k < d; k++) { t[k] = std::log(G.w[a+k]/wmax); if (t[k] != 0) equal = false; }
    if (d <= u || equal) { for (int k = 0; k < d; k++) pc[a+k] = 1.0/d; continue; }  // beta = 0
    double target = std::log(u), lo = 0, hi = INFINITY, b = 1;
    for (int it = 0; it < 200; it++) {
      double S = 0, T = 0;
      for (int k = 0; k < d; k++) { double e = std::exp(b*t[k]); S += e; T += e*t[k]; }
      double H = std::log(S) - b*T/S;                // entropy, decreasing in b
      if (std::fabs(H - target) < 1e-5) break;
      if (H > target) { lo = b; b = std::isinf(hi) ? 2*b : 0.5*(lo+hi); }
      else            { hi = b; b = 0.5*(lo+hi); }
    }
    beta[i] = b;
    double S = 0; for (int k = 0; k < d; k++) { pc[a+k] = std::exp(b*t[k]); S += pc[a+k]; }
    for (int k = 0; k < d; k++) pc[a+k] /= S;
  }
  P.resize(nnz);                                     // symmetrize: (p_{j|i}+p_{i|j})/(2n)
  for (int i = 0; i < n; i++)
    for (int64_t e = G.rp[i]; e < G.rp[i+1]; e++) {
      int j = G.ci[e];
      int64_t e2 = std::lower_bound(G.ci.begin()+G.rp[j], G.ci.begin()+G.rp[j+1], i) - G.ci.begin();
      P[e] = (pc[e] + pc[e2]) / (2.0*n);
    }
}

// ---------- Phase 2: attraction (Y interleaved x0,y0,x1,y1,...) ----------
void attraction(const Graph& G, const std::vector<double>& P, const double* Y, double* Fa) {
  for (int i = 0; i < G.n; i++) {                    // omp parallel for schedule(dynamic,256) later
    double xi = Y[2*i], yi = Y[2*i+1], fx = 0, fy = 0;
    for (int64_t e = G.rp[i]; e < G.rp[i+1]; e++) {
      int j = G.ci[e];
      double dx = xi - Y[2*j], dy = yi - Y[2*j+1];
      double q = P[e] / (1.0 + dx*dx + dy*dy);
      fx += q*dx; fy += q*dy;
    }
    Fa[2*i] = fx; Fa[2*i+1] = fy;
  }
}

// ---------- Phase 3: fixed-depth quadtree, Morton order ----------
static inline uint32_t spread(uint32_t x) {
  x &= 0xFFFF; x = (x|(x<<8))&0x00FF00FF; x = (x|(x<<4))&0x0F0F0F0F;
  x = (x|(x<<2))&0x33333333; x = (x|(x<<1))&0x55555555; return x;
}
struct Tree {
  int L; double x0, y0, S;
  std::vector<std::vector<int>> cnt;
  std::vector<std::vector<double>> sx, sy;
  std::vector<int> start, perm;                      // leaf offsets; sorted pos -> original index
  std::vector<double> Ys, diag2;
};
void build_tree(const double* Y, int n, int L, Tree& T) {
  T.L = L;
  double mnx = 1e300, mny = 1e300, mxx = -1e300, mxy = -1e300;
  for (int i = 0; i < n; i++) {
    mnx = std::min(mnx, Y[2*i]);   mxx = std::max(mxx, Y[2*i]);
    mny = std::min(mny, Y[2*i+1]); mxy = std::max(mxy, Y[2*i+1]);
  }
  T.x0 = mnx; T.y0 = mny;
  T.S = std::max(mxx-mnx, mxy-mny) * (1 + 1e-9); if (T.S <= 0) T.S = 1;
  int side = 1 << L; size_t nleaf = (size_t)1 << (2*L);
  std::vector<uint32_t> key(n);
  for (int i = 0; i < n; i++) {
    int ix = std::min(side-1, (int)((Y[2*i]   - T.x0)/T.S*side));
    int iy = std::min(side-1, (int)((Y[2*i+1] - T.y0)/T.S*side));
    key[i] = spread(ix) | (spread(iy) << 1);
  }
  T.start.assign(nleaf+1, 0);                        // counting sort by leaf
  for (int i = 0; i < n; i++) T.start[key[i]+1]++;
  for (size_t k = 0; k < nleaf; k++) T.start[k+1] += T.start[k];
  std::vector<int> pos(T.start.begin(), T.start.end()-1);
  T.perm.resize(n); T.Ys.resize(2*(size_t)n);
  for (int i = 0; i < n; i++) {
    int p = pos[key[i]]++; T.perm[p] = i;
    T.Ys[2*p] = Y[2*i]; T.Ys[2*p+1] = Y[2*i+1];
  }
  T.cnt.assign(L+1, {}); T.sx.assign(L+1, {}); T.sy.assign(L+1, {});
  T.cnt[L].resize(nleaf); T.sx[L].assign(nleaf, 0); T.sy[L].assign(nleaf, 0);
  for (size_t k = 0; k < nleaf; k++) {               // leaves
    T.cnt[L][k] = T.start[k+1] - T.start[k];
    for (int p = T.start[k]; p < T.start[k+1]; p++) { T.sx[L][k] += T.Ys[2*p]; T.sy[L][k] += T.Ys[2*p+1]; }
  }
  for (int l = L-1; l >= 0; l--) {                   // centers of mass, bottom-up
    size_t m = (size_t)1 << (2*l);
    T.cnt[l].assign(m, 0); T.sx[l].assign(m, 0); T.sy[l].assign(m, 0);
    for (size_t k = 0; k < m; k++)
      for (int c = 0; c < 4; c++) {
        T.cnt[l][k] += T.cnt[l+1][4*k+c]; T.sx[l][k] += T.sx[l+1][4*k+c]; T.sy[l][k] += T.sy[l+1][4*k+c];
      }
  }
  T.diag2.resize(L+1);
  for (int l = 0; l <= L; l++) { double s = T.S/(double)(1<<l); T.diag2[l] = 2*s*s; }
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
// Frep is normalized (divided by Z); returns Z. Z is summed in fixed order => deterministic.
double repulsion(const Tree& T, int n, double theta, double* Frep) {
  std::vector<double> zi(n);
  for (int p = 0; p < n; p++) {                      // parallel over p; each p writes only its own slots
    double fx = 0, fy = 0, z = 0;
    walk(T, 0, 0, p, T.Ys[2*p], T.Ys[2*p+1], theta*theta, fx, fy, z);
    int i = T.perm[p]; Frep[2*i] = fx; Frep[2*i+1] = fy; zi[i] = z;
  }
  double Z = 0; for (int i = 0; i < n; i++) Z += zi[i];
  for (int i = 0; i < 2*n; i++) Frep[i] /= Z;
  return Z;
}
// gradient = 4 * (Fa - Frep)
