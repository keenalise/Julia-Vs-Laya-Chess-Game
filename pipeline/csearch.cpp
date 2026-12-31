// Fast alpha-beta for fast_search.py. Our own code and evaluation: no Stockfish.
// Built automatically by fast_search.py:  g++ -O3 -march=native -shared -fPIC
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>
typedef uint64_t U64;
enum { P, N, B, R, Q, K, NONE };
static const int MATE = 1000000, INF = 2000000, MAXPLY = 96;
static const int VAL[7] = {100, 320, 330, 500, 900, 0, 0};
#define BIT(s) (1ULL << (s))
static inline int lsb(U64 b) { return __builtin_ctzll(b); }
static inline int msb(U64 b) { return 63 - __builtin_clzll(b); }
static inline int pop(U64 b) { return __builtin_popcountll(b); }

// Same piece-square tables as search.py (rank 8 first, White's view).
static const int PST[6][64] = {
{0,0,0,0,0,0,0,0,50,50,50,50,50,50,50,50,10,10,20,30,30,20,10,10,5,5,10,25,25,10,5,5,0,0,0,20,20,0,0,0,5,-5,-10,0,0,-10,-5,5,5,10,10,-20,-20,10,10,5,0,0,0,0,0,0,0,0},
{-50,-40,-30,-30,-30,-30,-40,-50,-40,-20,0,0,0,0,-20,-40,-30,0,10,15,15,10,0,-30,-30,5,15,20,20,15,5,-30,-30,0,15,20,20,15,0,-30,-30,5,10,15,15,10,5,-30,-40,-20,0,5,5,0,-20,-40,-50,-40,-30,-30,-30,-30,-40,-50},
{-20,-10,-10,-10,-10,-10,-10,-20,-10,0,0,0,0,0,0,-10,-10,0,5,10,10,5,0,-10,-10,5,5,10,10,5,5,-10,-10,0,10,10,10,10,0,-10,-10,10,10,10,10,10,10,-10,-10,5,0,0,0,0,5,-10,-20,-10,-10,-10,-10,-10,-10,-20},
{0,0,0,0,0,0,0,0,5,10,10,10,10,10,10,5,-5,0,0,0,0,0,0,-5,-5,0,0,0,0,0,0,-5,-5,0,0,0,0,0,0,-5,-5,0,0,0,0,0,0,-5,-5,0,0,0,0,0,0,-5,0,0,0,5,5,0,0,0},
{-20,-10,-10,-5,-5,-10,-10,-20,-10,0,0,0,0,0,0,-10,-10,0,5,5,5,5,0,-10,-5,0,5,5,5,5,0,-5,0,0,5,5,5,5,0,-5,-10,5,5,5,5,5,0,-10,-10,0,5,0,0,0,0,-10,-20,-10,-10,-5,-5,-10,-10,-20},
{-30,-40,-40,-50,-50,-40,-40,-30,-30,-40,-40,-50,-50,-40,-40,-30,-30,-40,-40,-50,-50,-40,-40,-30,-30,-40,-40,-50,-50,-40,-40,-30,-20,-30,-30,-40,-40,-30,-30,-20,-10,-20,-20,-20,-20,-20,-20,-10,20,20,0,0,0,0,20,20,20,30,10,0,0,10,30,20}};
static const int PASSED[8] = {0, 5, 10, 20, 40, 70, 120, 0};

static U64 NA[64], KA[64], PA[2][64], RAY[8][64], PASS[2][64];
static U64 Z[2][6][64], ZC[16], ZE[65], ZS;
static int CMASK[64];
static const int DF[8] = {0, 0, 1, -1, 1, -1, 1, -1}, DR[8] = {1, -1, 0, 0, 1, 1, -1, -1};
static const bool UP[8] = {true, false, true, false, true, true, false, false};

static void init() {
  static bool done = false; if (done) return; done = true;
  U64 s = 0x9E3779B97F4A7C15ULL;
  auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s * 0x2545F4914F6CDD1DULL; };
  for (auto &c : Z) for (auto &p : c) for (auto &q : p) q = rnd();
  for (auto &x : ZC) x = rnd();
  for (auto &x : ZE) x = rnd();
  ZE[64] = 0; ZS = rnd();
  int kn[8][2] = {{1,2},{2,1},{-1,2},{-2,1},{1,-2},{2,-1},{-1,-2},{-2,-1}};
  for (int q = 0; q < 64; q++) {
    int f = q & 7, r = q >> 3;
    auto add = [&](U64 &b, int ff, int rr) { if (ff >= 0 && ff < 8 && rr >= 0 && rr < 8) b |= BIT(rr * 8 + ff); };
    for (auto &k : kn) add(NA[q], f + k[0], r + k[1]);
    for (int d = 0; d < 8; d++) {
      add(KA[q], f + DF[d], r + DR[d]);
      for (int i = 1; i < 8; i++) add(RAY[d][q], f + DF[d] * i, r + DR[d] * i);
    }
    add(PA[0][q], f - 1, r + 1); add(PA[0][q], f + 1, r + 1);
    add(PA[1][q], f - 1, r - 1); add(PA[1][q], f + 1, r - 1);
    for (int ff = f - 1; ff <= f + 1; ff++) {
      for (int rr = r + 1; rr < 8; rr++) add(PASS[0][q], ff, rr);
      for (int rr = r - 1; rr >= 0; rr--) add(PASS[1][q], ff, rr);
    }
    CMASK[q] = 15;
  }
  CMASK[4] &= ~3; CMASK[7] &= ~1; CMASK[0] &= ~2;
  CMASK[60] &= ~12; CMASK[63] &= ~4; CMASK[56] &= ~8;
}
static inline U64 slide(int d, int q, U64 occ) {
  U64 a = RAY[d][q], b = a & occ;
  if (b) a ^= RAY[d][UP[d] ? lsb(b) : msb(b)];
  return a;
}
static inline U64 rookA(int q, U64 o) { return slide(0,q,o) | slide(1,q,o) | slide(2,q,o) | slide(3,q,o); }
static inline U64 bishA(int q, U64 o) { return slide(4,q,o) | slide(5,q,o) | slide(6,q,o) | slide(7,q,o); }

struct Move { uint8_t f, t, pr, cap; };       // pr = promotion piece or NONE; cap = captured or NONE
static inline bool same(Move a, Move b) { return a.f == b.f && a.t == b.t && a.pr == b.pr; }
static const Move NOMOVE = {0, 0, NONE, NONE};

struct Board {
  U64 p[2][6], occ[2]; uint8_t sq[64]; int stm, castle, ep, half; U64 key;
  void put(int c, int t, int s) { p[c][t] |= BIT(s); occ[c] |= BIT(s); sq[s] = t; key ^= Z[c][t][s]; }
  void rem(int c, int t, int s) { p[c][t] ^= BIT(s); occ[c] ^= BIT(s); sq[s] = NONE; key ^= Z[c][t][s]; }
  bool attacked(int s, int by) const {
    U64 o = occ[0] | occ[1];
    return (PA[by ^ 1][s] & p[by][P]) || (NA[s] & p[by][N]) || (KA[s] & p[by][K]) ||
           (bishA(s, o) & (p[by][B] | p[by][Q])) || (rookA(s, o) & (p[by][R] | p[by][Q]));
  }
  bool check() const { return attacked(lsb(p[stm][K]), stm ^ 1); }
  bool parse(const std::string &fen) {
    memset(this, 0, sizeof *this); memset(sq, NONE, 64); ep = 64;
    std::istringstream is(fen); std::string a, b, c, e; int h = 0; is >> a >> b >> c >> e >> h;
    int s = 56;
    for (char ch : a) {
      if (ch == '/') s -= 16;
      else if (ch >= '1' && ch <= '8') s += ch - '0';
      else {
        const char *l = "PNBRQKpnbrqk", *x = strchr(l, ch);
        if (!x || s < 0 || s > 63) return false;
        put((x - l) / 6, (x - l) % 6, s++);
      }
    }
    if (!p[0][K] || !p[1][K]) return false;
    stm = b == "b"; if (stm) key ^= ZS;
    for (char ch : c) castle |= ch == 'K' ? 1 : ch == 'Q' ? 2 : ch == 'k' ? 4 : ch == 'q' ? 8 : 0;
    key ^= ZC[castle];
    if (e.size() == 2) setep((e[1] - '1') * 8 + e[0] - 'a');
    half = h; return true;
  }
  void setep(int s) {                          // only when a pawn can actually take
    if (PA[stm ^ 1][s] & p[stm][P]) { ep = s; key ^= ZE[s]; }
  }
  bool make(Move m) {                          // false if it leaves our king in check
    int us = stm, op = us ^ 1, t = sq[m.f];
    key ^= ZE[ep] ^ ZC[castle]; int oep = ep; ep = 64; half++;
    if (sq[m.t] != NONE) { rem(op, sq[m.t], m.t); half = 0; }
    rem(us, t, m.f); put(us, m.pr != NONE ? m.pr : t, m.t);
    if (t == P) {
      half = 0;
      if (m.t == oep && oep != 64) rem(op, P, m.t + (us ? 8 : -8));
    } else if (t == K && abs(m.t - m.f) == 2) {
      int rf = m.t > m.f ? m.f + 3 : m.f - 4, rt = m.t > m.f ? m.f + 1 : m.f - 1;
      rem(us, R, rf); put(us, R, rt);
    }
    castle &= CMASK[m.f] & CMASK[m.t]; key ^= ZC[castle];
    if (attacked(lsb(p[us][K]), op)) return false;
    stm = op; key ^= ZS;
    if (t == P && abs(m.t - m.f) == 16) setep((m.f + m.t) / 2);
    return true;
  }
  void null() { key ^= ZE[ep] ^ ZS; ep = 64; stm ^= 1; half++; }
  int gen(Move *ml, bool caps) const {
    int n = 0, us = stm, op = us ^ 1; U64 o = occ[0] | occ[1], tgt = caps ? occ[op] : ~occ[us];
    auto add = [&](int f, int t) { ml[n++] = Move{(uint8_t)f, (uint8_t)t, NONE, sq[t]}; };
    auto pawn = [&](int f, int t, int cap) {
      if (t >= 56 || t < 8) for (int x : {Q, N, R, B}) ml[n++] = Move{(uint8_t)f, (uint8_t)t, (uint8_t)x, (uint8_t)cap};
      else ml[n++] = Move{(uint8_t)f, (uint8_t)t, NONE, (uint8_t)cap};
    };
    int up = us ? -8 : 8;
    for (U64 b = p[us][P]; b; b &= b - 1) {
      int f = lsb(b), t = f + up;
      if (!(o & BIT(t))) {
        if (!caps || t >= 56 || t < 8) pawn(f, t, NONE);
        if (!caps && (f >> 3) == (us ? 6 : 1) && !(o & BIT(t + up))) pawn(f, t + up, NONE);
      }
      for (U64 a = PA[us][f] & occ[op]; a; a &= a - 1) pawn(f, lsb(a), sq[lsb(a)]);
      if (ep != 64 && (PA[us][f] & BIT(ep))) pawn(f, ep, P);
    }
    for (int t = N; t <= K; t++)
      for (U64 b = p[us][t]; b; b &= b - 1) {
        int f = lsb(b);
        U64 a = t == N ? NA[f] : t == K ? KA[f] : t == B ? bishA(f, o) : t == R ? rookA(f, o) : bishA(f, o) | rookA(f, o);
        for (a &= tgt; a; a &= a - 1) add(f, lsb(a));
      }
    if (!caps && !check()) {
      int k = us ? 60 : 4, sh = us ? 2 : 0;
      if ((castle >> sh & 1) && !(o & (BIT(k + 1) | BIT(k + 2))) && !attacked(k + 1, op)) add(k, k + 2);
      if ((castle >> sh & 2) && !(o & (BIT(k - 1) | BIT(k - 2) | BIT(k - 3))) && !attacked(k - 1, op)) add(k, k - 2);
    }
    return n;
  }
  bool insufficient() const {
    if (p[0][P] | p[1][P] | p[0][R] | p[1][R] | p[0][Q] | p[1][Q]) return false;
    return pop(occ[0] | occ[1]) <= 3;
  }
  int eval() const {
    int sc[2] = {0, 0}, npm[2];
    for (int c = 0; c < 2; c++)
      npm[c] = 320 * pop(p[c][N]) + 330 * pop(p[c][B]) + 500 * pop(p[c][R]) + 900 * pop(p[c][Q]);
    int phase = std::min(6400, npm[0] + npm[1]);
    for (int c = 0; c < 2; c++) {
      int fl = c ? 0 : 56, &s = sc[c]; s = npm[c];
      for (int t = N; t <= Q; t++)
        for (U64 b = p[c][t]; b; b &= b - 1) s += PST[t][lsb(b) ^ fl];
      for (U64 b = p[c][P]; b; b &= b - 1) {
        int q = lsb(b), r = c ? 7 - (q >> 3) : q >> 3;
        s += 100 + PST[P][q ^ fl];
        if (!(PASS[c][q] & p[c ^ 1][P])) s += PASSED[r] * (12800 - phase) / 6400 / 2 + PASSED[r] / 2;
      }
      if (pop(p[c][B]) > 1) s += 30;
      int k = lsb(p[c][K]), f = k & 7, r = k >> 3;
      int cd = std::max(3 - f, f - 4) + std::max(3 - r, r - 4);       // distance from centre
      s += (PST[K][k ^ fl] * phase + (30 - 12 * cd) * (6400 - phase)) / 6400;
    }
    // Clearly winning with few pieces left: drive the enemy king to the edge and
    // bring ours closer. Without this a won endgame has no gradient to follow.
    for (int c = 0; c < 2; c++) if (sc[c] - sc[c ^ 1] > 300 && npm[c ^ 1] <= 500) {
      int a = lsb(p[c][K]), b = lsb(p[c ^ 1][K]);
      int bf = b & 7, br = b >> 3;
      sc[c] += 10 * (std::max(3 - bf, bf - 4) + std::max(3 - br, br - 4)) +
               4 * (14 - abs((a & 7) - bf) - abs((a >> 3) - br));
    }
    int v = sc[0] - sc[1];
    return stm ? -v : v;
  }
};

struct TTE { U64 key; int score; Move m; int8_t depth, flag; };       // flag 0 exact, 1 lower, 2 upper
static std::vector<TTE> TT;
static const size_t TTN = 1 << 20;
struct Stop {};
static uint64_t nodes; static std::chrono::steady_clock::time_point endt;
static std::vector<U64> keys;                 // game history + current line
static int hist[2][64][64]; static Move killer[MAXPLY + 2][2];

static inline void tick() {
  if ((++nodes & 2047) == 0 && std::chrono::steady_clock::now() >= endt) throw Stop();
}
static bool repeated(const Board &b) {        // keys.back() is this position
  int n = (int)keys.size() - 1;
  for (int i = n - 2; i >= 0 && i >= n - b.half; i -= 2) if (keys[i] == b.key) return true;
  return false;
}
static int order(const Board &b, Move *ml, int *sc, int n, Move tm, int ply) {
  for (int i = 0; i < n; i++) {
    Move m = ml[i];
    if (same(m, tm)) sc[i] = 1 << 30;
    else if (m.cap != NONE || m.pr != NONE) sc[i] = (1 << 28) + VAL[m.cap] * 16 + VAL[m.pr] - VAL[b.sq[m.f]] / 10;
    else if (same(m, killer[ply][0]) || same(m, killer[ply][1])) sc[i] = 1 << 27;
    else sc[i] = std::min(hist[b.stm][m.f][m.t], (1 << 27) - 1);
  }
  return n;
}
static inline void pick(Move *ml, int *sc, int n, int i) {
  int k = i; for (int j = i + 1; j < n; j++) if (sc[j] > sc[k]) k = j;
  std::swap(ml[i], ml[k]); std::swap(sc[i], sc[k]);
}
static int qs(const Board &b, int a, int be, int ply, int d) {
  tick();
  bool chk = d < 4 && b.check(); int best = -INF;
  if (ply >= MAXPLY) return b.eval();
  if (!chk) { best = b.eval(); if (best >= be) return best; a = std::max(a, best); }
  Move ml[256]; int sc[256], n = b.gen(ml, !chk), legal = 0; order(b, ml, sc, n, NOMOVE, ply);
  for (int i = 0; i < n; i++) {
    pick(ml, sc, n, i);
    if (!chk && ml[i].pr == NONE && best + VAL[ml[i].cap] + 200 < a) continue;
    Board c = b; if (!c.make(ml[i])) continue;
    legal++;
    int v = -qs(c, -be, -a, ply + 1, d + 1);
    if (v > best) best = v;
    a = std::max(a, v); if (a >= be) break;
  }
  return chk && !legal ? -MATE + ply : best;
}
static int ab(const Board &b, int d, int a, int be, int ply, bool canNull) {
  if (repeated(b) || b.half >= 100 || b.insufficient()) {
    if (b.half >= 100 && b.check()) {          // checkmate takes precedence over the 50-move draw
      Move ml[256]; int n = b.gen(ml, false); bool any = false;
      for (int i = 0; i < n && !any; i++) { Board c = b; any = c.make(ml[i]); }
      if (!any) return -MATE + ply;
    }
    return 0;
  }
  if (ply >= MAXPLY) return b.eval();
  bool chk = b.check(); if (chk) d++;
  if (d <= 0) return qs(b, a, be, ply, 0);
  tick();
  TTE &e = TT[b.key & (TTN - 1)]; Move tm = NOMOVE;
  if (e.key == b.key) {
    tm = e.m; int s = e.score; if (s > MATE - 1000) s -= ply; else if (s < -MATE + 1000) s += ply;
    if (e.depth >= d && (e.flag == 0 || (e.flag == 1 && s >= be) || (e.flag == 2 && s <= a))) return s;
  }
  if (canNull && !chk && d >= 3 && be < MATE - 1000 && (b.occ[b.stm] ^ b.p[b.stm][P] ^ b.p[b.stm][K]) && b.eval() >= be) {
    Board c = b; c.null(); keys.push_back(c.key);
    int v = -ab(c, d - 3 - d / 6, -be, -be + 1, ply + 1, false); keys.pop_back();
    if (v >= be) return v > MATE - 1000 ? be : v;
  }
  Move ml[256], bm = NOMOVE; int sc[256], n = b.gen(ml, false), legal = 0, best = -INF, a0 = a;
  order(b, ml, sc, n, tm, ply);
  for (int i = 0; i < n; i++) {
    pick(ml, sc, n, i); Move m = ml[i]; Board c = b; if (!c.make(m)) continue;
    legal++; keys.push_back(c.key); bool quiet = m.cap == NONE && m.pr == NONE; int v;
    if (legal == 1) v = -ab(c, d - 1, -be, -a, ply + 1, true);
    else {
      int r = d >= 3 && legal > 3 && quiet && !chk && !c.check() ? 1 + (legal > 9) + (d >= 6) : 0;
      v = -ab(c, d - 1 - r, -a - 1, -a, ply + 1, true);
      if (v > a && r) v = -ab(c, d - 1, -a - 1, -a, ply + 1, true);
      if (v > a && v < be) v = -ab(c, d - 1, -be, -a, ply + 1, true);
    }
    keys.pop_back();
    if (v > best) { best = v; bm = m; }
    a = std::max(a, v);
    if (a >= be) {
      if (quiet) {
        if (!same(killer[ply][0], m)) { killer[ply][1] = killer[ply][0]; killer[ply][0] = m; }
        hist[b.stm][m.f][m.t] += d * d;
      }
      break;
    }
  }
  if (!legal) return chk ? -MATE + ply : 0;
  int s = best; if (s > MATE - 1000) s += ply; else if (s < -MATE + 1000) s -= ply;
  e = TTE{b.key, s, bm, (int8_t)std::min(d, 120), (int8_t)(best >= be ? 1 : best > a0 ? 0 : 2)};
  return best;
}
static std::string uci(Move m) {
  std::string s{char('a' + (m.f & 7)), char('1' + (m.f >> 3)), char('a' + (m.t & 7)), char('1' + (m.t >> 3))};
  if (m.pr != NONE) s += "pnbrqk"[m.pr];
  return s;
}
static uint64_t perft(const Board &b, int d) {
  if (!d) return 1;
  Move ml[256]; int n = b.gen(ml, false); uint64_t t = 0;
  for (int i = 0; i < n; i++) { Board c = b; if (c.make(ml[i])) t += perft(c, d - 1); }
  return t;
}
static std::mutex mu;
extern "C" uint64_t cs_perft(const char *fen, int d) {
  std::lock_guard<std::mutex> g(mu); init(); Board b; return b.parse(fen) ? perft(b, d) : 0;
}
// startfen + the moves played since (so repetitions are visible); cands = allowed root
// moves ("" = all). Writes "depth nodes uci score uci score ..." for every root move within
// `margin` centipawns of the best, best first. Returns the count, or -1 on bad input.
extern "C" int cs_search(const char *startfen, const char *moves, const char *cands,
                         int depth, int ms, int margin, char *out, int outn) {
  std::lock_guard<std::mutex> g(mu); init();
  Board b; if (!b.parse(startfen)) return -1;
  keys.clear(); keys.push_back(b.key);
  Move ml[256]; std::string w;
  for (std::istringstream is(moves); is >> w;) {
    int n = b.gen(ml, false), k = -1;
    for (int i = 0; i < n; i++) if (uci(ml[i]) == w) k = i;
    if (k < 0 || !b.make(ml[k])) return -1;
    keys.push_back(b.key);
  }
  std::vector<std::string> want; for (std::istringstream is(cands); is >> w;) want.push_back(w);
  struct RM { Move m; Board b; int s; }; std::vector<RM> rm;
  int n = b.gen(ml, false);
  for (int i = 0; i < n; i++) {
    if (!want.empty() && std::find(want.begin(), want.end(), uci(ml[i])) == want.end()) continue;
    Board c = b; if (c.make(ml[i])) rm.push_back({ml[i], c, -c.eval()});
  }
  if (rm.empty()) return 0;
  TT.assign(TTN, TTE{0, 0, NOMOVE, -1, 0}); memset(hist, 0, sizeof hist);
  for (auto &k : killer) k[0] = k[1] = NOMOVE;
  nodes = 0; endt = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  auto bys = [](const RM &x, const RM &y) { return x.s > y.s; };
  std::stable_sort(rm.begin(), rm.end(), bys);
  std::vector<RM> res = rm; int reached = 0; size_t nk = keys.size();
  try {
    for (int d = 1; d <= depth; d++) {
      int best = -INF;
      for (auto &r : rm) {
        int lo = best == -INF ? -INF : best - margin - 1, v;
        keys.push_back(r.b.key);
        if (best == -INF) v = -ab(r.b, d - 1, -INF, INF, 1, true);
        else {
          v = -ab(r.b, d - 1, -lo - 1, -lo, 1, true);
          if (v > lo) v = -ab(r.b, d - 1, -INF, -lo, 1, true);
        }
        keys.pop_back(); r.s = v; best = std::max(best, v);
      }
      std::stable_sort(rm.begin(), rm.end(), bys); res = rm; reached = d;
      if (std::abs(best) > MATE - 1000 && MATE - std::abs(best) <= d) break;   // forced mate resolved
    }
  } catch (Stop &) { keys.resize(nk); }
  int m = std::abs(res[0].s) > MATE - 1000 ? 0 : margin;   // never trade a faster mate for a slower one
  std::ostringstream os; os << reached << ' ' << nodes; int cnt = 0;
  for (auto &r : res) if (r.s >= res[0].s - m) { os << ' ' << uci(r.m) << ' ' << r.s; cnt++; }
  snprintf(out, outn, "%s", os.str().c_str()); return cnt;
}
