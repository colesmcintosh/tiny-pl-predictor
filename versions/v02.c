#include <string.h>
#include <math.h>
#include <stdlib.h>
typedef struct { const char *date; const char *home; const char *away; int hg, ag; } Match;

void predict(const Match *h, int n, const char *home, const char *away, double *p) {
    const char *names[64]; double R[64]; int T = 0, last = 0;
    for (int i = 0; i < n; i++) {
        int a = -1, b = -1;
        for (int t = 0; t < T; t++) { if (!strcmp(names[t], h[i].home)) a = t; if (!strcmp(names[t], h[i].away)) b = t; }
        if (a < 0) { names[T] = h[i].home; R[T] = 1500; a = T++; }
        if (b < 0) { names[T] = h[i].away; R[T] = 1500; b = T++; }
        double e = 1 / (1 + pow(10, (R[b] - R[a] - 40) / 400));
        double s = h[i].hg > h[i].ag ? 1 : h[i].hg < h[i].ag ? 0 : 0.5;
        int g = abs(h[i].hg - h[i].ag);
        double m = 0 ? (g < 2 ? 1 : g == 2 ? 1.5 : (11.0 + g) / 8) : 1;
        R[a] += 20 * m * (s - e); R[b] -= 20 * m * (s - e);
    }
    double rh = 1500, ra = 1500;
    for (int t = 0; t < T; t++) { if (!strcmp(names[t], home)) rh = R[t]; if (!strcmp(names[t], away)) ra = R[t]; }
    double e = 1 / (1 + pow(10, (ra - rh - 40) / 400));
    double d = 0.28 * sqrt(1 - fabs(2 * e - 1));
    p[0] = e - d / 2; p[1] = d; p[2] = 1 - e - d / 2;
}
