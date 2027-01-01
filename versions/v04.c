#include <string.h>
#include <math.h>
#include <stdlib.h>
typedef struct { const char *date; const char *home; const char *away; int hg, ag; } Match;

static int day(const char *d) {
    int y = atoi(d), m = atoi(d + 5), dd = atoi(d + 8);
    m = (m + 9) % 12; y -= m / 10;
    return 365 * y + y / 4 - y / 100 + y / 400 + (m * 306 + 5) / 10 + dd;
}

void predict(const Match *h, int n, const char *home, const char *away, double *p) {
    const char *names[64]; int T = 0;
    double sf[64] = {0}, sa[64] = {0}, w[64] = {0};
    double lh = 0, la = 0, lw = 0;
    int today = n ? day(h[n-1].date) : 0;
    for (int i = 0; i < n; i++) {
        int a = -1, b = -1;
        for (int t = 0; t < T; t++) { if (!strcmp(names[t], h[i].home)) a = t; if (!strcmp(names[t], h[i].away)) b = t; }
        if (a < 0) { names[T] = h[i].home; a = T++; }
        if (b < 0) { names[T] = h[i].away; b = T++; }
        double wt = exp(-(today - day(h[i].date)) * 0.693147 / 180);
        sf[a] += wt * h[i].hg; sa[a] += wt * h[i].ag; w[a] += wt;
        sf[b] += wt * h[i].ag; sa[b] += wt * h[i].hg; w[b] += wt;
        lh += wt * h[i].hg; la += wt * h[i].ag; lw += wt;
    }
    double mh = lh / lw, ma = la / lw;
    int ih = -1, ia = -1;
    for (int t = 0; t < T; t++) { if (!strcmp(names[t], home)) ih = t; if (!strcmp(names[t], away)) ia = t; }
    double att[2], def[2];
    int idx[2] = {ih, ia};
    for (int k = 0; k < 2; k++) {
        int t = idx[k];
        double ww = t < 0 ? 0 : w[t], f = t < 0 ? 0 : sf[t], g = t < 0 ? 0 : sa[t];
        double avg = (mh + ma) / 2;
        att[k] = (f + 3 * avg * 1.0) / (ww + 3) / avg;
        def[k] = (g + 3 * avg * 1.0) / (ww + 3) / avg;
    }
    double xh = mh * att[0] * def[1], xa = ma * att[1] * def[0];
    double ph = 0, pd = 0, pa = 0;
    double fh = exp(-xh), fa = exp(-xa);
    for (int i = 0; i <= 10; i++) {
        for (int j = 0; j <= 10; j++) {
            double q = fh * fa;
            if (-0.15 != 0) {
                if (i == 0 && j == 0) q *= 1 - xh * xa * (-0.15);
                else if (i == 0 && j == 1) q *= 1 + xh * (-0.15);
                else if (i == 1 && j == 0) q *= 1 + xa * (-0.15);
                else if (i == 1 && j == 1) q *= 1 - (-0.15);
            }
            if (i > j) ph += q; else if (i == j) pd += q; else pa += q;
            fa *= xa / (j + 1);
        }
        fa = exp(-xa);
        fh *= xh / (i + 1);
    }
    p[0] = ph; p[1] = pd; p[2] = pa;
}
