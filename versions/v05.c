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
    const char *names[64]; int T = 0, hi[6000], ai[6000];
    double wt[6000], lh = 0, la = 0, lw = 0;
    int today = n ? day(h[n-1].date) : 0;
    for (int i = 0; i < n; i++) {
        int a = -1, b = -1;
        for (int t = 0; t < T; t++) { if (!strcmp(names[t], h[i].home)) a = t; if (!strcmp(names[t], h[i].away)) b = t; }
        if (a < 0) { names[T] = h[i].home; a = T++; }
        if (b < 0) { names[T] = h[i].away; b = T++; }
        hi[i] = a; ai[i] = b;
        wt[i] = exp(-(today - day(h[i].date)) * 0.693147 / 150);
        lh += wt[i] * h[i].hg; la += wt[i] * h[i].ag; lw += wt[i];
    }
    double mh = lh / lw, ma = la / lw, avg = (mh + ma) / 2;
    double att[64], def[64], num[64], den[64];
    for (int t = 0; t < T; t++) { att[t] = 1; def[t] = 1; }
    for (int it = 0; it < 30; it++) {
        /* attack: goals scored / expected given opponent defence */
        for (int t = 0; t < T; t++) { num[t] = 1 * 1.0; den[t] = 1; }
        for (int i = 0; i < n; i++) {
            int a = hi[i], b = ai[i];
            num[a] += wt[i] * h[i].hg / mh; den[a] += wt[i] * def[b];
            num[b] += wt[i] * h[i].ag / ma; den[b] += wt[i] * def[a];
        }
        for (int t = 0; t < T; t++) att[t] = num[t] / den[t];
        /* defence: goals conceded / expected given opponent attack */
        for (int t = 0; t < T; t++) { num[t] = 1 * 1.0; den[t] = 1; }
        for (int i = 0; i < n; i++) {
            int a = hi[i], b = ai[i];
            num[a] += wt[i] * h[i].ag / ma; den[a] += wt[i] * att[b];
            num[b] += wt[i] * h[i].hg / mh; den[b] += wt[i] * att[a];
        }
        for (int t = 0; t < T; t++) def[t] = num[t] / den[t];
    }
    int ih = -1, ia = -1;
    for (int t = 0; t < T; t++) { if (!strcmp(names[t], home)) ih = t; if (!strcmp(names[t], away)) ia = t; }
    double ah = ih < 0 ? 1.0 : att[ih], dh = ih < 0 ? 1.0 : def[ih];
    double aa = ia < 0 ? 1.0 : att[ia], da = ia < 0 ? 1.0 : def[ia];
    double xh = mh * ah * da, xa = ma * aa * dh;
    double ph = 0, pd = 0, pa = 0, fh = exp(-xh), fa;
    for (int i = 0; i <= 10; i++) {
        fa = exp(-xa);
        for (int j = 0; j <= 10; j++) {
            double q = fh * fa;
            if (i == 0 && j == 0) q *= 1 - xh * xa * (-0.13);
            else if (i == 0 && j == 1) q *= 1 + xh * (-0.13);
            else if (i == 1 && j == 0) q *= 1 + xa * (-0.13);
            else if (i == 1 && j == 1) q *= 1 - (-0.13);
            if (i > j) ph += q; else if (i == j) pd += q; else pa += q;
            fa *= xa / (j + 1);
        }
        fh *= xh / (i + 1);
    }
    p[0] = ph; p[1] = pd; p[2] = pa;
}
