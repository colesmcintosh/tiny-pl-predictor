/* Driver/harness (does not count toward predictor size).
   Reads chronologically ordered matches from argv[1]; scores matches in train
   (1516..2324), validation (2425), and test (>= 2526). History passed to
   predict() is all earlier matches in file order (predictor.c itself truncates
   each call to the trailing 9,999 supplied entries and tracks at most 256
   distinct teams from that window).
   Set CAL=1 to print validation calibration bins.
   Usage:
     ./harness <matches.txt> [preds_out]
     ./harness <matches.txt> --predict <home> <away> */
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { const char *date; const char *home; const char *away; int hg, ag; } Match;
void predict(const Match *hist, int n, const char *home, const char *away, double *p);

typedef struct {
    char season[8], date[16], home[64], away[64], res[4];
    int hg, ag;
} Row;

static int valid_season(const char *s) {
    if (strlen(s) != 4) return 0;
    for (int i = 0; i < 4; i++) {
        if (!isdigit((unsigned char)s[i])) return 0;
    }
    int y1 = (s[0] - '0') * 10 + (s[1] - '0');
    int y2 = (s[2] - '0') * 10 + (s[3] - '0');
    return (y1 + 1) % 100 == y2;
}

static int valid_date(const char *s) {
    if (strlen(s) != 10 || s[4] != '-' || s[7] != '-') return 0;
    for (int i = 0; i < 10; i++) {
        if (i == 4 || i == 7) continue;
        if (!isdigit((unsigned char)s[i])) return 0;
    }
    int y = atoi(s), m = atoi(s + 5), d = atoi(s + 8);
    if (m < 1 || m > 12) return 0;
    static const int mdays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int maxd = mdays[m - 1];
    if (m == 2 && ((y % 4 == 0 && y % 100 != 0) || y % 400 == 0)) maxd = 29;
    return d >= 1 && d <= maxd;
}

static void normalize_team(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    while (*src && isspace((unsigned char)*src)) src++;
    while (*src && j + 1 < cap) {
        if (isspace((unsigned char)*src)) {
            while (*src && isspace((unsigned char)*src)) src++;
            if (*src && j + 1 < cap) dst[j++] = '_';
        } else {
            dst[j++] = *src++;
        }
    }
    dst[j] = '\0';
}

/* Matches predictor.c's active window: trailing 9,999 entries and <= 256 teams. */
static int in_active_window(const Match *hist, int n, const char *team) {
    if (n > 9999) { hist += n - 9999; n = 9999; }
    const char *nm[256];
    int T = 0;
    for (int i = n - 1; i >= 0; i--) {
        const char *s[2] = {hist[i].home, hist[i].away};
        int q[2] = {-1, -1};
        for (int k = 0; k < 2; k++)
            for (int t = 0; t < T; t++)
                if (!strcmp(nm[t], s[k])) q[k] = t;
        int need = (q[0] < 0) + (q[1] < 0 && strcmp(s[0], s[1]) != 0);
        if (T + need > 256) continue;
        for (int k = 0; k < 2; k++) {
            if (q[k] < 0) {
                if (k && !strcmp(s[0], s[1])) q[1] = q[0];
                else { q[k] = T; nm[T++] = s[k]; }
            }
        }
    }
    for (int t = 0; t < T; t++) {
        if (!strcmp(nm[t], team)) return 1;
    }
    return 0;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage:\n"
            "  %s <matches.txt> [preds_out]\n"
            "  %s <matches.txt> --predict <home> <away>\n",
            prog, prog);
}

int main(int argc, char **argv) {
    FILE *f = NULL, *po = NULL;
    int out_fd = -1, rc = 1;
    Row *rows = NULL;
    Match *hist = NULL;

    if (argc < 2) { usage(argv[0]); goto cleanup; }
    int predict_mode = (argc >= 3 && !strcmp(argv[2], "--predict"));
    if (predict_mode ? argc != 5 : argc > 3) { usage(argv[0]); goto cleanup; }

    f = fopen(argv[1], "r");
    if (!f) { perror("open"); goto cleanup; }

    struct stat st_in;
    int in_fd = fileno(f);
    int have_in_stat = (in_fd >= 0 && fstat(in_fd, &st_in) == 0);
    if (!predict_mode && argc == 3 && !have_in_stat) {
        perror("fstat input");
        goto cleanup;
    }

    int N = 0, cap = 0, line_no = 0;
    char prev_date[16] = "";
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        line_no++;
        size_t len = strlen(line);
        if (len == sizeof(line) - 1 && line[len - 1] != '\n') {
            fprintf(stderr, "%s:%d: line too long\n", argv[1], line_no);
            goto cleanup;
        }
        char *s = line;
        while (*s && isspace((unsigned char)*s)) s++;
        if (*s == '\0') continue;

        Row r;
        char extra;
        int got = sscanf(s, "%7s %15s %63s %63s %d %d %3s %c",
                         r.season, r.date, r.home, r.away, &r.hg, &r.ag, r.res, &extra);
        if (got != 7 || r.hg < 0 || r.ag < 0 ||
            r.res[1] != '\0' || (r.res[0] != 'H' && r.res[0] != 'D' && r.res[0] != 'A')) {
            fprintf(stderr, "%s:%d: malformed match row\n", argv[1], line_no);
            goto cleanup;
        }
        if (!valid_season(r.season)) {
            fprintf(stderr, "%s:%d: invalid season '%s' (expected consecutive YYZZ, e.g. 2425)\n",
                    argv[1], line_no, r.season);
            goto cleanup;
        }
        if (!valid_date(r.date)) {
            fprintf(stderr, "%s:%d: invalid date '%s' (expected valid YYYY-MM-DD)\n",
                    argv[1], line_no, r.date);
            goto cleanup;
        }
        char expected_res = r.hg > r.ag ? 'H' : r.hg == r.ag ? 'D' : 'A';
        if (r.res[0] != expected_res) {
            fprintf(stderr, "%s:%d: result '%c' disagrees with score %d-%d\n",
                    argv[1], line_no, r.res[0], r.hg, r.ag);
            goto cleanup;
        }
        if (prev_date[0] && strcmp(r.date, prev_date) < 0) {
            fprintf(stderr, "%s:%d: out-of-order date '%s' after '%s'\n",
                    argv[1], line_no, r.date, prev_date);
            goto cleanup;
        }
        strcpy(prev_date, r.date);

        if (N == cap) {
            int ncap = cap ? cap * 2 : 1024;
            Row *tmp = realloc(rows, (size_t)ncap * sizeof(*rows));
            if (!tmp) { fprintf(stderr, "out of memory\n"); goto cleanup; }
            rows = tmp;
            cap = ncap;
        }
        rows[N++] = r;
    }
    if (ferror(f)) { perror("read"); goto cleanup; }
    if (fclose(f) != 0) { f = NULL; perror("close"); goto cleanup; }
    f = NULL;

    hist = N ? malloc((size_t)N * sizeof(*hist)) : NULL;
    if (N && !hist) { fprintf(stderr, "out of memory\n"); goto cleanup; }
    for (int i = 0; i < N; i++) {
        hist[i].date = rows[i].date;
        hist[i].home = rows[i].home;
        hist[i].away = rows[i].away;
        hist[i].hg = rows[i].hg;
        hist[i].ag = rows[i].ag;
    }

    if (predict_mode) {
        char h_team[64], a_team[64];
        normalize_team(argv[3], h_team, sizeof(h_team));
        normalize_team(argv[4], a_team, sizeof(a_team));
        if (!h_team[0] || !a_team[0]) {
            fprintf(stderr, "team names must be non-empty\n");
            goto cleanup;
        }
        if (!in_active_window(hist, N, h_team))
            fprintf(stderr, "note: '%s' not found in active history window; using league average\n", h_team);
        if (!in_active_window(hist, N, a_team))
            fprintf(stderr, "note: '%s' not found in active history window; using league average\n", a_team);
        double p[3] = {0, 0, 0};
        predict(hist, N, h_team, a_team, p);
        double sum = p[0] + p[1] + p[2];
        if (!(sum > 0) || !isfinite(sum) || p[0] < 0 || p[1] < 0 || p[2] < 0) {
            fprintf(stderr, "bad probs: %f %f %f\n", p[0], p[1], p[2]);
            rc = 2;
            goto cleanup;
        }
        for (int k = 0; k < 3; k++) p[k] /= sum;
        printf("%s vs %s: H=%.5f (%.1f%%) D=%.5f (%.1f%%) A=%.5f (%.1f%%)\n",
               h_team, a_team, p[0], p[0] * 100.0, p[1], p[1] * 100.0, p[2], p[2] * 100.0);
        rc = 0;
        goto cleanup;
    }

    if (argc == 3) {
        out_fd = open(argv[2], O_WRONLY | O_CREAT, 0666);
        if (out_fd < 0) { perror("open preds_out"); goto cleanup; }
        struct stat st_out;
        if (!have_in_stat || fstat(out_fd, &st_out) != 0) {
            perror("fstat preds_out");
            goto cleanup;
        }
        if (st_in.st_dev == st_out.st_dev && st_in.st_ino == st_out.st_ino) {
            fprintf(stderr, "error: preds_out '%s' refers to the same file as input '%s'\n",
                    argv[2], argv[1]);
            goto cleanup;
        }
        if (S_ISREG(st_out.st_mode) && ftruncate(out_fd, 0) != 0) {
            perror("ftruncate preds_out");
            goto cleanup;
        }
        po = fdopen(out_fd, "w");
        if (!po) { perror("fdopen preds_out"); goto cleanup; }
        out_fd = -1;
    }

    const char *names[3] = {"train", "val", "test"};
    double ll[3] = {0}, br[3] = {0}; int acc[3] = {0}, cnt[3] = {0};
    /* calibration accumulators for val: home prob bins */
    int cb[5] = {0}; double cp[5] = {0}, ch[5] = {0};
    double meanp[3] = {0}; int act[3] = {0};
    for (int i = 0; i < N; i++) {
        int s = atoi(rows[i].season);
        int split = -1;
        if (s >= 1516 && s <= 2324) split = 0;
        else if (s == 2425) split = 1;
        else if (s >= 2526) split = 2;
        double p[3] = {0, 0, 0};
        if (split >= 0) {
            predict(hist, i, rows[i].home, rows[i].away, p);
            double sum = p[0] + p[1] + p[2];
            if (!(sum > 0) || !isfinite(sum) || p[0] < 0 || p[1] < 0 || p[2] < 0) {
                fprintf(stderr, "bad probs at %d: %f %f %f\n", i, p[0], p[1], p[2]);
                rc = 2;
                goto cleanup;
            }
            for (int k = 0; k < 3; k++) { p[k] /= sum; if (p[k] < 1e-6) p[k] = 1e-6; }
            sum = p[0] + p[1] + p[2];
            for (int k = 0; k < 3; k++) p[k] /= sum;
            int y = rows[i].res[0] == 'H' ? 0 : rows[i].res[0] == 'D' ? 1 : 2;
            ll[split] -= log(p[y]);
            for (int k = 0; k < 3; k++) br[split] += (p[k] - (k == y)) * (p[k] - (k == y));
            int best = p[1] > p[0] ? 1 : 0; if (p[2] > p[best]) best = 2;
            acc[split] += best == y;
            cnt[split]++;
            if (po && fprintf(po, "%s %s %s %s %s %.5f %.5f %.5f\n",
                              rows[i].season, rows[i].date, rows[i].home, rows[i].away,
                              rows[i].res, p[0], p[1], p[2]) < 0) {
                perror("write preds_out");
                goto cleanup;
            }
            if (split == 1) {
                int b = (int)(p[0] * 5);
                if (b < 0) b = 0;
                if (b > 4) b = 4;
                cb[b]++; cp[b] += p[0]; ch[b] += y == 0;
                for (int k = 0; k < 3; k++) meanp[k] += p[k];
                act[y]++;
            }
        }
    }
    for (int s = 0; s < 3; s++) if (cnt[s])
        printf("%s n=%d logloss=%.4f brier=%.4f acc=%.4f\n",
               names[s], cnt[s], ll[s] / cnt[s], br[s] / cnt[s], (double)acc[s] / cnt[s]);
    if (getenv("CAL") && cnt[1]) {
        for (int b = 0; b < 5; b++) if (cb[b])
            printf("  pH bin %d: n=%d pred=%.3f actual=%.3f\n", b, cb[b], cp[b] / cb[b], ch[b] / cb[b]);
        printf("  mean pred %.3f/%.3f/%.3f actual %.3f/%.3f/%.3f\n",
               meanp[0]/cnt[1], meanp[1]/cnt[1], meanp[2]/cnt[1],
               (double)act[0]/cnt[1], (double)act[1]/cnt[1], (double)act[2]/cnt[1]);
    }
    if (po) {
        int close_err = fclose(po);
        po = NULL;
        if (close_err != 0) { perror("close preds_out"); goto cleanup; }
    }
    rc = 0;

cleanup:
    if (f) fclose(f);
    if (po) fclose(po);
    if (out_fd >= 0) close(out_fd);
    free(hist);
    free(rows);
    return rc;
}
