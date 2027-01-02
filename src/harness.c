/*
 * Command-line driver for the predictor.
 *
 *   harness <matches> [predictions_out]
 *       Backtest: predict every match using only matches from earlier days.
 *       The first season in the file is warm-up history when others follow.
 *   harness <matches> --predict <home> <away> [YYYY-MM-DD]
 *       Predict one match.
 */
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "predictor.h"

#define NAME_LEN 64
#define MIN_PROB 1e-6

typedef struct {
    char season[8], date[16], home[NAME_LEN], away[NAME_LEN];
    int goals[2], shots[2], has_shots, has_xg;
    double xg[2];
    int outcome;
} Row;

static const char OUTCOME[] = "HDA";

/* ---------- parsing ---------- */

static int valid_season(const char *s) {
    if (strlen(s) != 4 || strspn(s, "0123456789") != 4) return 0;
    int code = atoi(s);
    return (code / 100 + 1) % 100 == code % 100;
}

static int valid_date(const char *s) {
    static const int month_days[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (strlen(s) != 10) return 0;
    for (int i = 0; i < 10; i++) {
        int dash = i == 4 || i == 7;
        if (dash ? s[i] != '-' : !isdigit((unsigned char)s[i])) return 0;
    }
    int y = atoi(s), m = atoi(s + 5), d = atoi(s + 8);
    if (m < 1 || m > 12) return 0;
    int leap = m == 2 && ((y % 4 == 0 && y % 100 != 0) || y % 400 == 0);
    return d >= 1 && d <= month_days[m - 1] + leap;
}

static int parse_count(const char *s, int *out) {
    size_t len = strlen(s);
    if (len == 0 || len > 6 || strspn(s, "0123456789") != len) return 0;
    *out = atoi(s);
    return 1;
}

static int parse_xg(const char *s, double *out) {
    size_t len = strlen(s);
    if (len == 0 || len > 10 || strspn(s, "0123456789.") != len) return 0;
    char *end;
    *out = strtod(s, &end);
    return *end == '\0' && *out < 100;
}

static int copy_field(char *dst, const char *src, size_t cap) {
    if (strlen(src) >= cap) return 0;
    strcpy(dst, src);
    return 1;
}

/* Returns an error message, or NULL on success. */
static const char *parse_row(char *line, Row *r) {
    char *f[12];
    int n = 0;
    for (char *tok = strtok(line, " \t\r\n"); tok; tok = strtok(NULL, " \t\r\n")) {
        if (n == 12) break;
        f[n++] = tok;
    }
    if (n != 7 && n != 9 && n != 11) return "expected 7, 9 or 11 fields";
    if (!valid_season(f[0])) return "invalid season (expected YYZZ, e.g. 2425)";
    if (!valid_date(f[1])) return "invalid date (expected YYYY-MM-DD)";
    strcpy(r->season, f[0]);
    strcpy(r->date, f[1]);
    if (!copy_field(r->home, f[2], NAME_LEN) || !copy_field(r->away, f[3], NAME_LEN))
        return "team name too long";
    if (!parse_count(f[4], &r->goals[0]) || !parse_count(f[5], &r->goals[1]))
        return "invalid score";
    r->outcome = r->goals[0] > r->goals[1] ? HOME_WIN : r->goals[0] == r->goals[1] ? DRAW : AWAY_WIN;
    if (strlen(f[6]) != 1 || f[6][0] != OUTCOME[r->outcome]) return "result disagrees with score";
    r->has_shots = n >= 9;
    r->shots[0] = r->shots[1] = 0;
    if (r->has_shots && (!parse_count(f[7], &r->shots[0]) || !parse_count(f[8], &r->shots[1])))
        return "invalid shots on target";
    r->has_xg = n == 11;
    r->xg[0] = r->xg[1] = 0;
    if (r->has_xg && (!parse_xg(f[9], &r->xg[0]) || !parse_xg(f[10], &r->xg[1])))
        return "invalid expected goals";
    return NULL;
}

/* Returns the number of rows, or -1 on error. */
static int read_rows(FILE *in, const char *path, Row **out) {
    Row *rows = NULL;
    int n = 0, cap = 0, line_no = 0;
    char line[512];
    while (fgets(line, sizeof line, in)) {
        line_no++;
        size_t len = strlen(line);
        const char *err = NULL;
        if (len == sizeof line - 1 && line[len - 1] != '\n') {
            err = "line too long";
        } else {
            if (strspn(line, " \t\r\n") == len) continue;
            if (n == cap) {
                cap = cap ? cap * 2 : 1024;
                Row *grown = realloc(rows, (size_t)cap * sizeof *rows);
                if (!grown) {
                    fprintf(stderr, "out of memory\n");
                    free(rows);
                    return -1;
                }
                rows = grown;
            }
            err = parse_row(line, &rows[n]);
            if (!err && n > 0 && strcmp(rows[n].date, rows[n - 1].date) < 0)
                err = "date is earlier than the previous row";
        }
        if (err) {
            fprintf(stderr, "%s:%d: %s\n", path, line_no, err);
            free(rows);
            return -1;
        }
        n++;
    }
    if (ferror(in)) {
        perror(path);
        free(rows);
        return -1;
    }
    *out = rows;
    return n;
}

/* ---------- prediction ---------- */

/* Normalize, floor at MIN_PROB and renormalize. Returns 0 if invalid. */
static int predict_checked(const Model *model, const char *home, const char *away, double p[3]) {
    p[0] = p[1] = p[2] = 0;
    model_predict(model, home, away, p);
    double sum = p[0] + p[1] + p[2];
    if (!(sum > 0) || !isfinite(sum) || p[0] < 0 || p[1] < 0 || p[2] < 0) {
        fprintf(stderr, "invalid probabilities for %s v %s: %f %f %f\n", home, away, p[0], p[1], p[2]);
        return 0;
    }
    for (int k = 0; k < 3; k++) p[k] = fmax(p[k] / sum, MIN_PROB);
    sum = p[0] + p[1] + p[2];
    for (int k = 0; k < 3; k++) p[k] /= sum;
    return 1;
}

/* "Man City" -> "Man_City" */
static void normalize_team(const char *src, char dst[NAME_LEN]) {
    size_t j = 0;
    int gap = 0;
    for (; *src && j + 2 < NAME_LEN; src++) {
        if (isspace((unsigned char)*src)) {
            gap = j > 0;
            continue;
        }
        if (gap) dst[j++] = '_';
        gap = 0;
        dst[j++] = *src;
    }
    dst[j] = '\0';
}

static int run_predict(const Match *history, int n, const char *home_arg, const char *away_arg,
                       const char *date) {
    char home[NAME_LEN], away[NAME_LEN];
    normalize_team(home_arg, home);
    normalize_team(away_arg, away);
    if (!home[0] || !away[0]) {
        fprintf(stderr, "team names must be non-empty\n");
        return 1;
    }
    if (date && !valid_date(date)) {
        fprintf(stderr, "invalid date '%s' (expected YYYY-MM-DD)\n", date);
        return 1;
    }
    Model *model = model_fit(history, n, date);
    if (!model) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    const char *names[2] = {home, away};
    for (int k = 0; k < 2; k++)
        if (!model_knows(model, names[k]))
            fprintf(stderr, "note: '%s' not found in history; using default rating\n", names[k]);
    double p[3];
    int ok = predict_checked(model, home, away, p);
    model_free(model);
    if (!ok) return 2;
    printf("%s vs %s: H=%.5f (%.1f%%) D=%.5f (%.1f%%) A=%.5f (%.1f%%)\n", home, away, p[0],
           p[0] * 100, p[1], p[1] * 100, p[2], p[2] * 100);
    return 0;
}

/* ---------- backtest ---------- */

typedef struct {
    int n, correct;
    double logloss, brier;
} Score;

static void score_add(Score *s, const double p[3], int outcome) {
    int best = 0;
    s->n++;
    s->logloss -= log(p[outcome]);
    for (int k = 0; k < 3; k++) {
        double err = p[k] - (k == outcome);
        s->brier += err * err;
        if (p[k] > p[best]) best = k;
    }
    s->correct += best == outcome;
}

static void score_print(const char *label, const Score *s) {
    if (!s->n) return;
    printf("%-5s n=%-5d logloss=%.4f brier=%.4f acc=%.4f\n", label, s->n, s->logloss / s->n,
           s->brier / s->n, (double)s->correct / s->n);
}

static int run_backtest(const Row *rows, const Match *history, int n, FILE *out) {
    int start = 0;
    if (n > 0 && strcmp(rows[0].season, rows[n - 1].season) != 0)
        while (strcmp(rows[start].season, rows[0].season) == 0) start++;

    Score season = {0}, total = {0};
    Model *model = NULL;
    int rc = 0;
    for (int i = start; i < n; i++) {
        const Row *r = &rows[i];
        if (!model || strcmp(r->date, rows[i - 1].date) != 0) {
            int seen = i;
            while (seen > 0 && strcmp(rows[seen - 1].date, r->date) == 0) seen--;
            model_free(model);
            model = model_fit(history, seen, r->date);
            if (!model) {
                fprintf(stderr, "out of memory\n");
                return 1;
            }
        }
        double p[3];
        if (!predict_checked(model, r->home, r->away, p)) {
            rc = 2;
            break;
        }
        score_add(&season, p, r->outcome);
        score_add(&total, p, r->outcome);
        if (out)
            fprintf(out, "%s %s %s %s %c %.6f %.6f %.6f\n", r->season, r->date, r->home, r->away,
                    OUTCOME[r->outcome], p[0], p[1], p[2]);
        if (i + 1 == n || strcmp(rows[i + 1].season, r->season) != 0) {
            score_print(r->season, &season);
            season = (Score){0};
        }
    }
    model_free(model);
    if (!rc) score_print("all", &total);
    return rc;
}

/* Open the output file, refusing to overwrite the input. */
static FILE *open_output(const char *path, FILE *in) {
    struct stat src, dst;
    if (fstat(fileno(in), &src) != 0) {
        perror("fstat");
        return NULL;
    }
    int fd = open(path, O_WRONLY | O_CREAT, 0666);
    if (fd < 0) {
        perror(path);
        return NULL;
    }
    if (fstat(fd, &dst) != 0) {
        perror(path);
    } else if (src.st_dev == dst.st_dev && src.st_ino == dst.st_ino) {
        fprintf(stderr, "error: '%s' refers to the same file as the input\n", path);
    } else if (S_ISREG(dst.st_mode) && ftruncate(fd, 0) != 0) {
        perror(path);
    } else {
        FILE *out = fdopen(fd, "w");
        if (out) return out;
        perror(path);
    }
    close(fd);
    return NULL;
}

static int usage(const char *prog) {
    fprintf(stderr,
            "Usage:\n"
            "  %s <matches.txt> [predictions_out]\n"
            "  %s <matches.txt> --predict <home> <away> [YYYY-MM-DD]\n",
            prog, prog);
    return 1;
}

int main(int argc, char **argv) {
    int predict_mode = argc >= 3 && strcmp(argv[2], "--predict") == 0;
    if (argc < 2 || (predict_mode ? argc < 5 || argc > 6 : argc > 3)) return usage(argv[0]);

    FILE *in = fopen(argv[1], "r");
    if (!in) {
        perror(argv[1]);
        return 1;
    }
    Row *rows = NULL;
    Match *history = NULL;
    int rc = 1;
    int n = read_rows(in, argv[1], &rows);
    if (n >= 0) {
        history = calloc((size_t)n + 1, sizeof *history);
        if (!history) fprintf(stderr, "out of memory\n");
    }
    if (history) {
        for (int i = 0; i < n; i++) {
            const Row *r = &rows[i];
            history[i] = (Match){r->date, r->home, r->away, r->goals[0], r->goals[1],
                                 r->has_shots, r->shots[0], r->shots[1],
                                 r->has_xg, r->xg[0], r->xg[1]};
        }
        if (predict_mode) {
            rc = run_predict(history, n, argv[3], argv[4], argc == 6 ? argv[5] : NULL);
        } else if (argc == 2) {
            rc = run_backtest(rows, history, n, NULL);
        } else {
            FILE *out = open_output(argv[2], in);
            if (out) {
                rc = run_backtest(rows, history, n, out);
                int failed = ferror(out);
                if (fclose(out) != 0 || failed) {
                    fprintf(stderr, "error writing %s\n", argv[2]);
                    rc = 1;
                }
            }
        }
    }
    fclose(in);
    free(history);
    free(rows);
    return rc;
}
