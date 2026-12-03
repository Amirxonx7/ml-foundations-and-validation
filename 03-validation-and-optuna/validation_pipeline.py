# %% [0] Kutubxonalar va sozlamalar
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
from sklearn.linear_model import Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, GroupKFold, StratifiedKFold, TimeSeriesSplit

SEED = 42
K = 5
FIG_DIR = "figures"
DATA_PATH = "data/train.json" if os.path.exists("data/train.json") else "../data/train.json"
os.makedirs(FIG_DIR, exist_ok=True)
optuna.logging.set_verbosity(optuna.logging.WARNING)


# %% [1] Validatsiya funksiyalari (noldan yozilgan)

def random_split(df, test_size, seed=SEED):
    """Tasodifiy 2 qismga bo'lish. Bir xil seed -> bir xil bo'linish (deterministik)."""
    if not 0 < test_size < 1:
        raise ValueError("test_size (0, 1) oralig'ida bo'lishi kerak")
    idx = np.random.default_rng(seed).permutation(len(df))
    n_test = int(round(len(df) * test_size))
    return df.iloc[idx[n_test:]], df.iloc[idx[:n_test]]


def random_split_3(df, validation_size, test_size, seed=SEED):
    """Tasodifiy 3 qismga bo'lish: train / validation / test."""
    if validation_size + test_size >= 1:
        raise ValueError("validation_size + test_size 1 dan kichik bo'lishi kerak")
    idx = np.random.default_rng(seed).permutation(len(df))
    n = len(df)
    n_test = int(round(n * test_size))
    n_valid = int(round(n * validation_size))
    test_idx = idx[:n_test]
    valid_idx = idx[n_test:n_test + n_valid]
    train_idx = idx[n_test + n_valid:]
    return df.iloc[train_idx], df.iloc[valid_idx], df.iloc[test_idx]


def date_split(df, date_field, date_split):
    """Vaqt bo'yicha 2 qismga bo'lish: date_split dan oldingi qatorlar -> train, qolgani -> test."""
    mask = df[date_field] < pd.Timestamp(date_split)
    return df[mask], df[~mask]


def date_split_3(df, date_field, validation_date, test_date):
    """Vaqt bo'yicha 3 qismga bo'lish: train < validation_date <= valid < test_date <= test."""
    v, t = pd.Timestamp(validation_date), pd.Timestamp(test_date)
    if not v < t:
        raise ValueError("validation_date test_date dan oldin bo'lishi kerak")
    d = df[date_field]
    return df[d < v], df[(d >= v) & (d < t)], df[d >= t]


def _folds_to_splits(folds):
    """Har bir fold test bo'ladi, qolgan foldlar esa train bo'ladi."""
    splits = []
    for i, test_idx in enumerate(folds):
        train_idx = np.concatenate([f for j, f in enumerate(folds) if j != i])
        splits.append((np.sort(train_idx), np.sort(test_idx)))
    return splits


def kfold_indices(n, k, seed=SEED):
    """K-Fold: indekslarni tasodifiy aralashtirib, k ta blokka bo'ladi."""
    idx = np.random.default_rng(seed).permutation(n)
    return _folds_to_splits(np.array_split(idx, k))


def group_kfold_indices(groups, k, seed=SEED):
    """Har bir guruh to'liq bitta foldga tushadi. Guruh hajmi bo'yicha ochko'z muvozanatlash."""
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    uniq, counts = np.unique(groups, return_counts=True)
    order = sorted(rng.permutation(len(uniq)), key=lambda i: -counts[i])
    fold_sizes = np.zeros(k, dtype=int)
    fold_of = {}
    for g in order:
        f = int(np.argmin(fold_sizes))
        fold_of[uniq[g]] = f
        fold_sizes[f] += counts[g]
    fold_ids = np.array([fold_of[g] for g in groups])
    return _folds_to_splits([np.where(fold_ids == f)[0] for f in range(k)])


def stratified_kfold_indices(y, k, seed=SEED):
    """Har bir foldda sinflar nisbati umumiy to'plamdagiga yaqin bo'ladi."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    fold_ids = np.empty(len(y), dtype=int)
    for cls in np.unique(y):
        cls_idx = rng.permutation(np.where(y == cls)[0])
        fold_ids[cls_idx] = np.arange(len(cls_idx)) % k
    return _folds_to_splits([np.where(fold_ids == f)[0] for f in range(k)])


def time_series_indices(dates, k):
    """Kengayuvchi oyna: i ta blok bilan train, (i+1)-blok bilan test. i = 1..k-1."""
    order = np.argsort(np.asarray(dates), kind="stable")
    size = len(order) // k
    return [(np.sort(order[:i * size]), np.sort(order[i * size:(i + 1) * size]))
            for i in range(1, k)]


# %% [2] Ma'lumotni yuklash va tayyorlash
df = pd.read_json(DATA_PATH)
df = df[df.latitude.between(40.4, 41.0) & df.longitude.between(-74.3, -73.6)]
df = df[df.price.between(df.price.quantile(0.01), df.price.quantile(0.99))]
df["created"] = pd.to_datetime(df["created"])
df = df.sort_values("created").reset_index(drop=True)

FEATURES = ['Elevator', 'HardwoodFloors', 'CatsAllowed', 'DogsAllowed', 'Doorman',
            'Dishwasher', 'NoFee', 'LaundryinBuilding', 'FitnessCenter', 'Pre-War',
            'LaundryinUnit', 'RoofDeck', 'OutdoorSpace', 'DiningRoom',
            'HighSpeedInternet', 'Balcony', 'SwimmingPool', 'NewConstruction', 'Terrace']

# Ikkala tomonni normallashtiramiz: kichik harf, bo'shliqsiz ("Laundry in Unit" -> "laundryinunit")
normalized = df["features"].apply(lambda lst: [s.lower().replace(" ", "") for s in lst])
for f in FEATURES:
    key = f.lower()
    df[f] = normalized.apply(lambda lst, k=key: int(any(k in s for s in lst)))

df["log_price"] = np.log1p(df["price"])
df["hour"] = df["created"].dt.hour
df["dayofweek"] = df["created"].dt.dayofweek
df["target"] = df["interest_level"].map({"low": 0, "medium": 1, "high": 2})

NUM = ["bedrooms", "bathrooms", "latitude", "longitude", "hour", "dayofweek"]
X_COLS = NUM + FEATURES
print("Jadval o'lchami:", df.shape)
print("Qiziqish darajasi taqsimoti:\n", df["interest_level"].value_counts(normalize=True).round(3))

# %% [3] Kirish: bo'lish funksiyalari va deterministiklik
tr, te = random_split(df, test_size=0.2)
tr, va, te = random_split_3(df, validation_size=0.2, test_size=0.2)
tr, te = date_split(df, "created", df["created"].quantile(0.8))
tr, va, te = date_split_3(df, "created", df["created"].quantile(0.6), df["created"].quantile(0.8))

# Deterministiklik: bir xil seed bilan bir xil bo'linish chiqishi kerak
_, b1 = random_split(df, 0.2)
_, b2 = random_split(df, 0.2)
assert b1.index.equals(b2.index), "bo'linish deterministik emas"
print("Deterministiklik tekshiruvi o'tdi")

# %% [4] Cross-validation: o'zimiznikini sklearn bilan solishtirish, keyin usullarni taqqoslash
N = len(df)
ours = {
    "kfold": kfold_indices(N, K),
    "group": group_kfold_indices(df["building_id"].values, K),
    "stratified": stratified_kfold_indices(df["target"].values, K),
    "timeseries": time_series_indices(df["created"].values, K),
}
sk = {
    "kfold": list(KFold(K, shuffle=True, random_state=SEED).split(df)),
    "group": list(GroupKFold(K).split(df, groups=df["building_id"])),
    "stratified": list(StratifiedKFold(K, shuffle=True, random_state=SEED).split(df, df["target"])),
    "timeseries": list(TimeSeriesSplit(K).split(df)),  # sklearn k+1 blok ishlatadi, shuning uchun foldlar farq qiladi
}

CMP_COLS = ["bedrooms", "bathrooms", "log_price", "Elevator", "Doorman", "NoFee"]

def mean_of_train_means(splits):
    return pd.DataFrame([df.iloc[tr_i][CMP_COLS].mean() for tr_i, _ in splits]).mean()

print("\nTrain qismi o'rtacha qiymatlari: o'zimiz va sklearn o'rtasidagi farq")
for name in ours:
    diff = (mean_of_train_means(ours[name]) - mean_of_train_means(sk[name])).abs()
    print(f"{name:11s}", diff.round(3).to_dict())


def fit_scaled(model, tr_df, cols):
    """Ma'lumotni standartlashtirib, modelni o'rgatadi."""
    sc = StandardScaler().fit(tr_df[cols])
    model.fit(sc.transform(tr_df[cols]), tr_df["log_price"])
    return sc, model


def evaluate(model, cols, tr_df, te_df):
    sc, m = fit_scaled(model, tr_df, cols)
    pred = m.predict(sc.transform(te_df[cols]))
    return {"R2": r2_score(te_df["log_price"], pred),
            "MAE": mean_absolute_error(te_df["log_price"], pred)}


def cv_scores(splits, cols=X_COLS):
    return [evaluate(Lasso(alpha=0.001, max_iter=10000), cols,
                     df.iloc[a], df.iloc[b])["R2"] for a, b in splits]


cv_results = {name: cv_scores(ours[name]) for name in ours}
cv_summary = pd.DataFrame({
    "R2_o'rtacha": {n: np.mean(s) for n, s in cv_results.items()},
    "R2_og'ish": {n: np.std(s) for n, s in cv_results.items()},
})
print("\nCV taqqoslash:\n", cv_summary.round(4))

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(cv_summary.index, cv_summary["R2_o'rtacha"], yerr=cv_summary["R2_og'ish"], capsize=5)
ax.set_title("Validatsiya usullari bo'yicha Lasso R² (o'rtacha ± og'ish)")
ax.set_ylabel("R²")
ax.set_xlabel("Validatsiya usuli")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "cv_taqqoslash.png"), dpi=120)
plt.show()

# %% [5] Feature selection: 'created' bo'yicha 60/20/20 bo'linish
tr, va, te = date_split_3(df, "created",
                          df["created"].quantile(0.6), df["created"].quantile(0.8))
print("Bo'linish nisbatlari (train, validation, test):",
      round(len(tr) / N, 3), round(len(va) / N, 3), round(len(te) / N, 3))

print("Barcha featurelar bilan:", evaluate(Lasso(alpha=0.001, max_iter=10000), X_COLS, tr, te))


def sel_lasso(a, b):
    """Lasso koeffitsiyentlarining moduli bo'yicha eng yaxshi 10 ta feature."""
    _, m = fit_scaled(Lasso(alpha=0.001, max_iter=10000), a, X_COLS)
    return pd.Series(m.coef_, index=X_COLS).abs().nlargest(10).index.tolist()


def sel_filter(a, b, nan_thr=0.2, corr_thr=0.9):
    """NaN ulushi katta featurelarni tashlaydi, so'ng yuqori korrelyatsiyali juftlardan birini olib tashlaydi."""
    cols = [c for c in X_COLS if a[c].isna().mean() <= nan_thr]
    corr = a[cols].corr().abs()
    drop = set()
    for i, c in enumerate(cols):
        if c in drop:
            continue
        for d in cols[i + 1:]:
            if corr.loc[c, d] > corr_thr:
                drop.add(d)
    cols = [c for c in cols if c not in drop]
    return a[cols].corrwith(a["log_price"]).abs().nlargest(10).index.tolist()


def sel_permutation(a, b):
    """Validatsiya qismida permutation importance bo'yicha eng yaxshi 10 ta feature."""
    sc, m = fit_scaled(Lasso(alpha=0.001, max_iter=10000), a, X_COLS)
    res = permutation_importance(m, sc.transform(b[X_COLS]), b["log_price"],
                                 n_repeats=5, random_state=SEED, n_jobs=-1)
    return pd.Series(res.importances_mean, index=X_COLS).nlargest(10).index.tolist()


def sel_shap(a, b):
    """SHAP qiymatlari bo'yicha eng yaxshi 10 ta feature."""
    import shap
    sc, m = fit_scaled(Lasso(alpha=0.001, max_iter=10000), a, X_COLS)
    Xa = sc.transform(a[X_COLS])
    bg = Xa[np.random.default_rng(SEED).choice(len(Xa), 200, replace=False)]
    sv = shap.LinearExplainer(m, bg).shap_values(sc.transform(b[X_COLS])[:1000])
    return pd.Series(np.abs(sv).mean(0), index=X_COLS).nlargest(10).index.tolist()


selectors = {"lasso_koef": sel_lasso, "filter_nan_korr": sel_filter,
             "permutation": sel_permutation, "shap": sel_shap}

# Barqarorlik: har bir usul train'ning 3 ta bootstrap namunasida takrorlanadi
rows, chosen = [], {}
for name, sel in selectors.items():
    for seed in range(3):
        boot = tr.sample(frac=1, replace=True, random_state=seed)
        t0 = time.perf_counter()
        cols = sel(boot, va)
        dt = time.perf_counter() - t0
        m = evaluate(Lasso(alpha=0.001, max_iter=10000), cols, boot, te)
        rows.append({"usul": name, "seed": seed, "tanlash_vaqti_s": dt, **m})
        chosen.setdefault(name, []).append(set(cols))


def jaccard_stability(sets):
    """Har juft tanlov orasidagi Jaccard o'xshashligining o'rtachasi (1 = to'liq barqaror)."""
    pairs = [(i, j) for i in range(len(sets)) for j in range(i + 1, len(sets))]
    return np.mean([len(sets[i] & sets[j]) / len(sets[i] | sets[j]) for i, j in pairs])


res = pd.DataFrame(rows)
fs_summary = res.groupby("usul").agg(R2=("R2", "mean"), MAE=("MAE", "mean"),
                                     vaqt_s=("tanlash_vaqti_s", "mean"))
fs_summary["barqarorlik_jaccard"] = [jaccard_stability(chosen[m]) for m in fs_summary.index]
print("\nFeature selection taqqoslash:\n", fs_summary.round(4))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
fs_summary["R2"].plot.bar(ax=axes[0], title="Test R² (eng yaxshi 10 feature)")
fs_summary["vaqt_s"].plot.bar(ax=axes[1], title="Tanlash vaqti (s)")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "feature_selection.png"), dpi=120)
plt.show()

# %% [6] ElasticNet uchun hiperparametrlarni optimallashtirish
def fit_enet_predict(alpha, l1, a, b, cols=X_COLS):
    """ElasticNet o'rgatib, b qismi uchun bashorat qaytaradi."""
    sc, m = fit_scaled(ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=10000), a, cols)
    return m.predict(sc.transform(b[cols]))


def val_rmse(alpha, l1):
    return np.sqrt(mean_squared_error(va["log_price"], fit_enet_predict(alpha, l1, tr, va)))


def test_metrics(alpha, l1):
    pred = fit_enet_predict(alpha, l1, tr, te)
    return {"test_RMSE": np.sqrt(mean_squared_error(te["log_price"], pred)),
            "test_R2": r2_score(te["log_price"], pred)}


BUDGET = 54  # uchala usul uchun baholashlar soni bir xil

# Grid search: 9 ta alpha x 6 ta l1_ratio = 54
alphas = np.logspace(-4, 0, 9)
l1s = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
t0 = time.perf_counter()
grid = [(a, l, val_rmse(a, l)) for a in alphas for l in l1s]
grid_time = time.perf_counter() - t0
best_grid = min(grid, key=lambda x: x[2])

# Random search: 54 ta tasodifiy nuqta
rng = np.random.default_rng(SEED)
t0 = time.perf_counter()
rand = []
for _ in range(BUDGET):
    a, l = 10 ** rng.uniform(-4, 0), rng.uniform(0.05, 1.0)
    rand.append((a, l, val_rmse(a, l)))
rand_time = time.perf_counter() - t0
best_rand = min(rand, key=lambda x: x[2])


# Optuna (TPE, Bayes'ga yaqin usul), 54 ta trial
def objective(trial):
    a = trial.suggest_float("alpha", 1e-4, 1.0, log=True)
    l = trial.suggest_float("l1_ratio", 0.05, 1.0)
    return val_rmse(a, l)


study = optuna.create_study(direction="minimize",
                            sampler=optuna.samplers.TPESampler(seed=SEED))
t0 = time.perf_counter()
study.optimize(objective, n_trials=BUDGET)
optuna_time = time.perf_counter() - t0

report = pd.DataFrame([
    {"usul": "grid", "alpha": best_grid[0], "l1_ratio": best_grid[1],
     "val_RMSE": best_grid[2], "vaqt_s": grid_time,
     **test_metrics(best_grid[0], best_grid[1])},
    {"usul": "random", "alpha": best_rand[0], "l1_ratio": best_rand[1],
     "val_RMSE": best_rand[2], "vaqt_s": rand_time,
     **test_metrics(best_rand[0], best_rand[1])},
    {"usul": "optuna", "alpha": study.best_params["alpha"],
     "l1_ratio": study.best_params["l1_ratio"], "val_RMSE": study.best_value,
     "vaqt_s": optuna_time,
     **test_metrics(study.best_params["alpha"], study.best_params["l1_ratio"])},
]).set_index("usul")
print("\nHiperparametr qidiruvi natijalari:\n", report.round(4))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].scatter([g[0] for g in grid], [g[1] for g in grid], c=[g[2] for g in grid], label="grid")
axes[0].scatter([r[0] for r in rand], [r[1] for r in rand], marker="x", c="red", label="random")
axes[0].set_xscale("log"); axes[0].set_xlabel("alpha"); axes[0].set_ylabel("l1_ratio")
axes[0].set_title("Qidirilgan nuqtalar (rang = validatsiya RMSE)"); axes[0].legend()
axes[1].plot([t.value for t in study.trials], marker=".")
axes[1].set_title("Optuna: har bir trial uchun validatsiya RMSE"); axes[1].set_xlabel("trial")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "hiperparametr_qidiruv.png"), dpi=120)
plt.show()

# %% [7] Optuna + cross-validation (building_id bo'yicha GroupKFold)
cv_folds = group_kfold_indices(tr["building_id"].values, K)


def cv_objective(trial):
    """Har bir trial uchun GroupKFold foldlari bo'yicha o'rtacha RMSE."""
    a = trial.suggest_float("alpha", 1e-4, 1.0, log=True)
    l = trial.suggest_float("l1_ratio", 0.05, 1.0)
    scores = []
    for tr_i, va_i in cv_folds:
        fold_tr, fold_va = tr.iloc[tr_i], tr.iloc[va_i]
        pred = fit_enet_predict(a, l, fold_tr, fold_va)
        scores.append(np.sqrt(mean_squared_error(fold_va["log_price"], pred)))
    return np.mean(scores)


cv_study = optuna.create_study(direction="minimize",
                               sampler=optuna.samplers.TPESampler(seed=SEED))
cv_study.optimize(cv_objective, n_trials=30)
best = cv_study.best_params
print("\nOptuna + GroupKFold eng yaxshi parametrlar:",
      {k: round(v, 5) for k, v in best.items()},
      "CV RMSE:", round(cv_study.best_value, 4))
print("Test metrikalari:", test_metrics(best["alpha"], best["l1_ratio"]))
