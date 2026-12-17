"""KuaiRec data checks (read-only). Usage: python checks.py [data_dir]

Reads the KuaiRec 2.0 CSVs and prints sections Setup, A-G. Never writes to the data folder.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

ROOT = Path(__file__).resolve().parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else None
EXPECTED = ["big_matrix.csv", "small_matrix.csv", "user_features_raw.csv",
            "kuairec_caption_category.csv", "video_raw_categories_multi.csv"]


def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100, flush=True)


def pct(s, qs=(0, 5, 25, 50, 75, 90, 99, 100)):
    s = pd.Series(s).dropna()
    out = {f"p{q}": np.percentile(s, q) for q in qs}
    out["mean"] = s.mean()
    out["n"] = len(s)
    return pd.Series(out).round(3)


# ------------------------------------------------------------------ Setup: locate files
hdr("SETUP: locate files")
found = {}
search_root = DATA if DATA else ROOT
for name in EXPECTED:
    hits = sorted(search_root.rglob(name))
    print(f"{name:35s} -> {[str(h) for h in hits] or 'MISSING'}")
    if hits:
        found[name] = hits[0]
missing = [n for n in EXPECTED if n not in found]
print("Missing files:", missing or "none")

# ------------------------------------------------------------------ Setup: schema preview
hdr("SETUP: columns / dtypes / first 3 rows (dtypes inferred by pandas on first 10k rows)")
for name, p in found.items():
    # caption file contains 4 stray '\r' inside captions -> split rows on '\n' only
    df = pd.read_csv(p, nrows=10_000, lineterminator="\n")
    print(f"\n--- {name}  ({p.stat().st_size/1e6:.1f} MB)")
    print(df.dtypes.to_string())
    print(df.head(3).to_string())

# ------------------------------------------------------------------ Load
t0 = time.time()
MAT_DT = {"user_id": "int32", "video_id": "int32", "play_duration": "float64",
          "video_duration": "float64", "timestamp": "float64", "watch_ratio": "float64"}
small = pd.read_csv(found["small_matrix.csv"], dtype=MAT_DT)
big = pd.read_csv(found["big_matrix.csv"], dtype=MAT_DT,
                  usecols=["user_id", "video_id", "play_duration", "video_duration",
                           "time", "date", "timestamp", "watch_ratio"])
uf = pd.read_csv(found["user_features_raw.csv"])
cap = pd.read_csv(found["kuairec_caption_category.csv"], dtype={"manual_cover_text": str, "caption": str},
                  keep_default_na=False, na_values=[], lineterminator="\n")  # keep raw strings; we classify emptiness ourselves
cats = pd.read_csv(found["video_raw_categories_multi.csv"])
print(f"\nLoaded all files in {time.time()-t0:.0f}s")

hdr("SETUP: full-file shapes, NaN counts, units")
for nm, df in [("small", small), ("big", big), ("user_features_raw", uf), ("caption", cap), ("cats_multi", cats)]:
    print(f"{nm:18s} shape={df.shape}")
for nm, df in [("small", small), ("big", big)]:
    print(f"\n{nm}: NaN per column:\n{df.isna().sum().to_string()}")
    print(f"{nm}: users={df.user_id.nunique()}, videos={df.video_id.nunique()}")
    # units: check watch_ratio == play/video, and timestamp vs time string
    m = df.video_duration > 0
    rel = (df.loc[m, "play_duration"] / df.loc[m, "video_duration"] - df.loc[m, "watch_ratio"]).abs()
    print(f"{nm}: max |play/video - watch_ratio| = {rel.max():.2e}")
    samp = df.dropna(subset=["time", "timestamp"]).head(5)
    ts_utc = pd.to_datetime(samp.timestamp, unit="s", utc=True)
    tstr = pd.to_datetime(samp.time)
    offs = (tstr.values - ts_utc.dt.tz_localize(None).values) / np.timedelta64(1, "h")
    print(f"{nm}: timestamp (unix s) vs 'time' string offset in hours: {np.unique(np.round(offs, 3))}")
    print(f"{nm}: play_duration p50={df.play_duration.median():.0f}, video_duration p50={df.video_duration.median():.0f} "
          f"(values ~1e4 -> milliseconds)")

# ------------------------------------------------------------------ Teens
hdr("SETUP: age buckets and teen definition")
print(uf.age_range.value_counts(dropna=False).to_string())
teen_label = [a for a in uf.age_range.dropna().unique() if str(a).startswith("12")]
print("Teen bucket label(s):", teen_label)
small_users = np.sort(small.user_id.unique())
small_videos = np.sort(small.video_id.unique())
age = uf.set_index("user_id").age_range
teen_all = set(uf.loc[uf.age_range.isin(teen_label), "user_id"])
teens = np.array([u for u in small_users if u in teen_all])
others = np.array([u for u in small_users if u not in teen_all])
print(f"teens in small matrix={len(teens)}, others={len(others)}")
grp = pd.Series("other", index=small_users)
grp[teens] = "teen"

# ------------------------------------------------------------------ A
hdr("A. Age labels")
print("user_features_raw: rows", len(uf), "unique user_id", uf.user_id.nunique())
big_users = np.sort(big.user_id.unique())
for nm, us in [("small", small_users), ("big", big_users)]:
    vc = age.reindex(us).value_counts(dropna=False)
    print(f"\n{nm}-matrix users ({len(us)}): age_range counts\n{vc.to_string()}")
    print(f"{nm}: users without a row in user_features_raw = {(~pd.Index(us).isin(uf.user_id)).sum()}; "
          f"with NaN age_range = {age.reindex(us).isna().sum()}")
print("user_features_raw users not in big matrix:", (~uf.user_id.isin(big_users)).sum())

# ------------------------------------------------------------------ B
hdr("B. Overlap between matrices")
K = 100_000
assert big.video_id.max() < K and small.video_id.max() < K
skey = small.user_id.astype(np.int64) * K + small.video_id
bkey = big.user_id.astype(np.int64) * K + big.video_id
print("small rows", len(small), "unique pairs", skey.nunique(), "dup pairs in small", skey.duplicated().sum())
both = np.intersect1d(skey.unique(), bkey.unique())
print("user-video pairs in BOTH matrices:", len(both))
print("small videos in big:", np.isin(small_videos, big.video_id.unique()).sum(), "/", len(small_videos))
print("small users in big:", np.isin(small_users, big_users).sum(), "/", len(small_users))
dup = bkey.duplicated(keep=False)
print("big rows", len(big), "unique pairs", bkey.nunique(),
      "| extra (repeat) rows =", int(bkey.duplicated().sum()),
      "| distinct pairs with >1 row =", int(bkey[dup].nunique()),
      "| users affected =", big.user_id[dup].nunique())
dup_teen = big.user_id[dup].isin(teens)
print("  of which teens affected:", big.user_id[dup][dup_teen].nunique())
# big rows restricted to small-matrix block
blk = big.user_id.isin(small_users) & big.video_id.isin(small_videos)
print("big rows inside small users x small videos block:", int(blk.sum()))

# ------------------------------------------------------------------ C
hdr("C. Big-matrix history of teens")
cnt = big.user_id.value_counts().reindex(small_users, fill_value=0)
for g in ["teen", "other"]:
    c = cnt[grp == g]
    print(f"\n{g} (n={len(c)}) interactions per user:")
    print(pct(c, (0, 5, 25, 50, 75, 95, 100)).to_string())
    for th in (10, 20, 50):
        print(f"  <{th}: {(c < th).sum()}")
# also unique videos and history outside small-video set
nuniq = big.groupby("user_id").video_id.nunique().reindex(small_users, fill_value=0)
outside = big[~big.video_id.isin(small_videos)].user_id.value_counts().reindex(small_users, fill_value=0)
for g in ["teen", "other"]:
    print(f"{g}: median unique videos={nuniq[grp==g].median():.0f}, "
          f"median interactions on videos outside small set={outside[grp==g].median():.0f}")

# ------------------------------------------------------------------ D
hdr("D. Sessions in the big matrix")
ts = big.timestamp.dropna()
print("timestamp NaN:", big.timestamp.isna().sum())
print("min/max:", pd.to_datetime(ts.min(), unit="s"), pd.to_datetime(ts.max(), unit="s"), "(UTC)")
frac = (ts * 1000).round() % 1000
print("share of timestamps with non-zero ms part:", round((frac != 0).mean(), 4), "-> ms resolution" )
print("date range (date col):", big.date.min(), big.date.max())
b = big[big.user_id.isin(small_users)].dropna(subset=["timestamp"]).sort_values(["user_id", "timestamp"], kind="stable")
d = b.timestamp.diff()
new_user = b.user_id.ne(b.user_id.shift())
print("same-user consecutive gaps (s): ", pct(d[~new_user], (0, 1, 50, 99, 100)).to_dict())
print("exactly-equal consecutive timestamps (same user):", int(((d == 0) & ~new_user).sum()))
for gap_min in (10, 30, 60):
    sid = (new_user | (d > gap_min * 60)).cumsum()
    s = b.assign(sid=sid.values).groupby("sid").agg(
        user_id=("user_id", "first"), n=("video_id", "size"),
        play_min=("play_duration", lambda x: x.sum() / 60000),
        span_min=("timestamp", lambda x: (x.max() - x.min()) / 60))
    s["grp"] = grp.reindex(s.user_id).values
    print(f"\n--- gap = {gap_min} min: total sessions {len(s)}")
    rows = []
    for g in ["teen", "other"]:
        sg = s[s.grp == g]
        spu = sg.groupby("user_id").size()
        for metric, vals in [("sessions/user", spu), ("videos/session", sg.n),
                             ("play-min/session", sg.play_min), ("wall-min/session", sg.span_min)]:
            q = np.percentile(vals, [25, 50, 75, 90, 100])
            rows.append([g, metric, *np.round(q, 1)])
    print(pd.DataFrame(rows, columns=["group", "metric", "p25", "median", "p75", "p90", "max"]).to_string(index=False))
del b, d

# ------------------------------------------------------------------ E
hdr("E. Missing pairs in the small matrix")
U, V = len(small_users), len(small_videos)
npairs = skey.nunique()
print(f"users={U} videos={V} cells={U*V} observed pairs={npairs} density={npairs/(U*V):.5f} missing={U*V-npairs}")
miss = V - small.groupby("user_id").video_id.nunique().reindex(small_users)
for g in ["teen", "other"]:
    m = miss[grp == g]
    print(f"{g}: missing videos per user min={m.min()} median={m.median()} mean={m.mean():.1f} max={m.max()} "
          f"| users with 0 missing={(m==0).sum()}")
vmiss = U - small.groupby("video_id").user_id.nunique()
print("missing users per video: min/median/max", vmiss.min(), vmiss.median(), vmiss.max())

# ------------------------------------------------------------------ F
hdr("F. Watch ratio and durations")
for nm, df in [("small", small), ("big", big)]:
    wr = df.watch_ratio.dropna()
    q = np.percentile(wr, [50, 75, 90, 99, 99.9])
    print(f"\n[{nm}] watch_ratio n={len(wr)} p50={q[0]:.3f} p75={q[1]:.3f} p90={q[2]:.3f} "
          f"p99={q[3]:.3f} p99.9={q[4]:.3f} max={wr.max():.2f}")
    for lab, mask in [("==0", wr == 0), (">1", wr > 1), (">2", wr > 2), (">5", wr > 5), (">10", wr > 10)]:
        print(f"   {lab:4s}: {int(mask.sum()):>10d}  ({mask.mean()*100:.3f}%)")
    print(f"   play_duration (ms): {pct(df.play_duration, (0, 50, 90, 99, 100)).to_dict()}")
    print(f"   video_duration (ms): {pct(df.video_duration, (0, 1, 50, 99, 100)).to_dict()}")
    print(f"   video_duration NaN={df.video_duration.isna().sum()} zero={(df.video_duration==0).sum()} "
          f"| play_duration NaN={df.play_duration.isna().sum()} zero={(df.play_duration==0).sum()}")
    for k in (5, 10, 50):
        print(f"   rows with play > {k}x video: {(df.play_duration > k * df.video_duration).sum()}")
    print(f"   rows with play > 10 min over video length: {((df.play_duration - df.video_duration) > 600_000).sum()}")
    # per-video consistency of video_duration
    nvd = df.groupby("video_id").video_duration.nunique()
    print(f"   videos with >1 distinct video_duration value: {(nvd > 1).sum()} / {len(nvd)}")

vd = small.groupby("video_id").video_duration.median()
print("\nSmall-matrix videos: video duration (s) percentiles:")
print((pct(vd / 1000, (0, 5, 25, 50, 75, 95, 99, 100))).to_string())
print("\nTop-5 rows by watch_ratio (small):")
print(small.nlargest(5, "watch_ratio")[["user_id", "video_id", "play_duration", "video_duration", "watch_ratio"]].to_string(index=False))
print("Top-5 rows by watch_ratio (big):")
print(big.nlargest(5, "watch_ratio")[["user_id", "video_id", "play_duration", "video_duration", "watch_ratio"]].to_string(index=False))
vmean = small.groupby("video_id").agg(mean_wr=("watch_ratio", "mean"), dur_s=("video_duration", lambda x: x.median() / 1000))
print("Top-5 small videos by mean watch_ratio:")
print(vmean.nlargest(5, "mean_wr").round(2).to_string())
print("teen vs other watch_ratio median (small):",
      small.groupby(small.user_id.isin(teens)).watch_ratio.median().rename({True: "teen", False: "other"}).round(3).to_dict())

# ------------------------------------------------------------------ G
hdr("G. Caption coverage (small-matrix videos)")
print("caption file rows", len(cap), "unique video_id", cap.video_id.nunique())
c = cap[cap.video_id.isin(small_videos)].drop_duplicates("video_id").set_index("video_id").reindex(small_videos)
print("small videos with a row in caption file:", c.caption.notna().sum() if "caption" in c else 0,
      "/ rows absent:", c.isna().all(axis=1).sum())
for col in ["caption", "manual_cover_text"]:
    vc = c[col].fillna("<NaN>").str.strip().value_counts()
    print(f"\nTop frequent {col} values (small videos):\n{vc.head(8).to_string()}")
PLACEHOLDERS = {"", "UNKNOWN", "nan", "NaN", "None", "null", "NULL", "<NaN>"}


def nonempty(s):
    t = s.fillna("").astype(str).str.strip()
    return ~t.isin(PLACEHOLDERS)


found_ph = set()
for col in ["caption", "manual_cover_text"]:
    t = c[col].fillna("<NaN>").astype(str).str.strip()
    found_ph |= set(t[t.isin(PLACEHOLDERS)].unique())
print("\nPlaceholder/empty values found:", sorted(found_ph))
hc, ht = nonempty(c.caption), nonempty(c.manual_cover_text)
tab = pd.Series({"caption": hc.sum(), "cover_text": ht.sum(), "both": (hc & ht).sum(),
                 "either": (hc | ht).sum(), "neither": (~hc & ~ht).sum(), "total": len(c)})
print(tab.to_string())
L = c.caption[hc].str.strip().str.len()
print("caption length (chars, non-empty only):", pct(L, (0, 5, 25, 50, 75, 95, 100)).to_dict())
Lt = c.manual_cover_text[ht].str.strip().str.len()
print("cover text length (chars, non-empty only):", pct(Lt, (0, 50, 95, 100)).to_dict())
print("topic_tag non-empty ('[]' = empty):", (~c.topic_tag.fillna("[]").str.strip().isin(["[]", ""])).sum())
print("small videos with >=1 row in video_raw_categories_multi:",
      np.isin(small_videos, cats.video_id.unique()).sum(), "/", len(small_videos))
print("video_raw_categories_multi: rows", len(cats), "videos", cats.video_id.nunique())

hdr("EXTRA: follow-up on anomalies")
# 1. big: date column vs timestamp (UTC+8 local)
loc_date = pd.to_datetime(big.timestamp, unit="s") + pd.Timedelta(hours=8)
loc_int = loc_date.dt.year * 10000 + loc_date.dt.month * 100 + loc_date.dt.day
mism = loc_int != big.date
print(f"big: rows where date col != local(UTC+8) date of timestamp: {int(mism.sum())} ({mism.mean()*100:.3f}%)")
print("big: local-date range of timestamps:", loc_int.min(), loc_int.max())
print("big: rows with timestamp before 2020-07-05 local:", int((loc_int < 20200705).sum()),
      "| after 2020-09-05:", int((loc_int > 20200905).sum()), "| users affected:",
      big.user_id[(loc_int < 20200705) | (loc_int > 20200905)].nunique())
print("big: per-row 'time' string vs date col mismatch:",
      int((big.time.str[:10].str.replace("-", "").astype(int) != big.date).sum()))
del loc_date, loc_int
# 2. small: time span and NaN-timestamp rows
st = small.timestamp.dropna()
print("small: timestamp span (UTC):", pd.to_datetime(st.min(), unit="s"), "->", pd.to_datetime(st.max(), unit="s"))
print("small: date col range:", small.date.min(), small.date.max())
nt = small.timestamp.isna()
print(f"small: NaN-timestamp rows={int(nt.sum())}, users affected={small.user_id[nt].nunique()}, "
      f"videos affected={small.video_id[nt].nunique()}, watch_ratio median among them={small.watch_ratio[nt].median():.3f}, "
      f"zero-play share among them={(small.play_duration[nt]==0).mean():.3f}")
# 3. big duplicates: exact copies or repeat views?
dcols = ["user_id", "video_id", "timestamp"]
print("big: exact duplicate rows (all cols):", int(big.duplicated().sum()),
      "| duplicate (user,video,timestamp):", int(big.duplicated(dcols).sum()))
rep = big.assign(k=bkey)[dup].groupby("k").size()
print("big: rows per duplicated pair: ", rep.value_counts().sort_index().head(6).to_dict(), "max", rep.max())
# 4. video_duration variation within a video
g = small.groupby("video_id").video_duration
spread = (g.max() - g.min())
print("small: per-video video_duration spread (ms), videos with spread>0:", int((spread > 0).sum()),
      "| spread percentiles p50/p90/p99/max:", np.percentile(spread[spread > 0], [50, 90, 99, 100]).round(0))
# 5. '...' captions and 0-12 bucket
print("captions equal to '...':", int((c.caption.fillna('').str.strip() == "...").sum()))
print("0-12 / UNKNOWN age users in small:", int(age.reindex(small_users).isin(["0-12", "UNKNOWN"]).sum()))
print("big: users with interactions on small-matrix videos:", big.user_id[big.video_id.isin(small_videos)].nunique(),
      "| of those in small:", big.user_id[big.video_id.isin(small_videos) & big.user_id.isin(small_users)].nunique())

hdr("DONE")
