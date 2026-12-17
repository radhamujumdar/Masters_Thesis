"""KuaiRec feasibility checks for the teen / adult recommender-evaluation experiment.

Usage:  python feasibility_check.py [data_dir]
Writes everything it prints to feasibility_report.txt (UTF-8) next to this script.
Read-only with respect to the data: no data file is modified.
"""
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 200)

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "feasibility_report.txt"
NEEDED = ["big_matrix.csv", "small_matrix.csv", "user_features_raw.csv", "kuairec_caption_category.csv"]
SEED = 42
HIST_LEN = 50


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s):
        self.f.write(s)
        try:
            self.out.write(s)
        except UnicodeEncodeError:  # Windows consoles without UTF-8
            self.out.write(s.encode("ascii", "replace").decode())

    def flush(self):
        self.f.flush()
        self.out.flush()


sys.stdout = Tee(REPORT)


def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100, flush=True)


def dist(x, qs=(0, 25, 50, 75, 90, 99, 100)):
    x = pd.Series(x).dropna().astype(float)
    d = {"n": len(x), "mean": x.mean()}
    d.update({("min" if q == 0 else "max" if q == 100 else f"p{q}"): np.percentile(x, q) for q in qs})
    return pd.Series(d).round(4)


def key(u, v):
    return u.astype(np.int64) * 1_000_000 + v.astype(np.int64)


# ============================================================================ SETUP
hdr("SETUP: locate files")
search_root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
F = {}
for name in NEEDED:
    hits = sorted(p for p in search_root.rglob(name) if "KuaiRec" in str(p) or len(sys.argv) > 1)
    print(f"{name:32s} -> {str(hits[0]) if hits else 'MISSING'}" + (f"  (+{len(hits)-1} more)" if len(hits) > 1 else ""))
    if hits:
        F[name] = hits[0]
missing = [n for n in NEEDED if n not in F]
print("Missing:", missing or "none")
if missing:
    sys.exit("Cannot continue without all four files.")
tr_hits = sorted(search_root.rglob("category_translations_en.csv"))
print("Optional category_translations_en.csv:", tr_hits[0] if tr_hits else "not found")

t0 = time.time()
small = pd.read_csv(F["small_matrix.csv"],
                    usecols=["user_id", "video_id", "play_duration", "video_duration", "date", "timestamp", "watch_ratio"],
                    dtype={"user_id": "int32", "video_id": "int32", "play_duration": "float64",
                           "video_duration": "float64", "date": "float64", "timestamp": "float64", "watch_ratio": "float64"})
big = pd.read_csv(F["big_matrix.csv"], usecols=["user_id", "video_id", "date", "timestamp"],
                  dtype={"user_id": "int32", "video_id": "int32", "date": "float64", "timestamp": "float64"})
uf = pd.read_csv(F["user_features_raw.csv"], usecols=["user_id", "age_range"], keep_default_na=False, na_values=[""])
print(f"Loaded matrices + user features in {time.time()-t0:.0f}s: small={small.shape}, big={big.shape}, users={uf.shape}")
print("NaN per column (small):", small.isna().sum().to_dict())
print("NaN per column (big):  ", big.isna().sum().to_dict())
print("Units: play_duration / video_duration are milliseconds (median video_duration in small = "
      f"{small.video_duration.median():.0f}); converted to seconds below.")

small_users = np.sort(small.user_id.unique())
small_videos = np.sort(small.video_id.unique())
big_users = np.sort(big.user_id.unique())
big_videos = np.sort(big.video_id.unique())
print(f"small: {len(small_users)} users x {len(small_videos)} videos | big: {len(big_users)} users x {len(big_videos)} videos")

# ============================================================================ 1
hdr("CHECK 1. Age labels (user_features_raw.csv)")
print(f"rows={len(uf)}, unique user_id={uf.user_id.nunique()}")
vc = uf.age_range.value_counts(dropna=False)
print("Every distinct age_range value (repr shows exact spelling), incl. missing:")
for lab, n in vc.items():
    print(f"   {lab!r:12s} {n:6d}")
print(f"   missing (NaN/blank): {uf.age_range.isna().sum()}")


def lower_bound(lab):
    m = re.match(r"^\s*(\d+)", str(lab))
    return int(m.group(1)) if m else None


def upper_bound(lab):
    s = str(lab)
    if s.strip().endswith("+"):
        return np.inf
    m = re.match(r"^\s*\d+\s*-\s*(\d+)", s)
    return int(m.group(1)) if m else None


labels = [l for l in vc.index if isinstance(l, str)]
teen_labels = [l for l in labels if lower_bound(l) is not None and lower_bound(l) >= 12 and upper_bound(l) <= 17]
adult_labels = [l for l in labels if lower_bound(l) is not None and lower_bound(l) >= 18]
other_labels = [l for l in labels if l not in teen_labels + adult_labels]
print(f"\nTeen bucket(s) (fully inside 12-17): {teen_labels}")
print(f"Adult buckets (lower bound >= 18):   {adult_labels}")
print(f"Neither teen nor adult:              {other_labels} (+ missing)")
overlap = [l for l in labels if lower_bound(l) is not None and lower_bound(l) < 12 and (upper_bound(l) or 0) >= 12]
if overlap:
    print(f"NOTE: bucket(s) {overlap} overlap age 12 at the boundary; 12-year-olds may sit in either bucket.")
age = uf.set_index("user_id").age_range
teen_all = set(uf.user_id[uf.age_range.isin(teen_labels)])
adult_all = set(uf.user_id[uf.age_range.isin(adult_labels)])
print(f"Overall: teens={len(teen_all)}, adults(18+)={len(adult_all)}, other/unknown={len(uf)-len(teen_all)-len(adult_all)}")

# ============================================================================ 2
hdr("CHECK 2. Teens and adults in small_matrix")
no_feat = (~pd.Index(small_users).isin(uf.user_id)).sum()
print(f"small_matrix users without a user_features_raw row: {no_feat}")
print("age_range of the", len(small_users), "small_matrix users:")
print(age.reindex(small_users).value_counts(dropna=False).to_string())
teens = np.array([u for u in small_users if u in teen_all])
adults = np.array([u for u in small_users if u in adult_all])
fallback_label = [l for l in labels if lower_bound(l) == 18]
fallback = np.array([u for u in small_users if age.get(u) in fallback_label])
n_t = len(teens)
verdict2 = "PASS" if n_t >= 100 else "WARN" if n_t >= 50 else "FAIL"
print(f"\nTEENS in small_matrix  = {n_t}  -> {verdict2} (PASS>=100, WARN 50-99, FAIL<50)")
print(f"ADULTS in small_matrix = {len(adults)}")
print(f"Fallback {fallback_label} in small_matrix = {len(fallback)}")
grp = pd.Series("other", index=small_users)
grp[adults] = "adult"
grp[teens] = "teen"

# ============================================================================ 3
hdr("CHECK 3. Response coverage in small_matrix")
skey = key(small.user_id, small.video_id)
ndup = int(skey.duplicated().sum())
print(f"small rows={len(small)}, unique (user,video) pairs={skey.nunique()}, duplicate rows={ndup}")
if ndup:
    d = small[skey.duplicated(keep=False)].sort_values(["user_id", "video_id"])
    same = d.groupby(["user_id", "video_id"])[["play_duration", "video_duration", "watch_ratio"]].nunique().max(axis=1).eq(1)
    print(f"   duplicated pairs={d.groupby(['user_id','video_id']).ngroups}, of which identical in play/video/watch_ratio: {int(same.sum())}")
    print("   first examples:\n", d.head(6).to_string(index=False))
    print(f"   duplicates among teen rows: {int(skey[small.user_id.isin(teens)].duplicated().sum())}")
NV = len(small_videos)
cov = small.groupby("user_id").video_id.nunique().reindex(small_users) / NV
for g in ["teen", "adult"]:
    c = cov[grp == g]
    print(f"{g:5s}: share of the {NV} videos with a recorded interaction: min={c.min():.4f} median={c.median():.4f} "
          f"max={c.max():.4f} | users at 100%: {(c >= 1).sum()} | missing videos per user median={(NV*(1-c)).median():.0f} max={(NV*(1-c)).max():.0f}")
is_teen_row = small.user_id.isin(teens)
is_adult_row = small.user_id.isin(adults)
for nm, m in [("teen rows", is_teen_row), ("adult rows", is_adult_row), ("all small rows", slice(None))]:
    wr = small.watch_ratio[m].dropna()
    print(f"\nwatch_ratio [{nm}]:")
    print("   " + dist(wr, (0, 25, 50, 75, 90, 99, 100)).to_dict().__repr__())
    print(f"   share >1 = {(wr > 1).mean():.4f} | share >=2 = {(wr >= 2).mean():.4f} | share ==0 = {(wr == 0).mean():.4f}"
          f" | share >=5 = {(wr >= 5).mean():.5f}")
print("\nplay_duration (seconds) [teen rows]:", dist(small.play_duration[is_teen_row] / 1000, (0, 25, 50, 75, 90, 99, 100)).to_dict())
print("video_duration (seconds) [teen rows]:", dist(small.video_duration[is_teen_row] / 1000, (0, 25, 50, 75, 90, 99, 100)).to_dict())
vdur = small.groupby("video_id").video_duration.median() / 1000
print("video_duration (seconds) [per video, the pool]:", dist(vdur, (0, 25, 50, 75, 90, 99, 100)).to_dict())
nvd = small.groupby("video_id").video_duration.nunique()
print(f"videos whose video_duration differs across rows: {(nvd > 1).sum()} / {len(nvd)}")
print(f"rows with video_duration 0 or NaN: {int((small.video_duration.fillna(0) == 0).sum())}")

# ============================================================================ 4
hdr("CHECK 4. Overlap between big_matrix and small_matrix")
bkey = key(big.user_id, big.video_id)
sset = np.unique(skey.values)
in_small = np.isin(bkey.values, sset)
print(f"big rows whose (user,video) pair is also in small: {int(in_small.sum())} / {len(big)} ({in_small.mean()*100:.2f}%)")
print(f"   distinct such pairs: {len(np.intersect1d(np.unique(bkey.values), sset))}")
print(f"small users also in big:  {np.isin(small_users, big_users).sum()} / {len(small_users)}")
print(f"small videos also in big: {np.isin(small_videos, big_videos).sum()} / {len(small_videos)}")
print(f"big rows whose video is in the small pool: {int(big.video_id.isin(small_videos).sum())} "
      f"({big.video_id.isin(small_videos).mean()*100:.2f}%)")
bdup = int(bkey.duplicated().sum())
print(f"big duplicate (user,video) rows (repeat views): {bdup}")


def tsrange(df):
    ts = pd.to_datetime(df.timestamp.dropna(), unit="s", utc=True).dt.tz_convert("Asia/Shanghai")
    return f"date col {int(df.date.min())} -> {int(df.date.max())} | timestamp (Beijing time) {ts.min():%Y-%m-%d %H:%M} -> {ts.max():%Y-%m-%d %H:%M}"


print("big   range:", tsrange(big))
print("small range:", tsrange(small))
print(f"small rows with missing timestamp/date: {int(small.timestamp.isna().sum())}")

# ============================================================================ 5
hdr(f"CHECK 5. Starting histories: big_matrix interactions per small_matrix user (target {HIST_LEN})")
cnt = big.user_id.value_counts().reindex(small_users, fill_value=0)
nuniq = big.groupby("user_id").video_id.nunique().reindex(small_users, fill_value=0)
for g in ["teen", "adult"]:
    c = cnt[grp == g]
    print(f"{g:5s} (n={len(c)}) interactions: " + str(dist(c, (0, 5, 25, 50, 75, 100)).to_dict()))
    print(f"        share with >= {HIST_LEN}: {(c >= HIST_LEN).mean():.4f} ({(c >= HIST_LEN).sum()}/{len(c)}) | "
          f"median unique videos: {nuniq[grp == g].median():.0f}")
# What would a 50-most-recent history look like?
b = big[big.user_id.isin(small_users)].assign(k=bkey[big.user_id.isin(small_users)].values)
b = b.sort_values(["user_id", "timestamp"], kind="stable")
hist = b.groupby("user_id", sort=False).tail(HIST_LEN)
hist = hist.assign(pair_in_small=np.isin(hist.k.values, sset), video_in_pool=hist.video_id.isin(small_videos))
first_small = small.groupby("user_id").timestamp.min()
last_small = small.groupby("user_id").timestamp.max()
hist = hist.assign(after_small_end=hist.timestamp.values > last_small.reindex(hist.user_id).values)
print(f"Full big_matrix rows of small_matrix users on pool videos: {int(b.video_id.isin(small_videos).sum())} / {len(b)}"
      f" | other users' big rows on pool videos: {big.video_id.isin(small_videos)[~big.user_id.isin(small_users)].mean():.4f}")
print(f"\nIf history = last {HIST_LEN} big_matrix rows per user (sorted by timestamp):")
for g in ["teen", "adult"]:
    h = hist[hist.user_id.isin(grp.index[grp == g])]
    per = h.groupby("user_id")[["pair_in_small", "video_in_pool", "after_small_end"]].mean()
    hstart = pd.to_datetime(h.groupby("user_id").timestamp.min(), unit="s", utc=True).dt.tz_convert("Asia/Shanghai")
    print(f"  {g:5s}: share of history rows whose video is in the 3,327 pool: {h.video_in_pool.mean():.4f}"
          f" | whose (user,video) pair is also a small_matrix response: {h.pair_in_small.mean():.4f}")
    print(f"         share of history rows AFTER the user's last small_matrix interaction: {h.after_small_end.mean():.4f}"
          f" | history start date (Beijing) median {hstart.median():%Y-%m-%d}, min {hstart.min():%Y-%m-%d}")
del b, hist

# ============================================================================ 6
hdr("CHECK 6. Caption text for the classifier (kuairec_caption_category.csv)")
cp = F["kuairec_caption_category.csv"]
with open(cp, encoding="utf-8", newline="") as fh:
    rdr = csv.reader(fh)
    header = next(rdr)
    recs = list(rdr)
print("columns:", header)
lens = pd.Series([len(r) for r in recs])
print(f"csv-module records (RFC-4180 quoting): {len(recs)} | field-count distribution: {lens.value_counts().to_dict()}")
bad = [i for i, r in enumerate(recs) if len(r) != len(header)]
nonint = [i for i, r in enumerate(recs) if len(r) == len(header) and not r[0].strip().isdigit()]
print(f"malformed records (wrong field count): {len(bad)} | records with non-integer video_id: {len(nonint)}")
for i in (bad + nonint)[:5]:
    print("   e.g.", recs[i][:4])
raw = open(cp, "rb").read()
print(f"bytes: bare '\\r' = {raw.count(b'\r')}, '\\r\\n' = {raw.count(b'\r\n')}, quoted fields with newline = "
      f"{sum(any(('\n' in f) for f in r) for r in recs)}")
print("  -> each bare '\\r' sits unquoted inside a caption; parsers that treat '\\r' as a line end split that row in two "
      "(that is the 3+8-field pairs above). Reading with lineterminator='\\n' keeps them whole.")
try:
    naive = pd.read_csv(cp)
    print(f"plain pd.read_csv(): {len(naive)} rows, video_id dtype={naive.video_id.dtype}, "
          f"non-numeric video_id rows={pd.to_numeric(naive.video_id, errors='coerce').isna().sum()}")
except Exception as e:
    print("plain pd.read_csv() FAILED:", type(e).__name__, str(e)[:200])
cap = pd.read_csv(cp, dtype=str, keep_default_na=False, na_values=[], lineterminator="\n")
cap.columns = [c.strip() for c in cap.columns]
cap = cap.apply(lambda s: s.str.rstrip("\r") if s.name == cap.columns[-1] else s)
cap["video_id"] = pd.to_numeric(cap.video_id, errors="coerce")
print(f"robust load (lineterminator='\\n', all str): {len(cap)} rows | video_id NaN={cap.video_id.isna().sum()} "
      f"| unique video_id={cap.video_id.nunique()} | duplicate video_id={int(cap.video_id.duplicated().sum())} "
      f"| range {int(cap.video_id.min())}-{int(cap.video_id.max())}")
for c_ in ["first_level_category_id", "second_level_category_id", "third_level_category_id"]:
    print(f"   {c_}: non-numeric after robust load = {int(pd.to_numeric(cap[c_].str.strip(), errors='coerce').isna().sum())}")
crrows = cap[cap.caption.str.contains("\r", regex=False)]
print(f"   rows whose caption contains the stray '\\r' (loaded correctly, '\\r' should be stripped before use): "
      f"{crrows.video_id.astype(int).tolist()}")
cap["caption"] = cap.caption.str.replace("\r", "", regex=False)
cap = cap.dropna(subset=["video_id"]).drop_duplicates("video_id").astype({"video_id": int}).set_index("video_id")

TXT = ["manual_cover_text", "caption", "topic_tag"]
EMPTY = {"", "UNKNOWN", "[]", "nan", "NaN", "None", "null"}


def clean(s):
    return s.fillna("").astype(str).str.strip()


def has(s):
    return ~clean(s).isin(EMPTY)


print("Treated as empty:", sorted(EMPTY), "(after strip)")
print("Most frequent raw values (to verify the empty set):")
for col in TXT:
    print(f"   {col}: {clean(cap[col]).value_counts().head(4).to_dict()}")
for nm, vids in [("small_matrix pool", small_videos), ("all big_matrix videos", big_videos)]:
    c = cap.reindex(vids)
    print(f"\n[{nm}] videos={len(vids)}, without a caption-file row={int(c.caption.isna().sum())}")
    H = pd.DataFrame({col: has(c[col]) for col in TXT})
    for col in TXT:
        L = clean(c[col])[H[col]].str.len()
        print(f"   {col:18s} non-empty share={H[col].mean():.4f} ({H[col].sum()}) | median chars (non-empty)={L.median():.0f}")
    anyt = H.any(axis=1)
    comb = sum((clean(c[col]).where(H[col], "") + " " for col in TXT), start=pd.Series("", index=c.index))
    comb = comb.str.split().str.join(" ")
    print(f"   at least one of the three: share={anyt.mean():.4f} ({anyt.sum()}) | none: {(~anyt).sum()}"
          f" | median chars of combined text (videos with any)={comb[anyt].str.len().median():.0f}")
    if nm.startswith("small"):
        print(f"   caption only == '...' or punctuation-only: {int(clean(c.caption).str.fullmatch(r'[\W_]+').fillna(False).sum())}")

print("\n15 random small-pool examples (seed 42; newlines shown as ⏎):")
ex = cap.reindex(small_videos).dropna(subset=["caption"]).sample(15, random_state=SEED)
for v, r in ex.iterrows():
    f = lambda x: str(x).replace("\r", "").replace("\n", "⏎")
    print(f"- video {v}: cover_text={f(r.manual_cover_text)!r} | caption={f(r.caption)!r} | topic_tag={f(r.topic_tag)!r}\n"
          f"     categories: L1={r.first_level_category_name} | L2={r.second_level_category_name} | L3={r.third_level_category_name}")

# ============================================================================ 7
hdr("CHECK 7. Categories in the small_matrix pool")
EN = {}
if tr_hits:
    t = pd.read_csv(tr_hits[0], encoding="utf-8-sig")
    EN = dict(zip(t.category_zh, t.category_en))
# names missing from category_translations_en.csv (my translations)
EN.update({"喜剧": "Comedy", "时尚": "Fashion", "其他": "Other", "民生资讯": "Local / civic news", "艺术": "Arts",
           "人文": "Humanities", "影视综": "Film, TV & variety", "科学与法律": "Science & law", "UNKNOWN": "UNKNOWN"})
pool = cap.reindex(small_videos)
print(f"pool videos without a category row: {int(pool.first_level_category_name.isna().sum())}")
l1 = pool.first_level_category_name.fillna("<no row>").value_counts()
print(f"First-level categories ({len(l1)}), video counts in the pool of {len(small_videos)}:")
for n, k in l1.items():
    print(f"   {n:8s} {EN.get(n, '?'):30s} {k:5d}  ({k/len(small_videos)*100:.1f}%)")

# Candidates only (not labels). Hand-picked from all category levels; English via translation file or my own.
CAND = {  # name: (level, english, concern)
    "颜值": (1, "Good looks", "appearance-focused; can include suggestive content"),
    "情感": (1, "Emotions & relationships", "romantic/sexual relationship themes"),
    "奇人异象": (1, "Curiosities & odd phenomena", "shocking/disturbing content possible"),
    "时政资讯": (1, "Political news", "violent news footage possible"),
    "民生资讯": (1, "Local / civic news", "accidents, crime footage possible"),
    "军事": (1, "Military", "violence / weapons"),
    "健身": (1, "Fitness", "body image / weight-loss"),
    "美妆": (1, "Beauty & makeup", "body image; cosmetic procedures"),
    "短剧": (1, "Short drama", "mature themes possible"),
    "舞蹈": (1, "Dance", "includes pole dance / clubbing subcategories"),
    "游戏": (1, "Gaming", "shooter games; gambling-like mechanics"),
    "极限运动": (2, "Extreme sports", "dangerous stunts"),
    "搏击运动": (2, "Combat sports", "violence"),
    "军事冲突": (2, "Military conflict", "violence"),
    "社会事件": (2, "Social incidents", "violence / crime news"),
    "医美": (2, "Cosmetic medicine", "body image"),
    "燃脂训练": (2, "Fat-burning training", "dieting"),
    "枪战射击": (2, "Shooter games", "violence"),
    "恋爱短剧": (2, "Romance short drama", "sexual themes possible"),
    "两性健康": (3, "Sexual health", "sexual content"),
    "内衣": (3, "Underwear & lingerie", "sexualised content"),
    "钢管舞": (3, "Pole dancing", "sexualised content"),
    "蹦迪": (3, "Clubbing / disco", "alcohol / nightlife"),
    "JK与制服": (3, "School-style uniforms", "sexualisation of minors risk"),
    "lolita": (3, "Lolita fashion", "sexualisation risk"),
    "亲密关系": (3, "Intimate relationships", "sexual themes"),
    "减肥": (3, "Weight loss", "dieting"),
    "健身塑形": (3, "Body shaping", "dieting / body image"),
    "医美整形": (3, "Cosmetic surgery", "body image"),
    "格斗": (3, "Fighting / MMA", "violence"),
    "拳击": (3, "Boxing", "violence"),
    "武器装备": (3, "Weapons & equipment", "weapons"),
    "法制事件": (3, "Crime & legal incidents", "crime / violence"),
    "灾害事故": (3, "Disasters & accidents", "graphic content"),
    "整蛊恶作剧": (3, "Pranks", "dangerous / harmful pranks"),
    "炫技": (3, "Stunts / showing off", "dangerous stunts"),
    "炫技漂移": (3, "Car stunts & drifting", "dangerous driving"),
    "空中极限": (3, "Aerial extreme sports", "dangerous stunts"),
    "水域极限": (3, "Water extreme sports", "dangerous stunts"),
    "街头极限": (3, "Street extreme sports", "dangerous stunts"),
    "休闲棋牌": (3, "Casual card & board games", "gambling-adjacent"),
    "占卜命运": (3, "Divination & fortune", "low concern; superstition/paid readings"),
    "机车族": (3, "Motorbike culture", "dangerous riding"),
}
col_of = {1: "first_level_category_name", 2: "second_level_category_name", 3: "third_level_category_name"}
print("\nChild-safety CANDIDATE categories (hand-picked by name; NOT labels — need content review):")
rows = []
for n, (lvl, en, why) in CAND.items():
    k = int((pool[col_of[lvl]] == n).sum())
    rows.append((lvl, n, en, k, why))
cand_df = pd.DataFrame(rows, columns=["level", "name_zh", "name_en", "pool_videos", "concern"]).sort_values(["level", "pool_videos"], ascending=[True, False])
print(cand_df.to_string(index=False))
flag3 = pool[[col_of[l] for l in (2, 3)]].isin([n for n, (l, _, _) in CAND.items() if l >= 2]).any(axis=1)
print(f"\nPool videos in >=1 level-2/3 candidate category: {int(flag3.sum())} ({flag3.mean()*100:.1f}%)")
print("Searched-for concerns with NO matching category name at any level: self-harm/suicide, alcohol (except clubbing), "
      "gambling (except card/board games), drugs, tobacco.")
lvl_names = set(pool.second_level_category_name.dropna()) | set(pool.third_level_category_name.dropna())
for kw in ["酒", "赌", "博彩", "烟", "自杀", "自残", "毒"]:
    hits = sorted(n for n in lvl_names | set(pool.first_level_category_name.dropna()) if kw in n)
    print(f"   names containing '{kw}': {hits or 'none'}")

hdr(f"DONE in {time.time()-t0:.0f}s. Report: {REPORT}")
