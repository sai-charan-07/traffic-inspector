"""Shared logic: column names, preprocessing (paper step 1) and the IDSModel wrapper.
Both train.py and app.py import this file, so training and serving always agree."""
import io
import numpy as np
import pandas as pd

COLS = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
        "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
        "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
        "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
        "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
        "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
        "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
        "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate"]
CAT = ["protocol_type", "service", "flag"]
NUM = [c for c in COLS if c not in CAT]

ATTACK_MAP = {"normal": "normal"}
for _cat, _names in {
    "DoS": "back land neptune pod smurf teardrop apache2 mailbomb processtable udpstorm worm",
    "Probe": "ipsweep nmap portsweep satan mscan saint",
    "R2L": "ftp_write guess_passwd imap multihop phf spy warezclient warezmaster named sendmail "
           "snmpgetattack snmpguess xlock xsnoop httptunnel",
    "U2R": "buffer_overflow loadmodule perl rootkit ps sqlattack xterm"}.items():
    for _n in _names.split():
        ATTACK_MAP[_n] = _cat

MAX_ROWS = 20000


def load_kdd(path):
    """Read a KDD file (41 features + label [+ difficulty]) -> (features df, 5-class labels)."""
    df = pd.read_csv(path, header=None)
    df = df.iloc[:, :42]
    df.columns = COLS + ["label"]
    y = df.pop("label").astype(str).str.strip().str.rstrip(".").map(ATTACK_MAP)
    keep = y.notna()
    return df[keep].reset_index(drop=True), y[keep].reset_index(drop=True)


class Preprocessor:
    """Mean normalisation (paper Eq. 1: (x - mean) / (max - min)) for numbers, one-hot for text columns."""

    def fit(self, df):
        X = df[NUM].astype(float)
        self.mean_ = X.mean().values.copy()
        rng = (X.max() - X.min()).values.copy()
        rng[rng == 0] = 1.0
        self.range_ = rng
        self.vocab_ = {c: sorted(df[c].astype(str).unique()) for c in CAT}
        self.feature_names_, self.groups_ = [], {}
        for c in NUM:
            self.groups_[c] = [len(self.feature_names_)]
            self.feature_names_.append(c)
        for c in CAT:
            self.groups_[c] = []
            for v in self.vocab_[c]:
                self.groups_[c].append(len(self.feature_names_))
                self.feature_names_.append(f"{c}={v}")
        return self

    def transform(self, df):
        num = (df[NUM].astype(float).values - self.mean_) / self.range_
        parts = [num]
        for c in CAT:  # unknown values simply become all-zeros (no crash)
            col = np.asarray(df[c].astype(str).tolist(), dtype=object)[:, None]
            vocab = np.asarray(self.vocab_[c], dtype=object)[None, :]
            parts.append((col == vocab).astype(float))
        return np.hstack(parts).astype(np.float32)


class IDSModel:
    """Preprocessor + MVO-selected features + classifier, packaged as one object."""

    def __init__(self, pre, clf, selected_cols, ref_df):
        self.pre, self.clf, self.selected_cols = pre, clf, list(selected_cols)
        self.sel_idx = sorted(i for c in self.selected_cols for i in pre.groups_[c])
        self.classes = list(clf.classes_)
        self.ref = pre.transform(ref_df)[:, self.sel_idx].mean(axis=0)  # "average traffic"

    def _X(self, df):
        return self.pre.transform(df)[:, self.sel_idx]

    def predict(self, df):
        P = self.clf.predict_proba(self._X(df))
        labels = np.array(self.classes)[P.argmax(1)]
        p_attack = 1.0 - P[:, self.classes.index("normal")]
        return labels, p_attack, P

    def explain(self, row_df):
        """SHAP-style local explanation by occlusion: replace one feature at a time by its
        average-traffic value and measure how the attack probability changes."""
        X = self._X(row_df)
        n = self.classes.index("normal")
        base = 1.0 - self.clf.predict_proba(X)[0, n]
        pos = {g: [self.sel_idx.index(i) for i in self.pre.groups_[g]] for g in self.selected_cols}
        batch = np.repeat(X, len(pos), axis=0)
        for r, g in enumerate(pos):
            batch[r, pos[g]] = self.ref[pos[g]]
        p = 1.0 - self.clf.predict_proba(batch)[:, n]
        contrib = base - p
        order = np.argsort(-np.abs(contrib))[:8]
        names = list(pos)
        return {"base_attack_probability": float(base),
                "factors": [{"feature": names[i], "effect": float(contrib[i])} for i in order]}


def parse_records(text):
    """Turn pasted/uploaded CSV text into a clean DataFrame of the 41 features. Raises ValueError."""
    text = (text or "").strip().lstrip("\ufeff")
    if not text:
        raise ValueError("No data received.")
    try:
        width = max(line.count(",") for line in text.splitlines()) + 1  # widest row decides column count
        df = pd.read_csv(io.StringIO(text), header=None, names=range(width), dtype=str, skipinitialspace=True)
    except Exception:
        raise ValueError("Could not read the data as CSV.")
    first = [str(v).strip() for v in df.iloc[0].tolist()]
    if first[0].lower() == "duration":  # header row present
        if all(c in first for c in COLS):
            df.columns = first
            df = df.iloc[1:][COLS]
        else:
            df = df.iloc[1:, :41]
    if df.shape[1] < 41:
        raise ValueError(f"Each row needs 41 values; found {df.shape[1]}.")
    df = df.iloc[:, :41].copy()
    df.columns = COLS
    if len(df) == 0:
        raise ValueError("No data rows found.")
    if len(df) > MAX_ROWS:
        raise ValueError(f"Too many rows ({len(df)}). Maximum is {MAX_ROWS}.")
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = df[NUM].isna().any(axis=1)
    if bad.any():
        raise ValueError(f"Row {int(np.argmax(bad.values)) + 1} has a missing or non-numeric value.")
    for c in CAT:
        df[c] = df[c].astype(str).str.strip()
    return df.reset_index(drop=True)
