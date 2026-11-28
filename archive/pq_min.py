"""Minimal Parquet reader (enough for files written by pyarrow with default settings).

Supports: flat schemas; BOOLEAN / INT32 / INT64 / DOUBLE / FLOAT / BYTE_ARRAY; PLAIN and dictionary encodings;
data pages v1 and v2; optional (nullable) columns; UNCOMPRESSED and SNAPPY (via the system libsnappy).

read(path) -> (pandas.DataFrame, meta).  check(path, df, meta) compares the result with the file's own footer
statistics (row count, null counts, min and max of every column chunk).
"""
import ctypes, ctypes.util, struct
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ Thrift compact protocol
class _R:
    def __init__(self, b, pos=0):
        self.b, self.pos = b, pos

    def varint(self):
        r = s = 0
        while True:
            c = self.b[self.pos]; self.pos += 1
            r |= (c & 0x7F) << s
            if not c & 0x80:
                return r
            s += 7

    def zigzag(self):
        v = self.varint()
        return (v >> 1) ^ -(v & 1)

    def binary(self):
        n = self.varint()
        v = bytes(self.b[self.pos:self.pos + n]); self.pos += n
        return v

    def value(self, t):
        if t in (1, 2):
            return t == 1
        if t == 3:
            v = self.b[self.pos]; self.pos += 1
            return v
        if t in (4, 5, 6):
            return self.zigzag()
        if t == 7:
            v = struct.unpack_from("<d", self.b, self.pos)[0]; self.pos += 8
            return v
        if t == 8:
            return self.binary()
        if t in (9, 10):
            h = self.b[self.pos]; self.pos += 1
            n, et = h >> 4, h & 0x0F
            if n == 15:
                n = self.varint()
            if et in (1, 2):                      # list of bools: one byte each
                out = []
                for _ in range(n):
                    out.append(self.b[self.pos] == 1); self.pos += 1
                return out
            return [self.value(et) for _ in range(n)]
        if t == 12:
            return self.struct()
        raise ValueError(f"thrift type {t} not supported")

    def struct(self):
        out, last = {}, 0
        while True:
            h = self.b[self.pos]; self.pos += 1
            if h == 0:
                return out
            delta, t = h >> 4, h & 0x0F
            fid = last + delta if delta else self.zigzag()
            last = fid
            out[fid] = self.value(t)


# ------------------------------------------------------------------ snappy
_snappy = ctypes.CDLL(ctypes.util.find_library("snappy") or "libsnappy.so.1")


def _unsnappy(buf, out_len):
    out = ctypes.create_string_buffer(out_len)
    n = ctypes.c_size_t(out_len)
    rc = _snappy.snappy_uncompress(bytes(buf), ctypes.c_size_t(len(buf)), out, ctypes.byref(n))
    if rc != 0 or n.value != out_len:
        raise ValueError(f"snappy failed rc={rc} got={n.value} want={out_len}")
    return out.raw


# ------------------------------------------------------------------ RLE / bit-packed hybrid
def _hybrid(buf, pos, end, bw, count):
    """Decode `count` values of bit width `bw` from buf[pos:end]. Returns an int32 array."""
    out = np.empty(count, np.int32)
    if bw == 0:
        out[:] = 0
        return out
    filled, nbytes = 0, (bw + 7) // 8
    weights = (1 << np.arange(bw, dtype=np.int64))
    while filled < count and pos < end:
        h = s = 0
        while True:
            c = buf[pos]; pos += 1
            h |= (c & 0x7F) << s
            if not c & 0x80:
                break
            s += 7
        if h & 1:                                   # bit-packed groups of 8
            groups = h >> 1
            nb = groups * bw
            chunk = np.frombuffer(buf, np.uint8, min(nb, end - pos), pos)
            pos += nb
            bits = np.unpackbits(chunk, bitorder="little")
            nv = len(bits) // bw
            vals = bits[:nv * bw].reshape(nv, bw).astype(np.int64) @ weights
            take = min(nv, count - filled)
            out[filled:filled + take] = vals[:take]
            filled += take
        else:                                       # run of one repeated value
            run = h >> 1
            v = int.from_bytes(buf[pos:pos + nbytes], "little"); pos += nbytes
            take = min(run, count - filled)
            out[filled:filled + take] = v
            filled += take
    if filled != count:
        raise ValueError(f"hybrid decode: got {filled} of {count}")
    return out


_NP = {1: "<i4", 2: "<i8", 4: "<f4", 5: "<f8"}


def _plain(buf, pos, ptype, n):
    if ptype in _NP:
        return np.frombuffer(buf, _NP[ptype], n, pos).copy()
    if ptype == 0:
        bits = np.unpackbits(np.frombuffer(buf, np.uint8, (n + 7) // 8, pos), bitorder="little")
        return bits[:n].astype(bool)
    if ptype == 6:
        out = np.empty(n, object)
        for i in range(n):
            ln = struct.unpack_from("<I", buf, pos)[0]; pos += 4
            out[i] = bytes(buf[pos:pos + ln]).decode("utf-8"); pos += ln
        return out
    raise ValueError(f"physical type {ptype} not supported")


# ------------------------------------------------------------------ file
def read_meta(path):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"PAR1" and data[-4:] == b"PAR1", "not a parquet file"
    n = struct.unpack("<I", data[-8:-4])[0]
    fm = _R(data, len(data) - 8 - n).struct()
    schema = fm[2]
    assert all(5 not in s or s[5] == 0 for s in schema[1:]), "nested schema not supported"
    cols = [dict(name=s[4].decode(), ptype=s[1], optional=s.get(3, 0) == 1, converted=s.get(6), logical=s.get(10))
            for s in schema[1:]]
    return data, fm, cols


def _read_chunk(data, cm, col):
    ptype, codec, nvals = cm[1], cm[4], cm[5]
    pos = cm.get(11) or cm[9]
    if cm.get(11) and cm[11] > cm[9]:
        pos = cm[9]
    dictionary, parts, masks, got = None, [], [], 0
    while got < nvals:
        r = _R(data, pos)
        ph = r.struct()
        body = data[r.pos:r.pos + ph[3]]
        pos = r.pos + ph[3]
        kind = ph[1]
        if kind == 2:                                                   # dictionary page
            raw = _unsnappy(body, ph[2]) if codec == 1 else bytes(body)
            dictionary = _plain(raw, 0, ptype, ph[7][1])
            continue
        if kind == 0:                                                   # data page v1
            raw = _unsnappy(body, ph[2]) if codec == 1 else bytes(body)
            n, enc, p = ph[5][1], ph[5][2], 0
            if col["optional"]:
                ln = struct.unpack_from("<I", raw, 0)[0]
                defs = _hybrid(raw, 4, 4 + ln, 1, n)
                p = 4 + ln
            else:
                defs = np.ones(n, np.int32)
        elif kind == 3:                                                 # data page v2
            h = ph[8]
            n, enc, dl, rl = h[1], h[4], h[5], h[6]
            lev = bytes(body[:dl + rl])
            rest = body[dl + rl:]
            if codec == 1 and h.get(7, True):
                rest = _unsnappy(rest, ph[2] - dl - rl)
            defs = _hybrid(lev, rl, rl + dl, 1, n) if col["optional"] and dl else np.ones(n, np.int32)
            raw, p = bytes(rest), 0
        else:
            continue
        present = defs == 1
        k = int(present.sum())
        if enc in (2, 8):                                               # dictionary indices
            bw = raw[p]
            vals = dictionary[_hybrid(raw, p + 1, len(raw), bw, k)] if k else dictionary[:0]
        elif enc == 0:
            vals = _plain(raw, p, ptype, k)
        else:
            raise ValueError(f"encoding {enc} not supported")
        parts.append(vals); masks.append(present); got += n
    return np.concatenate(parts), np.concatenate(masks)


def read(path, columns=None):
    data, fm, cols = read_meta(path)
    out = {}
    for ci, col in enumerate(cols):
        if columns and col["name"] not in columns:
            continue
        vals, masks = [], []
        for rg in fm[4]:
            v, m = _read_chunk(data, rg[1][ci][3], col)
            vals.append(v); masks.append(m)
        v, m = np.concatenate(vals), np.concatenate(masks)
        if m.all():
            full = v
        elif v.dtype == object:
            full = np.full(len(m), None, object); full[m] = v
        elif v.dtype == bool:
            full = np.full(len(m), None, object); full[m] = v
        else:
            full = np.full(len(m), np.nan, "f8"); full[m] = v
        out[col["name"]] = full
    df = pd.DataFrame(out)
    for col in cols:
        c = col["name"]
        if c not in df:
            continue
        lt = col["logical"] or {}
        if 8 in lt:                                                     # timestamp logical type
            unit = lt[8].get(2, {})
            u = "ms" if 1 in unit else "us" if 2 in unit else "ns"
            df[c] = pd.to_datetime(df[c], unit=u, utc=bool(lt[8].get(1, False)))
        elif df[c].dtype == object and col["ptype"] == 6:
            df[c] = df[c].astype("category")
    return df, dict(num_rows=fm[3], row_groups=len(fm[4]), cols=cols, fm=fm)


def check(df, meta):
    """Compare with the footer: row count, and per column the null count and min/max over all row groups."""
    fm, cols = meta["fm"], meta["cols"]
    ok = len(df) == fm[3]
    print(f"rows: read {len(df):,}  footer {fm[3]:,}  {'OK' if ok else 'MISMATCH'}")
    for ci, col in enumerate(cols):
        c = col["name"]
        if c not in df:
            continue
        nulls, mins, maxs, have = 0, [], [], True
        for rg in fm[4]:
            st = rg[1][ci][3].get(12)
            if not st:
                have = False; break
            nulls += st.get(3, 0)
            lo, hi = st.get(6, st.get(2)), st.get(5, st.get(1))
            if lo is None or hi is None:
                have = False; break
            if col["ptype"] == 6:
                mins.append(lo.decode()); maxs.append(hi.decode())
            elif col["ptype"] == 0:
                mins.append(bool(lo[0])); maxs.append(bool(hi[0]))
            else:
                mins.append(np.frombuffer(lo, _NP[col["ptype"]])[0]); maxs.append(np.frombuffer(hi, _NP[col["ptype"]])[0])
        s = df[c]
        if not have:
            print(f"  {c:28s} no footer statistics"); continue
        if isinstance(s.dtype, pd.DatetimeTZDtype) or str(s.dtype).startswith("datetime"):
            lt = col["logical"][8].get(2, {})
            div = 10**6 if 1 in lt else 10**3 if 2 in lt else 1
            got_lo, got_hi = s.min().value // div, s.max().value // div
        elif str(s.dtype) == "category":
            got_lo, got_hi = min(s.cat.categories[np.unique(s.cat.codes[s.cat.codes >= 0])]), \
                             max(s.cat.categories[np.unique(s.cat.codes[s.cat.codes >= 0])])
        else:
            got_lo, got_hi = s.min(), s.max()
        good = (int(s.isna().sum()) == nulls) and got_lo == min(mins) and got_hi == max(maxs)
        ok &= bool(good)
        print(f"  {c:28s} nulls {int(s.isna().sum()):>9,} / {nulls:>9,}   min {got_lo} / {min(mins)}   "
              f"max {got_hi} / {max(maxs)}   {'OK' if good else 'MISMATCH'}")
    return ok
