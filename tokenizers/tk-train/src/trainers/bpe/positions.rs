//! Inline-first gap-compressed occurrence lists with compact single/multi-chunk storage.

const INLINE_CAP: usize = 21;

#[derive(Clone)]
pub(super) enum Positions {
    Inline(u8, u8, [u8; INLINE_CAP]),
    Chunks(u32, Box<[Chunk]>),
}

const _: [(); 24] = [(); std::mem::size_of::<Positions>()];

#[derive(Clone)]
pub(super) struct Chunk {
    first: u32,
    last: u32,
    len: u32,
    bytes: Box<[u8]>,
}

impl Default for Positions {
    fn default() -> Self {
        Self::Inline(0, 0, [0; INLINE_CAP])
    }
}

impl Positions {
    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Inline(len, ..) => *len as usize,
            Self::Chunks(total, _) => *total as usize,
        }
    }

    pub(super) fn iter_range(&self, start: u32, end: u32) -> RangeIter<'_> {
        match self {
            Self::Inline(0, ..) => RangeIter::default(),
            Self::Inline(len, used, bytes) => RangeIter {
                chunks: &[],
                bytes: &bytes[..*used as usize],
                rem: u32::from(*len),
                fresh: true,
                cur: 0,
                start,
                end,
            },
            Self::Chunks(_, list) => {
                let ci = list.partition_point(|c| c.last < start);
                let mut it = RangeIter { chunks: &list[ci..], start, end, ..RangeIter::default() };
                it.load_chunk();
                it
            }
        }
    }

    pub(super) fn concat(parts: &mut [Self]) -> Self {
        let (mut total, mut non_empty, mut only) = (0u32, 0usize, 0usize);
        for (i, p) in parts.iter().enumerate() {
            let n = p.len() as u32;
            if n > 0 {
                total += n;
                non_empty += 1;
                only = i;
            }
        }
        if non_empty == 0 {
            return Self::default();
        }
        if non_empty == 1 {
            return std::mem::take(&mut parts[only]);
        }
        if total <= 128 {
            let mut b = PositionsBuilder::default();
            for p in parts.iter_mut() {
                for pos in std::mem::take(p).iter_range(0, u32::MAX) {
                    b.push(pos);
                }
            }
            return b.finish();
        }
        let mut out = Vec::with_capacity(non_empty);
        for p in parts.iter_mut() {
            match std::mem::take(p) {
                Self::Inline(0, ..) => {}
                Self::Inline(len, used, bytes) => {
                    let mut s = &bytes[..used as usize];
                    let first = decode_u32(&mut s);
                    let mut last = first;
                    for _ in 1..len {
                        last += decode_u32(&mut s);
                    }
                    out.push(Chunk { first, last, len: u32::from(len), bytes: bytes[..used as usize].into() });
                }
                Self::Chunks(_, list) => out.extend(list.into_vec()),
            }
        }
        Self::Chunks(total, out.into_boxed_slice())
    }
}

#[derive(Default)]
pub(super) struct RangeIter<'a> {
    chunks: &'a [Chunk],
    bytes: &'a [u8],
    rem: u32,
    fresh: bool,
    cur: u32,
    start: u32,
    end: u32,
}

impl RangeIter<'_> {
    fn load_chunk(&mut self) -> bool {
        let Some((c, rest)) = self.chunks.split_first() else { return false };
        if c.first >= self.end {
            self.chunks = &[];
            return false;
        }
        self.chunks = rest;
        self.bytes = &c.bytes;
        self.rem = c.len;
        self.fresh = true;
        true
    }
}

impl Iterator for RangeIter<'_> {
    type Item = u32;
    #[inline]
    fn next(&mut self) -> Option<u32> {
        loop {
            if self.rem == 0 && !self.load_chunk() {
                return None;
            }
            self.rem -= 1;
            let d = decode_u32(&mut self.bytes);
            self.cur = if std::mem::replace(&mut self.fresh, false) { d } else { self.cur + d };
            if self.cur >= self.end {
                self.chunks = &[];
                self.rem = 0;
                return None;
            }
            if self.cur >= self.start {
                return Some(self.cur);
            }
        }
    }
}

pub(super) struct PositionsBuilder {
    inline: [u8; INLINE_CAP],
    bytes: Vec<u8>,
    first: u32,
    last: u32,
    len: u32,
    used: u8,
}

impl Default for PositionsBuilder {
    fn default() -> Self {
        Self { inline: [0; INLINE_CAP], bytes: Vec::new(), first: 0, last: 0, len: 0, used: 0 }
    }
}

impl PositionsBuilder {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(super) fn push(&mut self, pos: u32) {
        let v = if self.len == 0 { self.first = pos; pos } else { pos - self.last };
        self.last = pos;
        self.len += 1;
        if self.used != u8::MAX {
            let mut idx = self.used as usize;
            if encode_into(&mut self.inline, &mut idx, v) {
                self.used = idx as u8;
                return;
            }
            self.bytes.clear();
            self.bytes.reserve(64);
            self.bytes.extend_from_slice(&self.inline[..self.used as usize]);
            self.used = u8::MAX;
        }
        encode_vec(&mut self.bytes, v);
    }

    pub(super) fn finish(&mut self) -> Positions {
        let len = std::mem::replace(&mut self.len, 0);
        let used = std::mem::replace(&mut self.used, 0);
        if len == 0 {
            return Positions::default();
        }
        if used != u8::MAX {
            return Positions::Inline(len as u8, used, self.inline);
        }
        Positions::Chunks(len, Box::new([Chunk {
            first: self.first,
            last: self.last,
            len,
            bytes: std::mem::take(&mut self.bytes).into_boxed_slice(),
        }]))
    }
}

#[inline(always)]
fn encode_vec(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline(always)]
fn encode_into(buf: &mut [u8; INLINE_CAP], idx: &mut usize, mut v: u32) -> bool {
    while v >= 0x80 {
        if *idx >= INLINE_CAP { return false; }
        buf[*idx] = (v as u8) | 0x80;
        *idx += 1;
        v >>= 7;
    }
    if *idx >= INLINE_CAP { return false; }
    buf[*idx] = v as u8;
    *idx += 1;
    true
}

#[inline(always)]
fn decode_u32(bytes: &mut &[u8]) -> u32 {
    let b0 = bytes[0];
    if b0 < 0x80 {
        *bytes = &bytes[1..];
        return u32::from(b0);
    }
    let (mut v, mut shift, mut i) = (u32::from(b0 & 0x7f), 7, 1);
    loop {
        let b = bytes[i];
        v |= u32::from(b & 0x7f) << shift;
        i += 1;
        if b < 0x80 {
            *bytes = &bytes[i..];
            return v;
        }
        shift += 7;
    }
}
