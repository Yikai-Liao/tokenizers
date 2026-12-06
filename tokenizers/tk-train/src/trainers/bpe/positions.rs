//! Gap-compressed occurrence lists with 24-byte inline storage and zero-reencode chunk concat.

const INLINE_CAP: usize = 21;
const RESTART: u32 = 64;

#[derive(Clone)]
pub(super) enum Positions {
    Inline(u8, u8, [u8; INLINE_CAP]),
    Chunks(u32, Box<[Chunk]>),
}

const _: [(); 24] = [(); std::mem::size_of::<Positions>()];

#[derive(Clone)]
pub(super) struct Chunk {
    first: u32,
    len: u32,
    restarts: Box<[(u32, u32)]>,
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
                in_block: 0,
                cur: 0,
                start,
                end,
            },
            Self::Chunks(_, list) => {
                let ci = list.partition_point(|c| c.first <= start).saturating_sub(1);
                let mut it = RangeIter {
                    chunks: &list[ci..],
                    start,
                    end,
                    ..RangeIter::default()
                };
                it.load_chunk(true);
                it
            }
        }
    }

    pub(super) fn concat(parts: &mut [Self]) -> Self {
        let (mut total, mut non_empty, mut last) = (0u32, 0usize, 0usize);
        for (i, p) in parts.iter().enumerate() {
            let n = p.len() as u32;
            if n > 0 {
                total += n;
                non_empty += 1;
                last = i;
            }
        }
        if non_empty == 0 {
            return Self::default();
        }
        if non_empty == 1 {
            return std::mem::take(&mut parts[last]);
        }
        if total <= 16 {
            let (mut buf, mut w, mut prev, mut n, mut ok) =
                ([0u8; INLINE_CAP], 0usize, 0u32, 0u8, true);
            'pack: for p in parts.iter() {
                for pos in p.iter_range(0, u32::MAX) {
                    if !encode_into(&mut buf, &mut w, if n == 0 { pos } else { pos - prev }) {
                        ok = false;
                        break 'pack;
                    }
                    prev = pos;
                    n += 1;
                }
            }
            if ok {
                parts.fill_with(Self::default);
                return Self::Inline(n, w as u8, buf);
            }
        }
        let mut out = Vec::with_capacity(non_empty);
        for p in parts.iter_mut() {
            match std::mem::take(p) {
                Self::Inline(0, ..) => {}
                Self::Inline(len, used, bytes) => {
                    let mut s = &bytes[..used as usize];
                    out.push(Chunk {
                        first: decode_u32(&mut s),
                        len: u32::from(len),
                        restarts: Box::default(),
                        bytes: bytes[..used as usize].into(),
                    });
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
    in_block: u32,
    cur: u32,
    start: u32,
    end: u32,
}

impl RangeIter<'_> {
    fn load_chunk(&mut self, seek: bool) -> bool {
        let Some((c, rest)) = self.chunks.split_first() else {
            return false;
        };
        if c.first >= self.end {
            self.chunks = &[];
            return false;
        }
        self.chunks = rest;
        let (off, skipped) = if seek && !c.restarts.is_empty() && c.restarts[0].0 <= self.start {
            let r = c.restarts.partition_point(|&(seed, _)| seed <= self.start) - 1;
            (c.restarts[r].1 as usize, (r as u32 + 1) * RESTART)
        } else {
            (0, 0)
        };
        self.bytes = &c.bytes[off..];
        self.rem = c.len - skipped;
        self.in_block = 0;
        true
    }
}

impl Iterator for RangeIter<'_> {
    type Item = u32;
    #[inline]
    fn next(&mut self) -> Option<u32> {
        loop {
            if self.rem == 0 && !self.load_chunk(false) {
                return None;
            }
            self.rem -= 1;
            let d = decode_u32(&mut self.bytes);
            self.cur = if self.in_block == 0 { d } else { self.cur + d };
            self.in_block = (self.in_block + 1) & (RESTART - 1);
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

#[derive(Default)]
pub(super) struct PositionsBuilder {
    restarts: Vec<(u32, u32)>,
    bytes: Vec<u8>,
    first: u32,
    last: u32,
    len: u32,
}

impl PositionsBuilder {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(super) fn push(&mut self, pos: u32) {
        if self.len == 0 {
            self.first = pos;
            encode_vec(&mut self.bytes, pos);
        } else if self.len.is_multiple_of(RESTART) {
            self.restarts.push((pos, self.bytes.len() as u32));
            encode_vec(&mut self.bytes, pos);
        } else {
            encode_vec(&mut self.bytes, pos - self.last);
        }
        self.last = pos;
        self.len += 1;
    }

    pub(super) fn finish(&mut self) -> Positions {
        let len = std::mem::replace(&mut self.len, 0);
        if len == 0 {
            return Positions::default();
        }
        let n = self.bytes.len();
        if n <= INLINE_CAP {
            let mut buf = [0u8; INLINE_CAP];
            buf[..n].copy_from_slice(&self.bytes);
            self.bytes.clear();
            return Positions::Inline(len as u8, n as u8, buf);
        }
        Positions::Chunks(
            len,
            Box::new([Chunk {
                first: self.first,
                len,
                restarts: std::mem::take(&mut self.restarts).into_boxed_slice(),
                bytes: std::mem::take(&mut self.bytes).into_boxed_slice(),
            }]),
        )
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
        if *idx >= INLINE_CAP {
            return false;
        }
        buf[*idx] = (v as u8) | 0x80;
        *idx += 1;
        v >>= 7;
    }
    if *idx >= INLINE_CAP {
        return false;
    }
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
