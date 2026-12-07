//! Inline-first gap-compressed occurrence lists with single-box and multi-stripe storage.

const INLINE_CAP: usize = 21;
type Stripe = (u32, u32, Box<[u8]>);

#[derive(Clone)]
pub(super) enum Positions {
    Inline(u8, u8, [u8; INLINE_CAP]),
    Single(u32, Box<[u8]>),
    Stripes(u32, Box<[Stripe]>),
}

const _: [(); 24] = [(); std::mem::size_of::<Positions>()];

impl Default for Positions {
    fn default() -> Self {
        Self::Inline(0, 0, [0; INLINE_CAP])
    }
}

impl Positions {
    #[inline]
    pub(super) fn len(&self) -> usize {
        match *self {
            Self::Inline(len, ..) => len as usize,
            Self::Single(n, _) | Self::Stripes(n, _) => n as usize,
        }
    }

    pub(super) fn iter_range(&self, start: u32, end: u32) -> RangeIter<'_> {
        match self {
            Self::Inline(len, used, bytes) => RangeIter {
                bytes: &bytes[..*used as usize],
                rem: u32::from(*len),
                fresh: true,
                start,
                end,
                ..RangeIter::default()
            },
            Self::Single(len, bytes) => RangeIter {
                bytes,
                rem: *len,
                fresh: true,
                start,
                end,
                ..RangeIter::default()
            },
            Self::Stripes(_, list) => RangeIter {
                stripes: &list[list.partition_point(|c| c.0 < start)..],
                start,
                end,
                ..RangeIter::default()
            },
        }
    }

    pub(super) fn merge(a: Self, b: Self) -> Self {
        let (mut ia, mut ib) = (a.iter_range(0, u32::MAX), b.iter_range(0, u32::MAX));
        let (mut na, mut nb, mut out) = (ia.next(), ib.next(), PositionsBuilder::default());
        while let (Some(x), Some(y)) = (na, nb) {
            if x <= y {
                out.push(x);
                if x == y {
                    nb = ib.next();
                }
                na = ia.next();
            } else {
                out.push(y);
                nb = ib.next();
            }
        }
        for x in na.into_iter().chain(ia).chain(nb).chain(ib) {
            out.push(x);
        }
        out.finish()
    }

    pub(super) fn concat(parts: &mut [Self]) -> Self {
        let total: u32 = parts.iter().map(|p| p.len() as u32).sum();
        if total == 0 || parts.len() <= 1 {
            return parts.first_mut().map(std::mem::take).unwrap_or_default();
        }
        if total <= 128 {
            let mut b = PositionsBuilder::default();
            for p in parts.iter_mut() {
                std::mem::take(p)
                    .iter_range(0, u32::MAX)
                    .for_each(|x| b.push(x));
            }
            return b.finish();
        }
        let mut out = Vec::with_capacity(parts.len());
        for p in parts.iter_mut() {
            match std::mem::take(p) {
                Self::Inline(0, ..) => {}
                Self::Inline(len, used, bytes) => {
                    let raw: Box<[u8]> = bytes[..used as usize].into();
                    out.push((last_of(u32::from(len), &raw), u32::from(len), raw));
                }
                Self::Single(len, raw) => out.push((last_of(len, &raw), len, raw)),
                Self::Stripes(_, list) => out.extend(list.into_vec()),
            }
        }
        Self::Stripes(total, out.into_boxed_slice())
    }
}

fn last_of(len: u32, mut s: &[u8]) -> u32 {
    let first = decode_u32(&mut s);
    (1..len).fold(first, |a, _| a + decode_u32(&mut s))
}

#[derive(Default)]
pub(super) struct RangeIter<'a> {
    stripes: &'a [Stripe],
    bytes: &'a [u8],
    rem: u32,
    fresh: bool,
    cur: u32,
    start: u32,
    end: u32,
}

impl Iterator for RangeIter<'_> {
    type Item = u32;
    #[inline]
    fn next(&mut self) -> Option<u32> {
        loop {
            if self.rem == 0 {
                let ((_, len, raw), rest) = self.stripes.split_first()?;
                (self.stripes, self.bytes, self.rem, self.fresh) = (rest, raw, *len, true);
            }
            self.rem -= 1;
            let d = decode_u32(&mut self.bytes);
            self.cur = if std::mem::replace(&mut self.fresh, false) {
                d
            } else {
                self.cur + d
            };
            if self.cur >= self.end {
                self.stripes = &[];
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
    inline: [u8; INLINE_CAP],
    bytes: Vec<u8>,
    last: u32,
    len: u32,
    used: u8,
}

impl PositionsBuilder {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(super) fn push(&mut self, pos: u32) {
        let v = if self.len == 0 { pos } else { pos - self.last };
        self.last = pos;
        self.len += 1;
        if (self.used as usize) <= INLINE_CAP - 5 {
            let mut i = self.used as usize;
            put_varint(v, |b| {
                self.inline[i] = b;
                i += 1;
            });
            self.used = i as u8;
            return;
        }
        if self.used != u8::MAX {
            self.bytes.clear();
            self.bytes.reserve(64);
            self.bytes
                .extend_from_slice(&self.inline[..self.used as usize]);
            self.used = u8::MAX;
        }
        put_varint(v, |b| self.bytes.push(b));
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
        Positions::Single(len, std::mem::take(&mut self.bytes).into_boxed_slice())
    }
}

#[inline(always)]
fn put_varint(mut v: u32, mut f: impl FnMut(u8)) {
    while v >= 0x80 {
        f((v as u8) | 0x80);
        v >>= 7;
    }
    f(v as u8);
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
