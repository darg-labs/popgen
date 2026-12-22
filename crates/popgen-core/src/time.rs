//! Time helpers shared by the PopGen crates.
//!
//! Instants are [`jiff::Timestamp`] values (UTC, nanosecond precision) and
//! simulated time steps are [`jiff::SignedDuration`] values. The helpers here
//! keep the text form of timestamps stable for anything PopGen prints or
//! serializes: RFC 3339 with zero, three, six or nine fractional-second
//! digits, using the fewest of those that represent the value exactly
//! (`2026-01-01T00:00:00Z`, `2026-01-01T00:00:00.250Z`,
//! `2026-01-01T00:00:00.000001Z`, ...).

use jiff::fmt::temporal::DateTimePrinter;
use jiff::tz::Offset;
use jiff::Timestamp;

/// Number of fractional-second digits to print for `ts`: 0, 3, 6 or 9, the
/// fewest that represent its sub-second part exactly.
fn fraction_digits(ts: &Timestamp) -> u8 {
    let nanos = ts.subsec_nanosecond().unsigned_abs();
    if nanos == 0 {
        0
    } else if nanos.is_multiple_of(1_000_000) {
        3
    } else if nanos.is_multiple_of(1_000) {
        6
    } else {
        9
    }
}

fn printer(ts: &Timestamp) -> DateTimePrinter {
    DateTimePrinter::new().precision(Some(fraction_digits(ts)))
}

/// Format `ts` as RFC 3339 in UTC with a `Z` suffix, for example
/// `2026-01-01T00:00:01.500Z`. This is the form used when timestamps are
/// serialized (see [`rfc3339`]).
pub fn to_rfc3339_z(ts: &Timestamp) -> String {
    let mut out = String::with_capacity(32);
    printer(ts)
        .print_timestamp(ts, &mut out)
        .expect("printing to a String cannot fail");
    out
}

/// Format `ts` as RFC 3339 in UTC with a `+00:00` offset, for example
/// `2026-01-01T00:00:01.500+00:00`. This is the form PopGen's HTTP and
/// WebSocket messages carry in their string `timestamp` fields.
pub fn to_rfc3339(ts: &Timestamp) -> String {
    let mut out = String::with_capacity(32);
    printer(ts)
        .print_timestamp_with_offset(ts, Offset::UTC, &mut out)
        .expect("printing to a String cannot fail");
    out
}

/// Serde support for [`Timestamp`] fields: serializes with
/// [`to_rfc3339_z`] and deserializes any RFC 3339 timestamp (with `Z` or a
/// numeric offset). Use with `#[serde(with = "popgen_core::time::rfc3339")]`.
pub mod rfc3339 {
    use jiff::Timestamp;
    use serde::{Deserialize, Deserializer, Serializer};

    /// Serialize `ts` as an RFC 3339 string in UTC (`Z` suffix).
    pub fn serialize<S: Serializer>(ts: &Timestamp, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&super::to_rfc3339_z(ts))
    }

    /// Deserialize an RFC 3339 string into a [`Timestamp`].
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Timestamp, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse::<Timestamp>().map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ts(secs: i64, nanos: i32) -> Timestamp {
        Timestamp::new(secs, nanos).unwrap()
    }

    #[test]
    fn rfc3339_uses_0_3_6_or_9_fraction_digits() {
        // 2026-01-01T00:00:00Z
        let base = 1_767_225_600;
        assert_eq!(to_rfc3339_z(&ts(base, 0)), "2026-01-01T00:00:00Z");
        assert_eq!(
            to_rfc3339_z(&ts(base + 1, 500_000_000)),
            "2026-01-01T00:00:01.500Z"
        );
        assert_eq!(
            to_rfc3339_z(&ts(base, 1_000)),
            "2026-01-01T00:00:00.000001Z"
        );
        assert_eq!(
            to_rfc3339_z(&ts(base, 123_456_789)),
            "2026-01-01T00:00:00.123456789Z"
        );
        assert_eq!(to_rfc3339(&ts(base, 0)), "2026-01-01T00:00:00+00:00");
        assert_eq!(
            to_rfc3339(&ts(base, 250_000_000)),
            "2026-01-01T00:00:00.250+00:00"
        );
    }

    #[test]
    fn serde_round_trip() {
        #[derive(serde::Serialize, serde::Deserialize, PartialEq, Debug)]
        struct S {
            #[serde(with = "rfc3339")]
            t: Timestamp,
        }
        let s = S {
            t: ts(1_767_225_600, 120_000_000),
        };
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(json, r#"{"t":"2026-01-01T00:00:00.120Z"}"#);
        assert_eq!(serde_json::from_str::<S>(&json).unwrap(), s);
        // A numeric offset is accepted and normalised to UTC.
        let other: S = serde_json::from_str(r#"{"t":"2026-01-01T01:00:00.12+01:00"}"#).unwrap();
        assert_eq!(other, s);
    }
}
