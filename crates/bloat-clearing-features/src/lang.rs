use serde::{Deserialize, Serialize};

/// A language tag, reduced to its primary subtag and lowercased ("de-AT" becomes "de").
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(from = "String", into = "String")]
pub struct Lang(String);

impl Lang {
    pub fn new(tag: &str) -> Lang {
        let primary = tag.trim().split(['-', '_']).next().unwrap_or("").to_ascii_lowercase();
        if primary.is_empty() { Lang("und".into()) } else { Lang(primary) }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<String> for Lang {
    fn from(s: String) -> Lang {
        Lang::new(&s)
    }
}

impl From<Lang> for String {
    fn from(l: Lang) -> String {
        l.0
    }
}

impl std::fmt::Display for Lang {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::str::FromStr for Lang {
    type Err = std::convert::Infallible;
    fn from_str(s: &str) -> Result<Lang, Self::Err> {
        Ok(Lang::new(s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primary_subtag() {
        assert_eq!(Lang::new("de-AT").as_str(), "de");
        assert_eq!(Lang::new("EN_us").as_str(), "en");
        assert_eq!(Lang::new("").as_str(), "und");
    }
}
