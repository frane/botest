//! Smoke evaluation on the repository fixtures. Prints Markdown.
//!
//! Numbers from this binary describe a few dozen paragraphs picked for testing the
//! contract end to end. They are not a benchmark and nothing should be claimed
//! from them beyond "the pipeline runs and moves in the expected direction".

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Context;
use botest_core::features::{Analyzer, FAMILIES, Format, Lang};
use botest_core::{Calibration, Engine, Level, Options, Scorer, edit};
use clap::Parser;
use serde::{Deserialize, Serialize};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "fixtures")]
    fixtures: PathBuf,
    #[arg(long, env = "BOTEST_MODEL_DIR")]
    model_dir: Option<PathBuf>,
    #[arg(long)]
    no_model: bool,
    /// Recompute the edit ratios in fixtures/polished/pairs.jsonl and write them back.
    #[arg(long)]
    write_pairs: bool,
    /// Evaluate these JSONL files (training record shape) instead of the fixtures.
    #[arg(long)]
    data: Vec<PathBuf>,
    /// Calibration JSON to use instead of the built-in placeholder one.
    #[arg(long)]
    calibration: Option<PathBuf>,
    /// Print the slice 2 gates (ECE, sentence AUROC, false positives by domain).
    #[arg(long)]
    gates: bool,
    /// Evaluate at most this many documents per file.
    #[arg(long, default_value_t = usize::MAX)]
    limit: usize,
    /// Write one CSV row per document (id, lang, label, domain, words, score) so that
    /// thresholded measures such as TPR at a fixed false-positive rate can be computed
    /// from the same run that produced the tables.
    #[arg(long)]
    dump: Option<PathBuf>,
    /// Write one CSV row per sentence of the splice fixtures, with whether it lies inside
    /// a marked span. Document AUROC says nothing about which sentences were found, and a
    /// sentence-level operating point cannot be computed without the scores behind it.
    #[arg(long)]
    dump_sentences: Option<PathBuf>,
    /// Write one CSV row per judged sentence of the `--data` files. `--dump-sentences`
    /// covers the splice fixtures, whose sentences carry a provenance label; this covers
    /// arbitrary documents, which is what fitting a sentence operating point on human
    /// prose needs. The two are separate flags because they answer different questions
    /// and writing both to one file would silently interleave them.
    #[arg(long)]
    dump_data_sentences: Option<PathBuf>,
}

/// A spliced document: provenance changes inside the text. `ai_spans` are byte-free
/// character ranges of the generated part; `inserted_spans` mark what was inserted,
/// whichever side that was.
#[derive(Debug, Clone, Deserialize)]
struct Splice {
    id: String,
    lang: String,
    direction: String,
    text: String,
    ai_spans: Vec<Vec<usize>>,
    inserted_spans: Vec<Vec<usize>>,
}

#[derive(Debug, Clone, Deserialize)]
struct Doc {
    #[serde(default)]
    id: String,
    lang: String,
    label: String,
    domain: String,
    text: String,
    /// Surface attacks applied to this row, on the frozen attacked sets. Carried into the
    /// dump so robustness can be reported per attack type: pooling them hides that the
    /// synonym swap leaves 80% of the documents it is chosen for byte-identical, so a
    /// fifth of the attacked set is not attacked at all.
    #[serde(default)]
    attacks: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Pair {
    id: String,
    lang: String,
    pass: String,
    human: String,
    polished: String,
    polish_model: String,
    #[serde(default)]
    word_levenshtein_ratio: Option<f32>,
    #[serde(default)]
    char_levenshtein_ratio: Option<f32>,
    #[serde(default)]
    jaccard_distance: Option<f32>,
}

/// Human domains whose rows cannot be dated one by one, so a flag on them cannot be
/// called a false positive: the text may itself contain generated passages. They are
/// reported with their rates and left outside the false-positive bar, which is what
/// training/DATING.md commits to. Keeping the list here rather than in prose means the
/// exclusion is visible in the code that applies it.
const UNDATED_DOMAINS: &[&str] = &["essay_template"];

/// (lang, label) pair used as a table column.
type Col = (String, String);
/// Scores of generated sentences, then human ones.
type Split = (Vec<f32>, Vec<f32>);

fn read_jsonl<T: for<'de> Deserialize<'de>>(p: &Path) -> anyhow::Result<Vec<T>> {
    let s = std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
    s.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, l)| serde_json::from_str(l).with_context(|| format!("{}:{}", p.display(), i + 1)))
        .collect()
}

/// Every `.jsonl` in a fixture directory, sorted, so adding a language adds a file and
/// nothing else. Missing directories are not an error: a checkout may carry only some.
fn jsonl_files(dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "jsonl"))
        .collect();
    out.sort();
    Ok(out)
}

/// Area under the ROC curve: probability that a random positive outranks a random negative, ties counted half.
fn auroc(pos: &[f32], neg: &[f32]) -> Option<f64> {
    if pos.is_empty() || neg.is_empty() {
        return None;
    }
    let mut all: Vec<(f32, bool)> = pos.iter().map(|&x| (x, true)).chain(neg.iter().map(|&x| (x, false))).collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Mann-Whitney U with average ranks for ties.
    let mut rank_sum = 0.0;
    let mut i = 0;
    while i < all.len() {
        let mut j = i;
        while j < all.len() && all[j].0 == all[i].0 {
            j += 1;
        }
        let avg = (i + j + 1) as f64 / 2.0;
        rank_sum += all[i..j].iter().filter(|x| x.1).count() as f64 * avg;
        i = j;
    }
    let (np, nn) = (pos.len() as f64, neg.len() as f64);
    Some((rank_sum - np * (np + 1.0) / 2.0) / (np * nn))
}

/// Half the width of a 95% interval around an AUROC, by Hanley and McNeil (1982).
///
/// One language's held-out set has 179 generated documents and another has 488, and a
/// point estimate alone says nothing about that difference. The gate is still decided on
/// the point estimate, as pre-registered - this is printed so a number close to its bar
/// is not read as if it were exact.
fn auroc_ci95(a: f64, np: usize, nn: usize) -> Option<f64> {
    if np == 0 || nn == 0 {
        return None;
    }
    let (np, nn) = (np as f64, nn as f64);
    let q1 = a / (2.0 - a);
    let q2 = 2.0 * a * a / (1.0 + a);
    let var = (a * (1.0 - a) + (np - 1.0) * (q1 - a * a) + (nn - 1.0) * (q2 - a * a)) / (np * nn);
    (var >= 0.0).then(|| 1.96 * var.sqrt())
}

/// True-positive rate at the threshold that lets through `fpr` of the human scores.
///
/// The threshold comes from the negatives of this same slice, so the number answers
/// "at one false positive in twenty, how many generated documents are caught" - the
/// measure to compare across rounds and languages, because AUROC hides where the
/// operating point sits.
fn tpr_at_fpr(pos: &[f32], neg: &[f32], fpr: f64) -> Option<(f64, f64, f64)> {
    if pos.is_empty() || neg.is_empty() {
        return None;
    }
    // Ties decide this, and getting them wrong does not look like an error. On this
    // model 98.6% of Spanish human documents score exactly 0.000, so "the score of the
    // 95th-percentile human document" is 0.000 - and a threshold of "at least 0.000"
    // flags every document there is. Taking the k-th highest human score and counting
    // everything at or above it reported a true-positive rate of 1.000 at what was
    // really a false-positive rate of 1.000.
    //
    // So the threshold is picked by what it achieves rather than by its rank: the lowest
    // one whose measured false-positive rate is still within the target. Thresholds sit
    // strictly above a human score, because a threshold level with one lets that whole
    // tied group through.
    let mut vals: Vec<f32> = neg.to_vec();
    vals.sort_by(|a, b| a.total_cmp(b));
    vals.dedup();
    let n = neg.len() as f64;
    // Walking upwards, the first value whose "strictly greater" rate is within target.
    // There is always one: above the largest human score the rate is zero.
    let cut = vals.iter().copied().find(|&v| neg.iter().filter(|&&x| x > v).count() as f64 / n <= fpr);
    let cut = cut?;
    let achieved = neg.iter().filter(|&&x| x > cut).count() as f64 / n;
    let tpr = pos.iter().filter(|&&x| x > cut).count() as f64 / pos.len() as f64;
    Some((tpr, achieved, cut as f64))
}

fn pct(n: usize, d: usize) -> String {
    if d == 0 { "n/a".into() } else { format!("{:.0}%", 100.0 * n as f64 / d as f64) }
}

fn fmt_opt(x: Option<f64>) -> String {
    x.map(|v| format!("{v:.3}")).unwrap_or_else(|| "n/a".into())
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn scorer(dir: &Path) -> anyhow::Result<Box<dyn Scorer>> {
    let manifest: toml::Table = toml::from_str(&std::fs::read_to_string(dir.join("model.toml"))?)?;
    if manifest.get("format").and_then(|v| v.as_str()) == Some("candle-modernbert-token") {
        #[cfg(feature = "candle")]
        {
            use botest_core::candle::{CandleScorer, Precision};
            // The manifest decides, exactly as it does in the shipped CLI
            // (crates/botest/src/lib.rs). This used to default to Q8_0 and ignore the
            // manifest, so every gate was measured on a different model from the one the
            // product loads: round 9 ships f32, and its numbers were taken at Q8_0 with
            // no f32 exception list - the configuration the parity test puts at 0.236
            // drift against a 0.05 bound. A measurement of something nobody runs.
            let quant = std::env::var("BOTEST_QUANT")
                .ok()
                .filter(|s| !s.is_empty())
                .or_else(|| manifest.get("quant").and_then(|v| v.as_str()).map(str::to_owned))
                .unwrap_or_else(|| "f32".into());
            let p = match quant.as_str() {
                "f32" => Precision::F32,
                "q8_0" => Precision::Q8_0,
                other => anyhow::bail!("model.toml quant `{other}`: expected f32 or q8_0"),
            };
            eprintln!("precision: {quant}");
            return Ok(Box::new(CandleScorer::load(dir, p)?));
        }
        #[cfg(not(feature = "candle"))]
        anyhow::bail!("built without candle");
    }
    #[cfg(feature = "onnx")]
    return Ok(Box::new(botest_core::onnx::OnnxScorer::load(dir)?));
    #[cfg(not(feature = "onnx"))]
    anyhow::bail!("built without onnx")
}

/// Expected calibration error over equal-width bins.
fn ece(p: &[f32], y: &[f32], bins: usize) -> Option<f64> {
    if p.is_empty() {
        return None;
    }
    let mut total = 0.0;
    for b in 0..bins {
        let (lo, hi) = (b as f32 / bins as f32, (b + 1) as f32 / bins as f32);
        let idx: Vec<usize> =
            (0..p.len()).filter(|&i| p[i] >= lo && (p[i] < hi || (b == bins - 1 && p[i] <= hi))).collect();
        if idx.is_empty() {
            continue;
        }
        let mp = idx.iter().map(|&i| p[i] as f64).sum::<f64>() / idx.len() as f64;
        let my = idx.iter().map(|&i| y[i] as f64).sum::<f64>() / idx.len() as f64;
        total += idx.len() as f64 / p.len() as f64 * (mp - my).abs();
    }
    Some(total)
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let fx = &args.fixtures;
    let mut docs: Vec<Doc> = Vec::new();
    if args.data.is_empty() {
        for sub in ["human", "llm"] {
            for p in jsonl_files(&fx.join(sub))? {
                docs.extend(read_jsonl::<Doc>(&p)?);
            }
        }
    } else {
        for p in &args.data {
            let rows: Vec<Doc> = read_jsonl(p)?;
            docs.extend(rows.into_iter().take(args.limit));
        }
    }
    // `polished` is human text a model rewrote. It is AI-touched, so it is not a negative,
    // but folding it into the positives would change what every earlier round's number
    // meant; it is held aside and reported as its own slice.
    let polished: Vec<Doc> = {
        let (p, rest) = docs.into_iter().partition(|d| d.label == "polished");
        docs = rest;
        p
    };
    for d in &mut docs {
        if d.label == "ai" {
            d.label = "llm".into();
        }
    }
    // Every language actually present, so a table row exists for each one rather than
    // for a pair of languages fixed when only two were trained.
    let langs: Vec<String> = {
        let mut l: Vec<String> = docs.iter().map(|d| d.lang.clone()).collect();
        l.sort();
        l.dedup();
        l
    };
    let pairs_path = fx.join("polished/pairs.jsonl");
    let mut pairs: Vec<Pair> =
        if pairs_path.exists() && args.data.is_empty() { read_jsonl(&pairs_path)? } else { Vec::new() };

    let model_dir = args.model_dir.clone().unwrap_or_else(|| {
        PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
            .join(".cache/botest/models/placeholder-roberta-int8")
    });
    let model = if args.no_model || !model_dir.join("model.toml").exists() { None } else { Some(scorer(&model_dir)?) };
    let model_name =
        model.as_ref().map(|m| format!("{} @ {}", m.info().name, &m.info().revision[..12])).unwrap_or("none".into());
    let analyzer = Analyzer::new()?;
    let calibration = match &args.calibration {
        Some(p) => Calibration::from_json(&std::fs::read_to_string(p)?)?,
        None => Calibration::placeholder(),
    };
    let engine = Engine::new(Analyzer::new()?, model, calibration);
    // lang -> (sentence scores, sentence labels) for ECE
    let mut cal_pts: BTreeMap<String, (Vec<f32>, Vec<f32>)> = BTreeMap::new();

    // family -> (lang, label) -> (docs with a hit, hits)
    let mut hit_docs: BTreeMap<&str, BTreeMap<Col, (usize, usize)>> = BTreeMap::new();
    let mut words: BTreeMap<(String, String), (usize, usize)> = BTreeMap::new();
    let mut sent: BTreeMap<(String, &'static str), Split> = BTreeMap::new();
    let mut doc_scores: BTreeMap<String, (Vec<f32>, Vec<f32>)> = BTreeMap::new();
    let mut by_domain: BTreeMap<(String, String, String), (usize, usize)> = BTreeMap::new();
    // declared lang -> what the guesser said. A language the model is calibrated for but
    // the guesser cannot name is not usable by anyone who does not pass --lang.
    let mut guessed: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let (mut t_feat, mut t_full) = (Vec::new(), Vec::new());
    let mut dump = match &args.dump {
        Some(p) => {
            let mut f = std::io::BufWriter::new(std::fs::File::create(p)?);
            // Which model and which calibration produced these scores, in the file that
            // holds them. Four separate wrong numbers in this project came from comparing
            // two dumps as if they were one run: Q8_0 against f32, one model's threshold
            // applied to another model's scores, round 11 numbers under a round 12 heading.
            // A dump that names its own provenance makes that mistake unavailable rather
            // than merely discouraged, and readers skip `#` lines.
            writeln!(f, "# model={model_name} calibration={}", engine.calibration().version)?;
            writeln!(f, "id,lang,label,domain,words,score,attacks,grade_score,passages")?;
            Some(f)
        }
        None => None,
    };
    // Sentence rows for the same run. A sentence operating point has to be fitted on the
    // scores the shipped path actually produces, and the only way to get them for ordinary
    // prose is to write them down while the documents are being scored anyway.
    let mut sdump = match &args.dump_data_sentences {
        Some(p) => {
            let mut f = std::io::BufWriter::new(std::fs::File::create(p)?);
            writeln!(f, "# model={model_name} calibration={}", engine.calibration().version)?;
            writeln!(f, "doc,lang,label,domain,words,model,features,score")?;
            Some(f)
        }
        None => None,
    };

    for d in &docs {
        let opts = Options { lang: Some(Lang::new(&d.lang)), format: Format::Plain };
        let t0 = Instant::now();
        let f = analyzer.analyze(&d.text, &Lang::new(&d.lang), Format::Plain);
        t_feat.push(t0.elapsed().as_secs_f64() * 1000.0);
        let t1 = Instant::now();
        let (r, sents) = engine.score_with_sentences(&d.text, &opts)?;
        if r.notes.iter().any(|n| n.contains("does not cover")) {
            anyhow::bail!(
                "the model does not cover {}: every score here would be the rule layer alone. \
                 Check `languages` in the model's model.toml.",
                d.lang
            );
        }
        t_full.push(t1.elapsed().as_secs_f64() * 1000.0);

        let key = (d.lang.clone(), d.label.clone());
        let w = words.entry(key.clone()).or_default();
        w.0 += 1;
        w.1 += f.word_count;
        for fam in FAMILIES {
            let n = f.hits.iter().filter(|h| h.family() == *fam).count();
            let e = hit_docs.entry(fam).or_default().entry(key.clone()).or_default();
            e.0 += (n > 0) as usize;
            e.1 += n;
        }
        let positive = d.label == "llm";
        let cp = cal_pts.entry(d.lang.clone()).or_default();
        for s in &sents {
            cp.0.push(s.score);
            cp.1.push(positive as u8 as f32);
        }
        for s in &sents {
            for (kind, v) in [("model", s.model), ("features", Some(s.features)), ("fused", Some(s.score))] {
                if let Some(v) = v {
                    let e = sent.entry((d.lang.clone(), kind)).or_default();
                    if positive { e.0.push(v) } else { e.1.push(v) }
                }
            }
        }
        if let Some(score) = r.doc.score {
            let e = doc_scores.entry(d.lang.clone()).or_default();
            if positive { e.0.push(score) } else { e.1.push(score) }
        }
        if let Some(f) = dump.as_mut() {
            writeln!(
                f,
                "{},{},{},{},{},{},{},{},{}",
                d.id.replace(',', ";"),
                d.lang,
                d.label,
                d.domain.replace(',', ";"),
                r.doc.words,
                r.doc.score.map(|s| format!("{s:.6}")).unwrap_or_default(),
                d.attacks.join(";"),
                r.doc.grade_score.map(|s| format!("{s:.6}")).unwrap_or_default(),
                // In-context passages as start:end:words:grade_score (byte offsets), so
                // passage cuts can be fitted and checked against known generated spans.
                r.passages
                    .iter()
                    .map(|p| format!("{}:{}:{}:{:.4}", p.start, p.end, p.words, p.grade_score))
                    .collect::<Vec<_>>()
                    .join(";")
            )?;
        }
        if let Some(f) = sdump.as_mut() {
            for s in &sents {
                writeln!(
                    f,
                    "{},{},{},{},{},{},{:.9},{:.9}",
                    d.id.replace(',', ";"),
                    d.lang,
                    d.label,
                    d.domain.replace(',', ";"),
                    s.words,
                    s.model.map(|m| format!("{m:.9}")).unwrap_or_default(),
                    s.features,
                    s.score
                )?;
            }
        }
        // The guess is taken on the text alone, as it is for anyone who pastes something
        // into the page without saying what language it is.
        let g = analyzer.guess_lang(&d.text).map(|l| l.as_str().to_string()).unwrap_or_else(|| "und".into());
        *guessed.entry(d.lang.clone()).or_default().entry(g).or_insert(0) += 1;

        let dom = by_domain.entry((d.lang.clone(), d.label.clone(), d.domain.clone())).or_default();
        dom.0 += 1;
        dom.1 += (r.doc.level.is_some_and(|l| l >= Level::Moderate)) as usize;
    }

    let n_h = docs.iter().filter(|d| d.label == "human").count();
    let n_l = docs.len() - n_h;
    println!("# botest smoke eval\n");
    println!(
        "Smoke test on {} fixture paragraphs ({n_h} human, {n_l} generated) and {} polished pairs. \
         Not a benchmark: the set is small, hand-assembled and shares its authors with the rules. \
         It checks that the pipeline runs end to end and moves in the expected direction.\n",
        docs.len(),
        pairs.len()
    );
    println!("- model: {model_name}");
    println!(
        "- calibration: {}{}",
        engine.calibration().version,
        if engine.calibration().languages.values().any(|l| l.calibrated) { "" } else { " (not fitted)" }
    );
    let digests: Vec<String> = langs.iter().map(|l| format!("{l} {}", analyzer.rules(&Lang::new(l)).digest)).collect();
    println!("- rules: {}", digests.join(", "));
    println!("- format: plain; languages given, not guessed\n");

    let cols: Vec<(String, String)> = words.keys().cloned().collect();
    println!("## Signal hit rates\n");
    println!("Share of documents with at least one hit, then hits per 1000 words.\n");
    print!("| signal |");
    for (l, lab) in &cols {
        print!(" {l} {lab} |");
    }
    println!();
    print!("|---|");
    for _ in &cols {
        print!("---|");
    }
    println!();
    for fam in FAMILIES {
        print!("| {fam} |");
        for k in &cols {
            let (hd, h) = hit_docs[fam].get(k).copied().unwrap_or_default();
            let (nd, nw) = words[k];
            print!(" {} / {:.1} |", pct(hd, nd), 1000.0 * h as f64 / nw.max(1) as f64);
        }
        println!();
    }
    print!("| documents / words |");
    for k in &cols {
        print!(" {} / {} |", words[k].0, words[k].1);
    }
    println!("\n");

    println!("## Sentence-level AUROC\n");
    println!(
        "Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.\n"
    );
    println!("| lang | model | features | fused | sentences (generated / human) |");
    println!("|---|---|---|---|---|");
    for lang in &langs {
        let get = |k: &'static str| sent.get(&(lang.to_string(), k));
        let a = |k: &'static str| get(k).and_then(|(p, n)| auroc(p, n));
        let counts = get("fused").map(|(p, n)| format!("{} / {}", p.len(), n.len())).unwrap_or_default();
        println!(
            "| {lang} | {} | {} | {} | {counts} |",
            fmt_opt(a("model")),
            fmt_opt(a("features")),
            fmt_opt(a("fused"))
        );
    }
    println!();

    println!("## Document-level scores\n");
    println!(
        "One row per language present in the data. `TPR at 5% FPR` uses a threshold taken from \
         this language's own human documents, so it says what share of generated text is caught \
         when one human document in twenty is flagged. The interval is Hanley and McNeil's, at \
         95%; held-out sets differ in size by more than a factor of two, and a language with a \
         few hundred generated documents has a wider interval than the digits suggest.\n"
    );
    println!("| lang | documents (generated / human) | doc AUROC | 95% interval | TPR | FPR achieved | threshold |");
    println!("|---|---|---|---|---|---|---|");
    for lang in &langs {
        let Some((pos, neg)) = doc_scores.get(lang) else { continue };
        let a = auroc(pos, neg);
        let ci = a.and_then(|a| auroc_ci95(a, pos.len(), neg.len()));
        let interval = match (a, ci) {
            (Some(a), Some(h)) => format!("{:.3} to {:.3}", (a - h).max(0.0), (a + h).min(1.0)),
            _ => "n/a".into(),
        };
        let t = tpr_at_fpr(pos, neg, 0.05);
        println!(
            "| {lang} | {} / {} | {} | {interval} | {} | {} | {} |",
            pos.len(),
            neg.len(),
            fmt_opt(a),
            fmt_opt(t.map(|(tpr, _, _)| tpr)),
            fmt_opt(t.map(|(_, fpr, _)| fpr)),
            fmt_opt(t.map(|(_, _, cut)| cut)),
        );
    }
    println!();

    println!("## Documents at moderate or heavy, by domain\n");
    println!("For human text this is the false-positive share; it is reported per domain on purpose.\n");
    println!("| lang | label | domain | documents | moderate or heavy |");
    println!("|---|---|---|---|---|");
    for ((l, lab, dom), (n, k)) in &by_domain {
        println!("| {l} | {lab} | {dom} | {n} | {} |", pct(*k, *n));
    }
    println!();

    if !pairs.is_empty() {
        println!("## Polished pairs\n");
        println!("Human paragraphs and a model's revision of each, by pass (see fixtures/README.md).\n");
        println!(
            "| lang | pass | pairs | word edit ratio | jaccard distance | mean score human | mean score revised | revised scores higher |"
        );
        println!("|---|---|---|---|---|---|---|---|");
        let combos: Vec<(String, String)> = {
            let mut c: Vec<(String, String)> = pairs.iter().map(|p| (p.lang.clone(), p.pass.clone())).collect();
            c.sort();
            c.dedup();
            c
        };
        for (lang, pass) in &combos {
            let ps: Vec<&mut Pair> = pairs.iter_mut().filter(|p| &p.lang == lang && &p.pass == pass).collect();
            if ps.is_empty() {
                continue;
            }
            let (mut er, mut jd, mut sh, mut sp, mut higher) = (0.0, 0.0, 0.0, 0.0, 0);
            let n = ps.len();
            for p in ps {
                let e = edit::edit_ratios(&p.human, &p.polished);
                p.word_levenshtein_ratio = Some(e.word_levenshtein_ratio);
                p.char_levenshtein_ratio = e.char_levenshtein_ratio;
                p.jaccard_distance = Some(e.jaccard_distance);
                let o = Options { lang: Some(Lang::new(lang)), format: Format::Plain };
                let (a, b) = (
                    engine.score(&p.human, &o)?.doc.score.unwrap_or(0.0),
                    engine.score(&p.polished, &o)?.doc.score.unwrap_or(0.0),
                );
                er += e.word_levenshtein_ratio as f64;
                jd += e.jaccard_distance as f64;
                sh += a as f64;
                sp += b as f64;
                higher += (b > a) as usize;
            }
            let n_f = n as f64;
            println!(
                "| {lang} | {pass} | {n} | {:.3} | {:.3} | {:.3} | {:.3} | {} |",
                er / n_f,
                jd / n_f,
                sh / n_f,
                sp / n_f,
                pct(higher, n)
            );
        }
        println!();
        if args.write_pairs {
            let body: String = pairs.iter().map(|p| serde_json::to_string(p).unwrap() + "\n").collect();
            std::fs::write(&pairs_path, body)?;
            eprintln!("wrote edit ratios to {}", pairs_path.display());
        }
    }

    if !guessed.is_empty() {
        println!("## Language detection\n");
        println!(
            "The language guessed from the text alone, against the language the row \
             declares. This is what a reader gets when they paste something in without \
             saying what it is, so a language the model covers but the guesser cannot name \
             is not reachable: it is refused with `und`.\n"
        );
        println!("| declared | documents | identified correctly | unidentified | named as something else |");
        println!("|---|---|---|---|---|");
        for (lang, counts) in &guessed {
            let total: usize = counts.values().sum();
            let right = counts.get(lang).copied().unwrap_or(0);
            let none = counts.get("und").copied().unwrap_or(0);
            let wrong: Vec<String> = counts
                .iter()
                .filter(|(k, _)| *k != lang && k.as_str() != "und")
                .map(|(k, n)| format!("{k} {}", pct(*n, total)))
                .collect();
            println!(
                "| {lang} | {total} | {} | {} | {} |",
                pct(right, total),
                pct(none, total),
                if wrong.is_empty() { "-".into() } else { wrong.join(", ") }
            );
        }
        println!();
    }

    if args.gates {
        println!("## Gates\n");
        println!(
            "Spec gates for slice 2. Sentence labels here come from document labels, so the AUROC row is a proxy until a human-annotated set exists.\n"
        );
        println!(
            "A language ships as supported only if it passes every gate on its own held-out set. \
             The document AUROC bar is the one that decides it, and it is decided on the point \
             estimate, which is how it was pre-registered: the interval in the document table is \
             there to be read, not to rescue a number that missed.\n"
        );
        println!(
            "| lang | doc AUROC (>= 0.93) | TPR at 5% FPR | worst dated domain FP (<= 5%) | sentence ECE (< 0.1) | sentence AUROC, proxy (> 0.85) | verdict |"
        );
        println!("|---|---|---|---|---|---|---|");
        for (lang, (p, y)) in &cal_pts {
            let e = ece(p, y, 10);
            let a = sent.get(&(lang.clone(), "fused")).and_then(|(pos, neg)| auroc(pos, neg));
            let doc = doc_scores.get(lang);
            let da = doc.and_then(|(p, n)| auroc(p, n));
            let tpr = doc.and_then(|(p, n)| tpr_at_fpr(p, n, 0.05)).map(|(tpr, _, _)| tpr);
            // The false-positive bar belongs in the verdict rather than in a sentence
            // under the table. It is taken over the domains whose dates can be verified
            // per row: an undated human source may itself contain generated passages, so
            // a "false positive" there may be a true one, and training/DATING.md already
            // says those sources are reported separately and never folded in.
            let worst = by_domain
                .iter()
                .filter(|((l, lab, dom), _)| l == lang && lab == "human" && !UNDATED_DOMAINS.contains(&dom.as_str()))
                .map(|((_, _, dom), (n, k))| (100.0 * *k as f64 / (*n).max(1) as f64, dom.clone()))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            let mark = |ok: bool| if ok { "pass" } else { "FAIL" };
            // A gate with no data is not a pass. Only a measured number can clear a bar.
            let ok = da.is_some_and(|v| v >= 0.93)
                && e.is_some_and(|v| v < 0.1)
                && a.is_some_and(|v| v > 0.85)
                && worst.as_ref().is_some_and(|(v, _)| *v <= 5.0);
            println!(
                "| {lang} | {} {} | {} | {} | {} {} | {} {} | {} |",
                fmt_opt(da),
                da.map(|v| mark(v >= 0.93)).unwrap_or(""),
                fmt_opt(tpr),
                worst.as_ref().map(|(v, d)| format!("{v:.0}% {d} {}", mark(*v <= 5.0))).unwrap_or_else(|| "n/a".into()),
                fmt_opt(e),
                e.map(|v| mark(v < 0.1)).unwrap_or(""),
                fmt_opt(a),
                a.map(|v| mark(v > 0.85)).unwrap_or(""),
                if ok { "supported" } else { "NOT SUPPORTED" }
            );
        }
        println!("\nFalse positives are the human rows of the domain table above, one per domain, never averaged.\n");
        // Named, with their rates, rather than left out quietly.
        let undated: Vec<String> = by_domain
            .iter()
            .filter(|((_, lab, dom), _)| lab == "human" && UNDATED_DOMAINS.contains(&dom.as_str()))
            .map(|((l, _, dom), (n, k))| format!("{l} {dom} {} of {n}", pct(*k, *n)))
            .collect();
        if !undated.is_empty() {
            println!(
                "Outside the bar because their dates cannot be verified per row \
                 (training/DATING.md): {}. A human source that may itself contain generated \
                 passages cannot settle whether a flag there is a false positive.\n",
                undated.join(", ")
            );
        }
    }

    // Human text a model rewrote: the hard positives, kept out of the gate numbers so
    // that rounds stay comparable, and reported here rather than dropped.
    if !polished.is_empty() {
        let mut ps: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        for d in &polished {
            let opts = Options { lang: Some(Lang::new(&d.lang)), format: Format::Plain };
            if let Some(s) = engine.score(&d.text, &opts)?.doc.score {
                ps.entry(d.lang.clone()).or_default().push(s);
            }
        }
        println!("## Polished human text\n");
        println!(
            "Human documents a model rewrote, scored at the same threshold as the gate table: the \
             share caught when one human document in twenty is flagged. These rows are not part of \
             any gate, because rewritten human text is a different question from generated text.\n"
        );
        println!("| lang | documents | caught at 5% FPR |");
        println!("|---|---|---|");
        for (lang, scores) in &ps {
            let caught = doc_scores.get(lang).and_then(|(_, neg)| tpr_at_fpr(scores, neg, 0.05));
            println!("| {lang} | {} | {} |", scores.len(), fmt_opt(caught.map(|(tpr, _, _)| tpr)));
        }
        println!();
    }

    // Localisation: does a span score follow provenance inside one document?
    // Only the languages this run is about. There are thirteen splice files now, roughly
    // 7,500 documents, and scoring every one of them inside every per-language run would
    // cost more than the gates themselves.
    let splice_files: Vec<PathBuf> = jsonl_files(&fx.join("splice"))?
        .into_iter()
        .filter(|p| {
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            langs.is_empty() || langs.iter().any(|l| l == stem)
        })
        .collect();
    if !splice_files.is_empty() {
        let mut sent_dump = match &args.dump_sentences {
            Some(p) => {
                let mut f = std::io::BufWriter::new(std::fs::File::create(p)?);
                writeln!(f, "# model={model_name} calibration={}", engine.calibration().version)?;
                writeln!(
                    f,
                    "id,lang,direction,inside_span,score,tokens,mean_logit,max_logit,top3_logit,share_positive"
                )?;
                Some(f)
            }
            None => None,
        };
        let mut loc: BTreeMap<String, Split> = BTreeMap::new();
        let mut direction: BTreeMap<(String, String), (usize, usize)> = BTreeMap::new();
        for p in &splice_files {
            for d in read_jsonl::<Splice>(p)? {
                let opts = Options { lang: Some(Lang::new(&d.lang)), format: Format::Plain };
                let (_, sents) = engine.score_with_sentences(&d.text, &opts)?;
                if sents.is_empty() {
                    continue;
                }
                // The fixtures carry character offsets; sentences carry byte offsets.
                let char_at = |b: usize| d.text[..b].chars().count();
                let overlaps = |spans: &[Vec<usize>], s: &botest_core::SentenceScore| {
                    let (a, b) = (char_at(s.start), char_at(s.end));
                    let inside: usize = spans.iter().map(|r| b.min(r[1]).saturating_sub(a.max(r[0]))).sum();
                    inside * 2 > b - a
                };
                let e = loc.entry(d.lang.clone()).or_default();
                for s in &sents {
                    let inside = overlaps(&d.ai_spans, s);
                    if inside {
                        e.0.push(s.score)
                    } else {
                        e.1.push(s.score)
                    }
                    if let Some(f) = sent_dump.as_mut() {
                        let a = s.agg;
                        writeln!(
                            f,
                            "{},{},{},{},{:.6},{},{},{},{},{}",
                            d.id.replace(',', ";"),
                            d.lang,
                            d.direction.replace(',', ";"),
                            inside as u8,
                            s.score,
                            a.map(|a| a.tokens.to_string()).unwrap_or_default(),
                            a.map(|a| format!("{:.6}", a.mean_logit)).unwrap_or_default(),
                            a.map(|a| format!("{:.6}", a.max_logit)).unwrap_or_default(),
                            a.map(|a| format!("{:.6}", a.top3_logit)).unwrap_or_default(),
                            a.map(|a| format!("{:.6}", a.share_positive)).unwrap_or_default(),
                        )?;
                    }
                }
                // The inserted run must stand out from its host in the expected direction.
                let (ins, host): (Vec<&botest_core::SentenceScore>, Vec<_>) =
                    sents.iter().partition(|s| overlaps(&d.inserted_spans, s));
                if let (Some(i), false) = (
                    ins.iter().map(|s| s.score).fold(None::<f32>, |m, x| Some(m.map_or(x, |m: f32| m.max(x)))),
                    host.is_empty(),
                ) {
                    let worst_host = host.iter().map(|s| s.score).fold(f32::NEG_INFINITY, f32::max);
                    let best_host = host.iter().map(|s| s.score).fold(f32::INFINITY, f32::min);
                    let ins_min = ins.iter().map(|s| s.score).fold(f32::INFINITY, f32::min);
                    let ok = if d.direction == "ai_in_human" { i > worst_host } else { ins_min < best_host };
                    let cell = direction.entry((d.lang.clone(), d.direction.clone())).or_default();
                    cell.0 += 1;
                    cell.1 += ok as usize;
                }
                let _ = &d.id;
            }
        }
        println!("## Localisation\n");
        println!(
            "Spliced documents only: provenance changes inside one text (fixtures/splice). Sentence AUROC here is the gate for `clear`; document AUROC says nothing about it.\n"
        );
        println!("| lang | localisation AUROC (> 0.85) | sentences (generated / human) |");
        println!("|---|---|---|");
        for (lang, (pos, neg)) in &loc {
            let a = auroc(pos, neg);
            println!(
                "| {lang} | {} {} | {} / {} |",
                fmt_opt(a),
                a.map(|v| if v > 0.85 { "pass" } else { "FAIL" }).unwrap_or(""),
                pos.len(),
                neg.len()
            );
        }
        println!();
        println!("| lang | direction | documents | inserted run stands out (> 80%) |");
        println!("|---|---|---|---|");
        for ((lang, dir), (n, ok)) in &direction {
            println!(
                "| {lang} | {dir} | {n} | {} {} |",
                pct(*ok, *n),
                if *n > 0 && *ok * 100 > *n * 80 { "pass" } else { "FAIL" }
            );
        }
        println!();
    }

    println!("## Timing\n");
    println!("Wall time per document on this machine, {} documents, release build recommended.\n", docs.len());
    println!("| stage | median ms | p95 ms |");
    println!("|---|---|---|");
    println!("| feature layer | {:.2} | {:.2} |", quantile(&mut t_feat.clone(), 0.5), quantile(&mut t_feat, 0.95));
    println!(
        "| full score (features + model + fusion) | {:.1} | {:.1} |",
        quantile(&mut t_full.clone(), 0.5),
        quantile(&mut t_full, 0.95)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The measure the gates are compared on, and the one that was wrong: a threshold is
    /// only worth its name if the false-positive rate it actually achieves is the one
    /// claimed.
    #[test]
    fn the_threshold_achieves_the_false_positive_rate_it_claims() {
        let neg: Vec<f32> = (0..20).map(|i| i as f32 / 100.0).collect(); // 0.00 .. 0.19
        let pos = vec![0.19, 0.5, 0.9, 0.05];
        let (tpr, achieved, cut) = tpr_at_fpr(&pos, &neg, 0.05).unwrap();
        // One human in twenty may be flagged, so the cut sits just under the highest and
        // 0.19 is caught along with the two high positives.
        assert!((cut - 0.18).abs() < 1e-6, "cut {cut}");
        assert!((achieved - 0.05).abs() < 1e-6, "achieved {achieved}");
        assert!((tpr - 0.75).abs() < 1e-6, "tpr {tpr}");
    }

    /// The failure that reported a perfect score at a useless threshold. Almost every
    /// human document scores exactly zero, as they do in Spanish on the shipped model, so
    /// the 95th-percentile human score IS zero - and "at least zero" flags everything.
    #[test]
    fn a_pile_of_tied_human_scores_cannot_buy_a_free_true_positive_rate() {
        let mut neg = vec![0.0f32; 986];
        neg.extend((0..14).map(|i| 0.3 + i as f32 / 100.0));
        let pos: Vec<f32> = (0..100).map(|i| if i < 89 { 0.9 } else { 0.0 }).collect();

        let (tpr, achieved, cut) = tpr_at_fpr(&pos, &neg, 0.05).unwrap();
        assert_eq!(cut, 0.0, "the cut stays at the tied value");
        // The 11 positives inside the tie are not caught, and the rate the threshold
        // achieves is the 14 non-zero humans rather than everything.
        assert!((tpr - 0.89).abs() < 1e-6, "tpr {tpr}");
        assert!((achieved - 0.014).abs() < 1e-6, "achieved {achieved}");
    }

    #[test]
    fn with_too_few_humans_to_allow_one_through_the_threshold_sits_above_all_of_them() {
        // 10 humans: 5% of them is half a document, so none may be flagged.
        let neg: Vec<f32> = (0..10).map(|i| i as f32 / 10.0).collect(); // max 0.9
        let pos = vec![0.9, 0.91, 0.2];
        let (tpr, achieved, cut) = tpr_at_fpr(&pos, &neg, 0.05).unwrap();
        assert!((cut - 0.9).abs() < 1e-6, "cut {cut}");
        assert_eq!(achieved, 0.0);
        assert!((tpr - 1.0 / 3.0).abs() < 1e-6, "tpr {tpr}");
    }

    #[test]
    fn no_positives_or_no_negatives_is_not_a_score() {
        assert_eq!(tpr_at_fpr(&[], &[0.1], 0.05), None);
        assert_eq!(tpr_at_fpr(&[0.1], &[], 0.05), None);
    }

    /// Hanley and McNeil against their own worked example: with 0.893 on 51 positives
    /// and 58 negatives the standard error is about 0.031, so the half-width is ~0.061.
    #[test]
    fn the_interval_widens_as_the_positives_thin_out() {
        let wide = auroc_ci95(0.893, 51, 58).unwrap();
        assert!((wide - 0.061).abs() < 0.005, "got {wide}");
        // Same AUROC, ten times the documents: a much tighter interval.
        let tight = auroc_ci95(0.893, 510, 580).unwrap();
        assert!(tight < wide / 2.0, "{tight} should be far below {wide}");
        // A perfect separation has no spread left to estimate.
        assert!(auroc_ci95(1.0, 100, 100).unwrap() < 1e-9);
        assert_eq!(auroc_ci95(0.9, 0, 10), None);
    }

    #[test]
    fn a_perfect_separation_catches_everything() {
        let neg: Vec<f32> = (0..100).map(|i| i as f32 / 1000.0).collect(); // 0.000 .. 0.099
        let pos: Vec<f32> = (0..50).map(|i| 0.5 + i as f32 / 1000.0).collect();
        let (tpr, achieved, _) = tpr_at_fpr(&pos, &neg, 0.05).unwrap();
        assert_eq!(tpr, 1.0);
        assert!(achieved <= 0.05);
    }
}
