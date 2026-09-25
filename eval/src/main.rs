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
            let p = match std::env::var("BOTEST_QUANT").as_deref() {
                Ok("f32") => Precision::F32,
                _ => Precision::Q8_0,
            };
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
            for lang in ["en", "de"] {
                let p = fx.join(sub).join(format!("{lang}.jsonl"));
                if p.exists() {
                    docs.extend(read_jsonl::<Doc>(&p)?);
                }
            }
        }
    } else {
        for p in &args.data {
            let rows: Vec<Doc> = read_jsonl(p)?;
            docs.extend(rows.into_iter().filter(|d| d.label != "polished").take(args.limit));
        }
    }
    for d in &mut docs {
        if d.label == "ai" {
            d.label = "llm".into();
        }
    }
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
    let (mut t_feat, mut t_full) = (Vec::new(), Vec::new());
    let mut dump = match &args.dump {
        Some(p) => {
            let mut f = std::io::BufWriter::new(std::fs::File::create(p)?);
            writeln!(f, "id,lang,label,domain,words,score")?;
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
                "{},{},{},{},{},{}",
                d.id.replace(',', ";"),
                d.lang,
                d.label,
                d.domain.replace(',', ";"),
                r.doc.words,
                r.doc.score.map(|s| format!("{s:.6}")).unwrap_or_default()
            )?;
        }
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
    println!("- rules: en {}, de {}", analyzer.rules(&Lang::new("en")).digest, analyzer.rules(&Lang::new("de")).digest);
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
    for lang in ["en", "de"] {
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
    println!(
        "Document-level AUROC of the document score: en {}, de {}.\n",
        fmt_opt(doc_scores.get("en").and_then(|(p, n)| auroc(p, n))),
        fmt_opt(doc_scores.get("de").and_then(|(p, n)| auroc(p, n)))
    );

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
        for (lang, pass) in [("en", "polish"), ("en", "rewrite"), ("de", "polish"), ("de", "rewrite")] {
            let ps: Vec<&mut Pair> = pairs.iter_mut().filter(|p| p.lang == lang && p.pass == pass).collect();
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

    if args.gates {
        println!("## Gates\n");
        println!(
            "Spec gates for slice 2. Sentence labels here come from document labels, so the AUROC row is a proxy until a human-annotated set exists.\n"
        );
        println!("| lang | sentence ECE (< 0.1) | sentence AUROC, proxy (> 0.85) |");
        println!("|---|---|---|");
        for (lang, (p, y)) in &cal_pts {
            let e = ece(p, y, 10);
            let a = sent.get(&(lang.clone(), "fused")).and_then(|(pos, neg)| auroc(pos, neg));
            let mark = |ok: bool| if ok { "pass" } else { "FAIL" };
            println!(
                "| {lang} | {} {} | {} {} |",
                fmt_opt(e),
                e.map(|v| mark(v < 0.1)).unwrap_or(""),
                fmt_opt(a),
                a.map(|v| mark(v > 0.85)).unwrap_or("")
            );
        }
        println!("\nFalse positives are the human rows of the domain table above, one per domain, never averaged.\n");
    }

    // Localisation: does a span score follow provenance inside one document?
    let splice_files: Vec<PathBuf> =
        ["en", "de"].iter().map(|l| fx.join("splice").join(format!("{l}.jsonl"))).filter(|p| p.exists()).collect();
    if !splice_files.is_empty() {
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
                    if overlaps(&d.ai_spans, s) { e.0.push(s.score) } else { e.1.push(s.score) }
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
