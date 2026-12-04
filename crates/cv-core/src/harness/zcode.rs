//! ZCode (Z.ai) adapter — `~/.zcode/cli/db/db.sqlite`. **sqlite feature only.**
//!
//! ZCode's CLI/desktop session store is an **OpenCode 1.x fork**. The three tables and their
//! payloads are OpenCode's — `session` (one row per session), `message` (`data` = the message Info
//! JSON), `part` (`data` = the Part JSON) — and the part taxonomy is the same one
//! [`super::opencode`] documents (`text`, `reasoning` with `metadata.anthropic.signature`, `tool`
//! with a `state` union, `file`, `step-start`, `step-finish`, `compaction`, …). Reading therefore
//! reuses OpenCode's SQLite codec verbatim ([`opencode::stream_conn_as`]); this module's job is the
//! store's location, its ids, and re-tagging everything the codec produced from
//! [`Harness::OpenCode`] to [`Harness::Zcode`].
//!
//! ## What the fork changed (all of it on the store side)
//!
//! * **Ids.** Session ids are `sess_<uuid>` (OpenCode: `ses_`), message ids
//!   `msg_<base36>_<uuid>`, part ids `part_<base36>_<uuid>`. The reader never parses them; the
//!   emitter writes the native spellings so the rest of ZCode's tooling keeps recognising them.
//! * **`session` columns.** OpenCode's `model`, `cost` and `tokens_*` are gone (the model lives
//!   per message, in `message.data.modelSelection`). Added: `workspace_id`, `parent_id`, `path`,
//!   `permission` (JSON, e.g. `{"mode":"build"}`), `summary_*`, `revert`, `time_compacting`,
//!   `time_archived`, `task_type`, `title_source`, `title_message_id`, `time_title_updated`,
//!   `trace_id`, `time_deleted`, `last_outcome`, `owner_project_path`.
//! * **`sequence`.** `message` and `part` carry an explicit `sequence` the app orders by.
//! * **`message.data` extras** beyond OpenCode's Info JSON: `modelSelection`, `semantics`
//!   (`origin`/`kind`/visibility), `anchor` (`turnId`), `contextSnapshot`, `agent`, `parentID`,
//!   `path`, `mode`.
//! * **Sibling tables** OpenCode 1.x does not have: `session_input` (admitted prompts),
//!   `session_entry`, `session_runtime_presence`. They are per-live-turn bookkeeping; a ported
//!   session reads without them, so discovery and the reader ignore them.
//!
//! ## Where sessions live
//!
//! `${ZCODE_HOME:-~/.zcode}/cli/db/db.sqlite` — the same dot-dir on Windows, macOS and Linux
//! (ZCode does not use XDG/Application Support). The database is WAL-mode and the app may be
//! running, so it is opened read-only ([`crate::harness::store::sqlite::open_ro`]) and never
//! checkpointed. `db.sqlite-wal`/`-shm` are the database's own sidecars; `rollout/` beside it
//! holds per-request model-IO debug dumps, not sessions.

use super::opencode;
use super::Adapter;
use crate::ir::*;
use crate::stream::{Checkpoint, Demand, Flow, MessageSink, Tier};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

mod emit;
pub use emit::emit;
pub(crate) use emit::emit_staged;

pub struct Zcode {
    /// `…/.zcode/cli/db/db.sqlite`, when it exists.
    db: Option<PathBuf>,
    skipped: Vec<crate::Skipped>,
}

/// This adapter with no store: it discovers nothing and answers every fact that does not depend
/// on where the store lives ([`super::rootless`]).
pub(crate) static ROOTLESS: Zcode = Zcode {
    db: None,
    skipped: Vec::new(),
};

impl Zcode {
    pub fn detect() -> Self {
        Zcode {
            db: zcode_db(),
            skipped: Vec::new(),
        }
    }

    /// An adapter over an explicit `db.sqlite` (a fixture, `--out`, or a re-parse of a just-written
    /// store).
    pub fn with_db(db: PathBuf) -> Self {
        Zcode {
            db: Some(db),
            skipped: Vec::new(),
        }
    }
}

/// `${ZCODE_HOME:-~/.zcode}/cli/db/db.sqlite`, when it exists.
fn zcode_db() -> Option<PathBuf> {
    let home = match std::env::var_os("ZCODE_HOME") {
        Some(h) => PathBuf::from(h),
        None => crate::env::home_dir()?.join(".zcode"),
    };
    let db = home.join("cli").join("db").join("db.sqlite");
    db.is_file().then_some(db)
}

/// Present each message under [`Harness::Zcode`]'s bag instead of OpenCode's. OpenCode's codec
/// fills `extra["opencode"]`; the record shapes are identical, so only the key changes.
///
/// It also dates the tool-result turns the codec synthesizes: a store folds a result into its
/// call's `tool` part, so the split-out turn has no timestamp of its own. It happened during the
/// turn that made the call, so it takes that turn's timestamp — without this every target has to
/// supply one and reports `tool timestamps supplied by target`.
struct Retag<'a> {
    inner: &'a mut dyn MessageSink,
    last_ts: Option<chrono::DateTime<chrono::Utc>>,
}

impl MessageSink for Retag<'_> {
    fn tier(&self) -> Tier {
        self.inner.tier()
    }

    fn message(&mut self, mut m: Message) -> Flow {
        if m.role == Role::Tool && m.timestamp.is_none() {
            m.timestamp = self.last_ts;
        }
        if m.timestamp.is_some() {
            self.last_ts = m.timestamp;
        }
        if let Some(bag) = m.extra.remove(Harness::OpenCode.as_str()) {
            m.extra.insert(Harness::Zcode.as_str().to_string(), bag);
        }
        self.inner.message(m)
    }

    fn take_error(&mut self) -> Option<anyhow::Error> {
        self.inner.take_error()
    }

    fn meta(&mut self, session: &Session) {
        let mut tagged = session.clone();
        tagged.harness = Harness::Zcode;
        self.inner.meta(&tagged);
    }

    fn dependency(&mut self, path: &Path) {
        self.inner.dependency(path);
    }

    fn append_only_dependency(&mut self, path: &Path) {
        self.inner.append_only_dependency(path);
    }

    fn wants_checkpoint(&mut self, offset: u64) -> bool {
        self.inner.wants_checkpoint(offset)
    }

    fn wants_final_checkpoint(&mut self, offset: u64) -> bool {
        self.inner.wants_final_checkpoint(offset)
    }

    fn checkpoint(&mut self, cp: &mut Checkpoint) {
        self.inner.checkpoint(cp);
    }
}

/// The codec's session header and its session-level bag, tagged ZCode.
fn retag_session(session: &mut Session) {
    session.harness = Harness::Zcode;
    if let Some(bag) = session.extra.remove(Harness::OpenCode.as_str()) {
        session.extra.insert(Harness::Zcode.as_str().to_string(), bag);
    }
}

impl Adapter for Zcode {
    fn harness(&self) -> Harness {
        Harness::Zcode
    }

    fn roots(&self) -> Vec<PathBuf> {
        self.db
            .as_deref()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .into_iter()
            .collect()
    }

    fn discover(&self) -> Result<crate::Discovered> {
        let mut out = crate::Discovered {
            refs: Vec::new(),
            skipped: self.skipped.clone(),
        };
        let Some(db) = self.db.as_deref() else {
            return Ok(out);
        };
        let refs = out.keep(db, opencode::discover_db(db)).unwrap_or_default();
        out.refs = refs
            .into_iter()
            .map(|mut r| {
                r.harness = Harness::Zcode;
                r
            })
            .collect();
        Ok(out)
    }

    /// ZCode's sessions are rows of its database, written in place.
    fn watch_policy(&self, _r: &SessionRef) -> super::WatchPolicy {
        super::WatchPolicy::Database
    }

    fn stream(&self, r: &SessionRef, opts: &Demand, sink: &mut dyn MessageSink) -> Result<Session> {
        let conn =
            crate::harness::store::sqlite::open_ro(&r.path).with_context(|| format!("opening {}", r.path.display()))?;
        let mut retag = Retag { inner: sink, last_ts: None };
        let mut session = conn.read(|conn, reads| {
            opencode::stream_conn_from(Harness::Zcode, conn, reads, r, opts, &mut retag)
        })?;
        retag_session(&mut session);
        Ok(session)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Discovery tags ZCode rows as ZCode, never OpenCode, and reads the real store's
    /// `sess_` ids. `None` (no store on this machine) is a pass, not a skip.
    #[test]
    fn detect_tags_sessions_as_zcode() -> Result<()> {
        let adapter = Zcode::detect();
        for r in adapter.discover()?.refs {
            assert_eq!(r.harness, Harness::Zcode, "{}", r.id);
        }
        Ok(())
    }

    /// The retag wrapper moves the harness bag without touching anything else.
    #[test]
    fn retag_moves_the_bag() {
        let mut msg = Message::new(Role::Assistant);
        msg.harness_extra_mut(Harness::OpenCode)
            .insert("finish".into(), serde_json::json!("stop"));
        let mut got = None;
        struct Collect<'a>(&'a mut Option<Message>);
        impl MessageSink for Collect<'_> {
            fn message(&mut self, m: Message) -> Flow {
                *self.0 = Some(m);
                Flow::Continue
            }
        }
        let mut collect = Collect(&mut got);
        let mut retag = Retag { inner: &mut collect, last_ts: None };
        assert_eq!(retag.message(msg), Flow::Continue);
        let out = got.expect("delivered");
        assert!(out.harness_extra(Harness::OpenCode).is_none());
        assert_eq!(
            out.harness_extra(Harness::Zcode)
                .and_then(|b| b.get("finish"))
                .and_then(|v| v.as_str()),
            Some("stop")
        );
    }
}
