//! The ZCode emitter: an IR [`Session`] written into ZCode's `db.sqlite`.
//!
//! ZCode's store is an OpenCode-1.x fork (see [`super`]), so this writer is the OpenCode v1 writer
//! with the fork's columns: `session` has no `model`/`cost`/`tokens_*` (the model lives per message
//! in `modelSelection`), `message`/`part` carry an explicit `sequence`, and the session row states
//! the working directory in `directory`/`path`/`owner_project_path` plus its `permission` JSON.
//!
//! Every INSERT names ZCode's own columns only. A scratch store (`--out`) is bootstrapped with
//! ZCode's observed DDL; against a real store the `CREATE TABLE IF NOT EXISTS` calls no-op and the
//! rows land beside the app's own. Rows are written in one `BEGIN IMMEDIATE` transaction and the
//! verifier re-reads the *uncommitted* transaction before it commits, as every SQLite target does
//! ([`crate::emit::stage::StagedSource::Sqlite`]).
//!
//! ## Ids and ordering
//!
//! Native ids are `sess_<uuid>`, `msg_<base36>_<uuid>`, `part_<base36>_<uuid>`; the base36 run is
//! the writer's own counter, so any 8 alphanumerics keep the shape. Message ids embed a monotonic
//! counter and `sequence` is contiguous from 0, because the app orders a session by `sequence`
//! (the reader orders by `message.time_created, id`).

use crate::emit::*;
use crate::harness::opencode::provider_id;
use crate::harness::EmitResult;
use crate::ir::{Block, Role, Session};
use anyhow::{Context, Result};
use rusqlite::{params, Connection, TransactionBehavior};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use uuid::Uuid;

/// The app build whose store shape this writer targets (`session.version`); the column set is
/// stable across the fork's 0.1x line. An existing row keeps whatever it holds.
const SESSION_VERSION: &str = "0.18.3";

/// Where ZCode's `db.sqlite` lives for a given `--out`/storage root: the db file itself when pointed
/// at one, else `<out_dir>/db.sqlite`. `roots()` hands `port` the directory that holds the database.
fn zcode_db_path(out_dir: &Path) -> PathBuf {
    if out_dir.is_file() || out_dir.extension().is_some_and(|e| e == "sqlite") {
        out_dir.to_path_buf()
    } else {
        out_dir.join("db.sqlite")
    }
}

/// `proj_<sanitized directory>`, ZCode's project key: lowercase, every run of characters outside
/// `[a-z0-9.]` folded to one `-`, ends trimmed. `C:\Users\admin\.zcode\workspace\default` becomes
/// `proj_c-users-admin-.zcode-workspace-default`.
fn project_id(cwd: &str) -> String {
    let mut out = String::with_capacity(cwd.len() + 5);
    let mut dash = false;
    for c in cwd.chars() {
        let c = c.to_ascii_lowercase();
        if c.is_ascii_alphanumeric() || c == '.' {
            out.push(c);
            dash = false;
        } else if !dash {
            out.push('-');
            dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "proj_global".to_string()
    } else {
        format!("proj_{trimmed}")
    }
}

/// The 8-character base36 run native ids carry between the type prefix and the uuid.
fn base36(mut n: u64) -> String {
    const DIGITS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut out = [b'0'; 8];
    for slot in out.iter_mut().rev() {
        *slot = DIGITS[(n % 36) as usize];
        n /= 36;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn message_id(seq: u64) -> String {
    format!("msg_{}_{}", base36(seq + 1), Uuid::now_v7())
}

fn part_id(seq: u64, index: u64) -> String {
    format!(
        "part_{}_{}",
        base36(seq.saturating_mul(1024).saturating_add(index).saturating_add(1)),
        Uuid::now_v7()
    )
}

/// Export to ZCode's native SQLite store. See the module doc for the layout.
pub fn emit(session: &Session, out_dir: &Path, opts: &EmitOptions) -> Result<EmitResult> {
    emit_staged(session, out_dir, opts, None)
}

pub(crate) fn emit_staged(
    session: &Session,
    out_dir: &Path,
    opts: &EmitOptions,
    verify: Option<crate::emit::stage::VerifyFn<'_>>,
) -> Result<EmitResult> {
    opts.validate_ids()?;
    // Reject unreadable sources before creating output; the store also guards its commit.
    crate::harness::wire::write::check_source_fields(session)?;
    emit_zcode_db(session, out_dir, opts, verify)
}

fn emit_zcode_db(
    session: &Session,
    out_dir: &Path,
    opts: &EmitOptions,
    verify: Option<crate::emit::stage::VerifyFn<'_>>,
) -> Result<EmitResult> {
    let new_id = opts
        .new_id
        .clone()
        .unwrap_or_else(|| format!("sess_{}", Uuid::now_v7()));
    let cwd = effective_cwd(session, opts);
    let cwd_str = cwd
        .as_ref()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();

    let db_path = zcode_db_path(out_dir);
    let mut guard = crate::emit::stage::SqliteRollbackGuard::prepare(&db_path)?;
    let result = EmitResult {
        path: db_path.clone(),
        new_id: new_id.clone(),
        resume_hint: Some(format!(
            "open ZCode and pick “{}” (zcode {new_id})",
            session.title.as_deref().unwrap_or("the ported session")
        )),
        ..Default::default()
    };
    let mut conn = Connection::open(&db_path).with_context(|| format!("opening {}", db_path.display()))?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    write_database_with_verify(session, opts, &new_id, &cwd_str, &mut conn, Some((&result, verify)))?;
    guard.disarm();
    Ok(result)
}

fn write_database_with_verify(
    session: &Session,
    opts: &EmitOptions,
    new_id: &str,
    cwd_str: &str,
    conn: &mut Connection,
    verify_ctx: Option<(&EmitResult, Option<crate::emit::stage::VerifyFn<'_>>)>,
) -> Result<()> {
    let resolver = session.resolver();
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    // The fork's schema. `IF NOT EXISTS` no-ops against a real store, and every INSERT below names
    // only columns both layouts have, so a real store's extra columns keep their defaults.
    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS session (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            workspace_id TEXT,
            parent_id TEXT,
            slug TEXT NOT NULL,
            directory TEXT NOT NULL,
            path TEXT,
            title TEXT NOT NULL,
            version TEXT NOT NULL,
            share_url TEXT,
            summary_additions INTEGER,
            summary_deletions INTEGER,
            summary_files INTEGER,
            summary_diffs TEXT,
            revert TEXT,
            permission TEXT,
            time_created INTEGER NOT NULL,
            time_updated INTEGER NOT NULL,
            time_compacting INTEGER,
            time_archived INTEGER,
            task_type TEXT NOT NULL DEFAULT 'interactive',
            title_source TEXT NOT NULL DEFAULT 'first_input',
            title_message_id TEXT,
            time_title_updated INTEGER,
            trace_id TEXT,
            time_deleted INTEGER,
            last_outcome TEXT,
            owner_project_path TEXT
         );
         CREATE TABLE IF NOT EXISTS message (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            time_created INTEGER NOT NULL,
            time_updated INTEGER NOT NULL,
            data TEXT NOT NULL,
            sequence INTEGER
         );
         CREATE TABLE IF NOT EXISTS part (
            id TEXT PRIMARY KEY,
            message_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            time_created INTEGER NOT NULL,
            time_updated INTEGER NOT NULL,
            data TEXT NOT NULL,
            sequence INTEGER
         );
         CREATE INDEX IF NOT EXISTS message_session_time_created_id_idx
             ON message (session_id, time_created, id);
         CREATE INDEX IF NOT EXISTS part_message_id_id_idx ON part (message_id, id);",
    )
    .context("creating zcode schema")?;

    let created = epoch_ms(session.created_at.or(session.updated_at));
    let updated = epoch_ms(session.updated_at.or(session.created_at));

    let exists: bool = tx
        .query_row("SELECT 1 FROM session WHERE id = ?1", [new_id], |_| Ok(true))
        .unwrap_or(false);
    if exists && !opts.force {
        let db_path = tx.path().map(PathBuf::from).unwrap_or_default();
        return Err(crate::publish::Exists {
            path: db_path,
            hint: "",
        }
        .into());
    }
    if exists {
        tx.execute("DELETE FROM part WHERE session_id = ?1", [new_id])?;
        tx.execute("DELETE FROM message WHERE session_id = ?1", [new_id])?;
        tx.execute("DELETE FROM session WHERE id = ?1", [new_id])?;
    }

    let project = project_id(cwd_str);
    let title = session.title.clone().unwrap_or_default();
    let permission = json!({ "mode": "build" }).to_string();

    tx.prepare(
        "INSERT INTO session \
         (id, project_id, slug, directory, path, title, version, permission, \
          time_created, time_updated, task_type, title_source, last_outcome, owner_project_path) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 'interactive', 'first_input', 'completed', ?11)",
    )?
    .execute(params![
        new_id,
        project,
        new_id,
        cwd_str,
        cwd_str,
        title,
        SESSION_VERSION,
        permission,
        created,
        updated,
        cwd_str,
    ])
    .context("inserting zcode session")?;

    // Tool results fold onto their assistant's `tool` part (the store has no result row of its
    // own); an orphan result — a call no turn of this session made — gets a part of its own.
    let mut tool_results: std::collections::HashMap<&str, &Block> = std::collections::HashMap::new();
    for msg in &session.messages {
        if msg.role == Role::Tool {
            for b in &msg.content {
                if let Block::ToolResult { tool_use_id, .. } = b {
                    tool_results.insert(tool_use_id.as_str(), b);
                }
            }
        }
    }
    let called = called_tool_ids(session);
    let turn_id = Uuid::now_v7().to_string();

    let mut message_insert = tx.prepare(
        "INSERT INTO message (id, session_id, time_created, time_updated, data, sequence) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
    )?;
    let mut part_insert = tx.prepare(
        "INSERT INTO part (id, message_id, session_id, time_created, time_updated, data, sequence) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
    )?;

    let base = created;
    let mut seq: u64 = 0;
    let mut turn_root: Option<String> = None;
    let mut last_mts = i64::MIN;
    for msg in &session.messages {
        // Tool turns fold into the assistant's parts; only an orphan result keeps a row.
        if msg.role == Role::Tool && !msg.content.iter().any(|b| is_orphan_result(b, &called)) {
            continue;
        }
        let role = match msg.role {
            Role::Assistant | Role::Tool => "assistant",
            Role::System => "system",
            _ => "user",
        };
        let mid = message_id(seq);
        if role == "user" {
            turn_root = Some(mid.clone());
        }
        // The store is read back with `ORDER BY time_created, id`, so the recorded time has to stay
        // monotonic in emission order: a source whose clock put a reply before the prompt it answers
        // (Claude does this when a turn's `thinking` starts before the prompt is stamped) would come
        // back swapped. Clamp forward; the tie is broken by the monotonic id. Only a message whose
        // own stamp lands earlier than the one before it is moved.
        let candidate = msg.timestamp.map(|t| t.timestamp_millis()).unwrap_or(base + seq as i64);
        let mts = candidate.max(last_mts);
        last_mts = mts;

        let mut mdata = Map::new();
        mdata.insert("role".into(), json!(role));
        let mut time = Map::new();
        time.insert("created".into(), json!(mts));
        if role == "assistant" {
            time.insert("completed".into(), json!(mts));
        }
        mdata.insert("time".into(), Value::Object(time));
        // Native rows point an assistant at the user message that opened its turn, never at the
        // previous assistant: a user→assistant chain keeps the reader's turn grouping stable.
        if role == "assistant" {
            if let Some(root) = &turn_root {
                mdata.insert("parentID".into(), json!(root));
            }
        }
        // The model lives per message. `modelID`/`providerID` are spelled as OpenCode's codec (and
        // cv's reader) expects; `modelId`/`modelSelection` are ZCode's own spellings. Writing both
        // keeps the row readable by each side and is what a native row effectively holds.
        if let Some(model) = msg.model.as_ref().or(session.model.as_ref()) {
            let provider = provider_id(session, model);
            mdata.insert("modelID".into(), json!(model));
            mdata.insert("providerID".into(), json!(provider));
            mdata.insert("modelId".into(), json!(model));
            mdata.insert("providerId".into(), json!(provider));
            mdata.insert(
                "modelSelection".into(),
                json!({ "providerId": provider, "modelId": model }),
            );
        }
        if let Some(u) = &msg.usage {
            let mut tokens = Map::new();
            tokens.insert("input".into(), json!(u.input_tokens.unwrap_or(0)));
            tokens.insert("output".into(), json!(u.output_tokens.unwrap_or(0)));
            tokens.insert("reasoning".into(), json!(u.reasoning_tokens.unwrap_or(0)));
            tokens.insert(
                "cache".into(),
                json!({
                    "read": u.cache_read_tokens.unwrap_or(0),
                    "write": u.cache_creation_tokens.unwrap_or(0)
                }),
            );
            mdata.insert("tokens".into(), Value::Object(tokens));
            if let Some(c) = u.cost_usd {
                mdata.insert("cost".into(), json!(c));
            }
        }
        let (origin, kind) = match (msg.role, msg.kind) {
            (Role::User, _) => ("real_user", "user_prompt"),
            (Role::Assistant, _) => ("agent_runtime", "assistant_response"),
            (Role::System, _) => ("agent_runtime", "system_prompt"),
            _ => ("tool_runtime", "tool_result"),
        };
        mdata.insert(
            "semantics".into(),
            json!({
                "origin": origin,
                "kind": kind,
                "uiVisibility": "visible",
                "providerVisibility": "visible",
                "transcriptVisibility": "visible"
            }),
        );
        mdata.insert("anchor".into(), json!({ "turnId": turn_id }));
        mdata.insert("agent".into(), json!("zcode-agent"));
        mdata.insert("mode".into(), json!("build"));
        if !cwd_str.is_empty() {
            mdata.insert("path".into(), json!({ "cwd": cwd_str, "root": cwd_str }));
        }

        message_insert
            .execute(params![
                mid,
                new_id,
                mts,
                mts,
                Value::Object(mdata).to_string(),
                seq as i64
            ])
            .context("inserting zcode message")?;

        let mut pidx: u64 = 0;

        for b in &msg.content {
            let fate = crate::emit::thinking::fate(b, crate::Harness::Zcode, opts.thinking, &resolver)?;
            if fate == ThinkingFate::Drop {
                continue;
            }
            let mut bytes = Vec::new();
            let mut part = crate::harness::wire::write::ObjectWriter::new(&mut bytes)?;
            match b {
                Block::Text { text, .. } => {
                    part.field("type", "text")?;
                    part.field_with("text", |w| crate::harness::wire::write::text(w, text, &resolver))?;
                    part.field("time", json!({ "start": mts, "end": mts }))?;
                }
                Block::Thinking { text, signature, .. } if fate == ThinkingFate::Keep => {
                    part.field("type", "reasoning")?;
                    part.field_with("text", |w| crate::harness::wire::write::text(w, text, &resolver))?;
                    part.field("blockIndex", pidx)?;
                    if let Some(sig) = signature {
                        part.field("metadata", json!({"anthropic":{"signature":sig}}))?;
                    }
                    part.field("time", json!({ "start": mts, "end": mts }))?;
                }
                Block::Thinking { .. } => {
                    let text = crate::emit::thinking::text_with_fate(b, fate).unwrap();
                    part.field("type", "text")?;
                    part.field_with("text", |w| crate::harness::wire::write::text(w, &text, &resolver))?;
                    part.field("time", json!({ "start": mts, "end": mts }))?;
                }
                Block::ToolUse { id, name, input, .. } => {
                    part.field("type", "tool")?;
                    part.field("callID", id)?;
                    part.field("tool", name)?;
                    part.field("blockIndex", pidx)?;
                    part.field_with("state", |w| {
                        tool_state(w, Some(input), tool_results.get(id.as_str()).copied(), &resolver)
                    })?;
                }
                Block::Opaque { .. } => continue,
                Block::Image {
                    media_type, data_ref, ..
                } => {
                    part.field("type", "file")?;
                    if let Some(mt) = media_type {
                        part.field("mime", mt)?;
                    }
                    if let Some(url) = data_ref {
                        part.field("url", url)?;
                    }
                }
                Block::File { mime, path, source, .. } => {
                    part.field("type", "file")?;
                    if let Some(mt) = mime {
                        part.field("mime", mt)?;
                    }
                    if let Some(url) = source.as_deref().or(path.as_deref()) {
                        part.field("url", url)?;
                    }
                }
                Block::ToolResult {
                    tool_use_id, tool_name, ..
                } if !called.contains(tool_use_id.as_str()) => {
                    part.field("type", "tool")?;
                    part.field("callID", tool_use_id)?;
                    part.field("tool", tool_name.as_deref().unwrap_or_default())?;
                    part.field_with("state", |w| tool_state(w, None, Some(b), &resolver))?;
                }
                Block::ToolResult { .. } => continue,
            }
            part.finish()?;
            let pid = part_id(seq, pidx);
            part_insert
                .execute(params![
                    pid,
                    mid,
                    new_id,
                    mts,
                    mts,
                    String::from_utf8(bytes)?,
                    pidx as i64
                ])
                .context("inserting zcode part")?;
            pidx += 1;
        }
        seq += 1;
    }

    drop(part_insert);
    drop(message_insert);
    // Revalidate after source reads, then let the caller re-read the uncommitted transaction.
    crate::harness::wire::write::check_source_fields(session)?;
    if let Some((result, Some(verify_fn))) = verify_ctx {
        verify_fn(crate::emit::stage::StagedSource::Sqlite { conn: &tx, result })?;
    }
    tx.commit()?;
    Ok(())
}

/// The `state` object of a ZCode `tool` part, shaped exactly as OpenCode's (the fork kept it):
/// the call's `input`, plus the paired result's status, output-or-error and structured `details`.
fn tool_state(
    writer: &mut dyn std::io::Write,
    input: Option<&crate::Json>,
    result: Option<&Block>,
    resolver: &crate::lazy::Resolver,
) -> Result<()> {
    use crate::harness::wire::write::{text, Object, ObjectWriter};
    let mut state = ObjectWriter::new(writer)?;
    if let Some(input) = input {
        state.field_with("input", |mut w| input.write_canonical(&mut w))?;
    }
    let Some(Block::ToolResult {
        content,
        is_error,
        details,
        ..
    }) = result
    else {
        state.field("status", "completed")?;
        return state.finish();
    };
    state.field("status", if *is_error { "error" } else { "completed" })?;
    state.field_with(if *is_error { "error" } else { "output" }, |w| {
        text(w, content, resolver)
    })?;
    if let Some(details) = details {
        let empty = Map::new();
        let initial = details.get("metadata").and_then(Value::as_object).unwrap_or(&empty);
        let mut meta = Object::new(initial);
        let mut present = !initial.is_empty();
        if let Value::Object(fields) = details {
            for (key, value) in fields {
                match key.as_str() {
                    "title" | "time" => state.field(key, value)?,
                    "metadata" if value.is_object() => {}
                    _ => {
                        meta.set(key, value);
                        present = true;
                    }
                }
            }
        } else {
            meta.set("details", details);
            present = true;
        }
        if present {
            state.field_with("metadata", |w| meta.write(w, |_, _, _| Ok(false)))?;
        }
    }
    state.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::Adapter;
    use crate::harness::Parse;
    use crate::ir::{Message, Session};

    fn sample() -> Session {
        let mut s = Session::new("src", crate::Harness::Claude);
        s.title = Some("round trip".into());
        s.cwd = Some(PathBuf::from("/tmp/work"));
        s.model = Some("claude-opus-5-5".into());
        let mut u = Message::new(Role::User);
        u.content.push(Block::from_text("hello there".into()));
        s.messages.push(u);
        let mut a = Message::new(Role::Assistant);
        a.content.push(Block::from_text("hi back".into()));
        s.messages.push(a);
        s
    }

    #[test]
    fn project_id_matches_the_apps_scheme() {
        assert_eq!(
            project_id("C:\\Users\\admin\\.zcode\\workspace\\default"),
            "proj_c-users-admin-.zcode-workspace-default"
        );
        assert_eq!(project_id(""), "proj_global");
    }

    #[test]
    fn ids_keep_the_native_shape() {
        let m = message_id(0);
        assert!(m.starts_with("msg_"), "{m}");
        assert_eq!(m.split('_').nth(1).map(str::len), Some(8), "{m}");
        let p = part_id(0, 0);
        assert!(p.starts_with("part_"), "{p}");
    }

    /// `cv port` always verifies: the emitter writes into an uncommitted transaction and the
    /// verifier re-reads it through the OpenCode codec before the commit. Strict mode must pass —
    /// every field the table claims has to survive that re-read.
    #[test]
    fn verified_emit_passes_strict_reparse() -> Result<()> {
        let world = crate::test_world("zcode-verified");
        let out = world.base.join("out");
        let mut session = sample();
        let mut a = Message::new(Role::Assistant);
        a.model = Some("claude-opus-5-5".into());
        a.content.push(Block::from_text("running it".into()));
        a.content.push(Block::ToolUse {
            id: "call_1".into(),
            name: "Bash".into(),
            input: json!({ "command": "ls" }).into(),
            namespace: None,
            extensions: Map::new(),
        });
        a.usage = Some(crate::ir::Usage {
            input_tokens: Some(12),
            output_tokens: Some(34),
            ..Default::default()
        });
        session.messages.push(a);
        let mut t = Message::new(Role::Tool);
        t.content.push(Block::ToolResult {
            tool_use_id: "call_1".into(),
            content: "a.txt".into(),
            is_error: false,
            tool_name: Some("Bash".into()),
            status: None,
            details: None,
            extensions: Map::new(),
        });
        session.messages.push(t);

        let opts = EmitOptions {
            strict: true,
            ..Default::default()
        };
        let (result, lost) = crate::emit::emit_verified(&session, crate::Harness::Zcode, &out, &opts)?;
        assert!(result.path.exists(), "verified emit wrote nothing");
        // `lost` carries expected losses too (a target-supplied timestamp on a message the source
        // left undated); strict mode already refused anything unexpected.
        assert!(
            !lost.iter().any(|l| l.contains("unexpected")),
            "unexpected losses: {lost:?}"
        );

        let adapter = crate::harness::zcode::Zcode::with_db(result.path.clone());
        let back = adapter.parse(
            adapter
                .discover()?
                .refs
                .iter()
                .find(|r| r.id == result.new_id)
                .expect("verified session is discoverable"),
        )?;
        assert!(back.messages.iter().any(|m| m
            .content
            .iter()
            .any(|b| matches!(b, Block::ToolUse { name, .. } if name == "Bash"))));
        Ok(())
    }

    /// Emit into a scratch store, then read it back through the `zcode` adapter: text, title, cwd
    /// and model survive, and the rows sit in the app's own tables.
    #[test]
    fn round_trip_through_the_zcode_reader() -> Result<()> {
        let world = crate::test_world("zcode-round-trip");
        let out = world.base.join("out");
        let session = sample();
        let result = emit(&session, &out, &EmitOptions::default())?;
        let adapter = crate::harness::zcode::Zcode::with_db(result.path.clone());
        let refs = adapter.discover()?.refs;
        let r = refs
            .iter()
            .find(|r| r.id == result.new_id)
            .expect("emitted session is discoverable");
        assert_eq!(r.harness, crate::Harness::Zcode);
        let back = adapter.parse(r)?;
        assert_eq!(back.title.as_deref(), Some("round trip"));
        assert_eq!(back.cwd.as_deref(), Some(Path::new("/tmp/work")));
        assert_eq!(back.model.as_deref(), Some("claude-opus-5-5"));
        let text: Vec<String> = back
            .messages
            .iter()
            .flat_map(|m| &m.content)
            .filter_map(|b| match b {
                Block::Text { text, .. } => Some(text.to_string()),
                _ => None,
            })
            .collect();
        assert!(text.iter().any(|t| t == "hello there"), "{text:?}");
        assert!(text.iter().any(|t| t == "hi back"), "{text:?}");
        Ok(())
    }
}
