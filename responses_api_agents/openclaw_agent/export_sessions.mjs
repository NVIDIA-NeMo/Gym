// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Export the isolated CLI's SQLite history through the installed OpenClaw SDK.
// Gym reads the same event stream for completed runs and after a stopped worker.
//
// Usage: node export_sessions.mjs <openclaw launcher> <state dir> <new destination dir> [--index | session id...]
// Writes <destination>/<agent>/sessions/<session id>.jsonl and a sessions.json index (sessionId, sessionFile,
// spawnedBy, parentSessionKey) for every agent's sessions, or only for the given session ids, in the order given.
// With --index it writes the index of every session and reads no transcript, so the caller can choose which to
// export. The destination must not exist. A session with an unusable id is skipped with a warning. A transcript
// that cannot be read is left out of the index and the others are still exported; that or any other SDK or
// filesystem error exits non-zero. Transcripts written before the deadline below stay in the destination.
import { lstat, mkdir, readdir, realpath, rename, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import path from "node:path";
import { pathToFileURL } from "node:url";

// Stop before the caller's 30 s deadline: a sandbox exec that times out may not stop this process.
setTimeout(() => {
  process.stderr.write("OpenClaw session export timed out\n");
  process.exit(124);
}, 25_000).unref();

const [launcher, stateDir, destination, ...selection] = process.argv.slice(2);
const indexOnly = selection[0] === "--index";
const selectedIds = indexOnly ? [] : selection;
const resolve = createRequire(await realpath(launcher)).resolve;
const sdk = (name) => import(pathToFileURL(resolve(`openclaw/plugin-sdk/${name}`)).href);
const { listSessionEntriesAsync } = await sdk("session-store-runtime");
const { readSessionTranscriptEvents } = await sdk("session-transcript-runtime");
const agentsDir = path.join(await realpath(stateDir), "agents");
await mkdir(destination, { mode: 0o700 });
for (const agent of await readdir(agentsDir, { withFileTypes: true })) {
  if (!agent.isDirectory()) continue;
  const agentDir = path.join(agentsDir, agent.name);
  const database = path.join(agentDir, "agent", "openclaw-agent.sqlite");
  if (!(await lstat(database).catch(() => null))?.isFile() || (await realpath(database)) !== database) continue;

  const scope = { agentId: agent.name, storePath: path.join(agentDir, "sessions", "sessions.json") };
  const sessionsDir = path.join(destination, agent.name, "sessions");
  await mkdir(sessionsDir, { recursive: true });
  const index = Object.create(null);
  let entries = await listSessionEntriesAsync(scope);
  if (selectedIds.length) {
    const order = (item) => selectedIds.indexOf(item.entry.sessionId);
    entries = entries.filter((item) => order(item) >= 0).sort((a, b) => order(a) - order(b));
  }
  for (const { sessionKey, entry } of entries) {
    const id = entry.sessionId;
    // The id names the exported file, so it must not reach outside the destination.
    if (typeof id !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(id)) {
      process.stderr.write(`Skipped an OpenClaw session with an unusable id in agent ${agent.name}\n`);
      continue;
    }
    const filename = id + ".jsonl";
    if (!indexOnly) {
      try {
        const events = await readSessionTranscriptEvents({ ...scope, sessionKey, sessionId: id });
        // Renamed into place, so a transcript the deadline interrupts is never read as a complete one.
        const partial = path.join(sessionsDir, filename + ".partial");
        await writeFile(partial, events.map((event) => JSON.stringify(event)).join("\n"));
        await rename(partial, path.join(sessionsDir, filename));
      } catch (error) {
        process.stderr.write(`Could not export OpenClaw session ${id}: ${error?.message ?? error}\n`);
        process.exitCode = 1;
        continue;
      }
    }
    index[sessionKey] = {
      sessionId: id,
      sessionFile: filename,
      spawnedBy: entry.spawnedBy,
      parentSessionKey: entry.parentSessionKey,
    };
  }
  await writeFile(path.join(sessionsDir, "sessions.json"), JSON.stringify(index));
}
