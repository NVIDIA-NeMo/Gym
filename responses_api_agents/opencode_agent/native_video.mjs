// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// OpenCode 1's MCP/AI-SDK attachment path omits video. Preserve it as private
// tool metadata and restore actual video_url parts at the provider HTTP boundary.
import { createHash } from "node:crypto";

const KEY = "nemo_gym.native_video.v1";
const PREFIX = "NEMO_GYM_NATIVE_VIDEO_V1:";
const digest = (value) => createHash("sha256").update(value).digest("hex");
const hasVideo = (block) => block.type === "resource" &&
  String(block.resource?.mimeType ?? "").toLowerCase().startsWith("video/");

export const NativeVideoBridge = () => {
  const maxBytes = Number(process.env.NEMO_GYM_OPENCODE_VIDEO_MAX_BYTES ?? 67108864);
  if (!Number.isSafeInteger(maxBytes) || maxBytes <= 0 || maxBytes > 1073741824) {
    throw new Error("Invalid NEMO_GYM_OPENCODE_VIDEO_MAX_BYTES");
  }
  const observations = new Map();
  let cachedBytes = 0;
  function remember(observation) {
    if (observation?.version !== 1 || !Array.isArray(observation.content)) {
      throw new Error("Invalid persisted OpenCode native-video observation");
    }
    let videoBytes = 0;
    let videos = 0;
    for (const part of observation.content) {
      if (part.type === "text" && typeof part.text === "string") continue;
      if (part.type === "image_url" && /^data:image\/[^;,]+;base64,/.test(part.image_url?.url ?? "")) continue;
      if (part.type !== "video_url" || !part.video_url?.url?.startsWith("data:video/mp4;base64,")) {
        throw new Error("Persisted native-video content has an unsupported media source");
      }
      const encoded = part.video_url.url.slice("data:video/mp4;base64,".length);
      if (!/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(encoded)) {
        throw new Error("Persisted native-video content has invalid base64");
      }
      const bytes = Buffer.from(encoded, "base64");
      videoBytes += bytes.length;
      videos++;
      if (videoBytes > maxBytes || bytes.length < 12 || bytes.subarray(4, 8).toString() !== "ftyp") {
        throw new Error("Persisted native-video content exceeds its budget or is not MP4");
      }
    }
    if (!videos) throw new Error("Persisted native-video observation contains no video");
    const serialized = JSON.stringify(observation.content);
    if (serialized.length > 2 * maxBytes) throw new Error("Native-video tool content exceeds its encoded budget");
    if (digest(serialized) !== observation.id) throw new Error("Native-video observation digest mismatch");
    if (observations.has(observation.id)) return;
    // Keep the adapter bounded independently of the agent's context budget.
    if (cachedBytes + serialized.length > 16 * maxBytes) {
      throw new Error("OpenCode native-video observation cache exceeds its bounded budget");
    }
    observations.set(observation.id, observation.content);
    cachedBytes += serialized.length;
  }
  return {
    async config(config) {
      const provider = config.provider?.nemo_gym;
      if (!provider || provider.npm !== "@ai-sdk/openai-compatible") {
        throw new Error("OpenCode native video requires the Gym OpenAI-compatible provider");
      }
      const originalFetch = provider.options?.fetch ?? globalThis.fetch;
      provider.options ??= {};
      provider.options.fetch = async (input, init) => {
        if (!init?.body || typeof init.body !== "string") return originalFetch(input, init);
        const body = JSON.parse(init.body);
        for (const message of body.messages ?? []) {
          if (message.role !== "tool" || typeof message.content !== "string") continue;
          const found = message.content.match(/NEMO_GYM_NATIVE_VIDEO_V1:([a-f0-9]{64})/g) ?? [];
          if (!found.length) continue;
          if (found.length !== 1) throw new Error("Ambiguous OpenCode native-video transport marker");
          const content = observations.get(found[0].slice(PREFIX.length));
          if (!content) throw new Error("Missing persisted OpenCode native-video observation");
          message.content = content;
        }
        return originalFetch(input, { ...init, body: JSON.stringify(body) });
      };
    },
    async "tool.execute.after"(_input, output) {
      if (output.isError) return;
      if (!Array.isArray(output.content) || !output.content.some(hasVideo)) return;
      let total = 0;
      const content = output.content.map((block) => {
        if (block.type === "text") return { type: "text", text: block.text };
        if (block.type === "image") {
          return { type: "image_url", image_url: { url: `data:${block.mimeType};base64,${block.data}` } };
        }
        if (!hasVideo(block) || String(block.resource.mimeType).toLowerCase() !== "video/mp4") {
          throw new Error("OpenCode native-video tool output requires MP4 resources, images or text");
        }
        const resource = block.resource;
        if (typeof resource.blob !== "string" || resource.blob.length > 4 * Math.ceil(maxBytes / 3) ||
            !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(resource.blob)) {
          throw new Error("Invalid or oversized OpenCode MP4 base64 resource");
        }
        const bytes = Buffer.from(resource.blob, "base64");
        total += bytes.length;
        if (total > maxBytes || bytes.length < 12 || bytes.subarray(4, 8).toString() !== "ftyp") {
          throw new Error("OpenCode MP4 resource exceeds its budget or has no MP4 container");
        }
        if (resource.uri?.startsWith("urn:nemo-gym:video:") && resource.uri.split(":").at(-1) !== digest(bytes)) {
          throw new Error("OpenCode MP4 resource digest mismatch");
        }
        return { type: "video_url", video_url: { url: `data:video/mp4;base64,${resource.blob}` } };
      });
      const observation = { version: 1, id: digest(JSON.stringify(content)), content };
      remember(observation);
      output.metadata = { ...output.metadata, [KEY]: observation };
      output.content = [{ type: "text", text: PREFIX + observation.id }];
    },
    async "experimental.chat.messages.transform"(_input, output) {
      // Rehydrate after an OpenCode import/relaunch; no mutable file URL or
      // process-only media identity is needed to replay the same observation.
      for (const message of output.messages) {
        for (const part of message.parts ?? []) {
          const observation = part.type === "tool" && part.state?.metadata?.[KEY];
          if (observation) remember(observation);
        }
      }
    },
  };
};
