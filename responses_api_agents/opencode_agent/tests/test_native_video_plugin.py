# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for the OpenCode plugin")
def test_plugin_restores_typed_media_after_persistence_and_leaves_images_and_grpo_controls_unchanged():
    plugin = Path(__file__).parents[1] / "native_video.mjs"
    script = (
        f"import {{NativeVideoBridge}} from {plugin.as_uri()!r};\n"
        + r"""
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
const raw=Buffer.from('000000186674797069736f6d0000020069736f6d69736f32','hex');
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const resource=bytes=>({type:'resource',resource:{uri:'urn:nemo-gym:video:'+hash(bytes),mimeType:'video/mp4',blob:bytes.toString('base64')}});
const clip=resource(raw), image={type:'image',mimeType:'image/png',data:'cG5n'};
const hooks=NativeVideoBridge();
const reply={content:[{type:'text',text:'source_start_time_s=18'},clip,image,resource(Buffer.concat([raw,Buffer.from('two')]))]};
await hooks['tool.execute.after']({},reply);
assert.equal(reply.content.length,1);
assert.match(reply.content[0].text,/^NEMO_GYM_NATIVE_VIDEO_V1:/);
const persisted=JSON.parse(JSON.stringify(reply.metadata));
const reloaded=NativeVideoBridge();
await reloaded['experimental.chat.messages.transform']({}, {messages:[{parts:[{type:'tool',state:{metadata:persisted}}]}]});
let sent;
const config={provider:{nemo_gym:{npm:'@ai-sdk/openai-compatible',options:{fetch:async (url,init)=>{sent=JSON.parse(init.body);return 'response';}}}}};
await reloaded.config(config);
const body={messages:[{role:'tool',tool_call_id:'observe',content:reply.content[0].text}],temperature:0.7,top_p:0.95,logprobs:true};
assert.equal(await config.provider.nemo_gym.options.fetch('http://local/v1/chat/completions',{body:JSON.stringify(body)}),'response');
assert.deepEqual(sent.messages[0].content.map(p=>p.type),['text','video_url','image_url','video_url']);
assert.deepEqual([sent.temperature,sent.top_p,sent.logprobs],[0.7,0.95,true]);
assert.equal(sent.messages[0].tool_call_id,'observe');
assert.equal(Buffer.from(sent.messages[0].content[1].video_url.url.split(',')[1],'base64').equals(raw),true);
const ordinary={content:[image]}, before=JSON.stringify(ordinary);
await hooks['tool.execute.after']({},ordinary);assert.equal(JSON.stringify(ordinary),before);
const failed={isError:true,content:[clip]}, old=JSON.stringify(failed);
await hooks['tool.execute.after']({},failed);assert.equal(JSON.stringify(failed),old);
for(const invalid of [resource(Buffer.from('not mp4')),{...clip,resource:{...clip.resource,blob:'%%%'}},{...clip,resource:{...clip.resource,uri:'urn:nemo-gym:video:'+'0'.repeat(64)}}]){
  await assert.rejects(hooks['tool.execute.after']({}, {content:[invalid]}));
}
const corrupt=JSON.parse(JSON.stringify(persisted));corrupt['nemo_gym.native_video.v1'].content[1].video_url.url='file:///mutable.mp4';
await assert.rejects(NativeVideoBridge()['experimental.chat.messages.transform']({}, {messages:[{parts:[{type:'tool',state:{metadata:corrupt}}]}]}));
const missing={messages:[{role:'tool',content:'NEMO_GYM_NATIVE_VIDEO_V1:'+'0'.repeat(64)}]};
await assert.rejects(config.provider.nemo_gym.options.fetch('http://local',{body:JSON.stringify(missing)}));
process.env.NEMO_GYM_OPENCODE_VIDEO_MAX_BYTES='16';
await assert.rejects(NativeVideoBridge()['tool.execute.after']({}, {content:[clip]}));
"""
    )
    subprocess.run([shutil.which("node"), "--input-type=module"], input=script, text=True, check=True, timeout=20)
