// Exercise the actual WebAssembly artifact in isolation, including error paths.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

const bytes = await readFile(new URL('../../docs/monarch.wasm', import.meta.url));
const {module, instance} = await WebAssembly.instantiate(bytes, {});
assert.deepEqual(WebAssembly.Module.imports(module), []);
const core = instance.exports;
assert.equal(core.monarch_abi(), 1);

const a = core.mail_open(), b = core.mail_open();
assert.notEqual(a, b);
const before = core.mail_drops();
for (let i=1; i<=80; i++) assert.equal(core.mail_sequence(a), i);
assert.equal(core.mail_sequence(b), 1);
for (let i=80; i>=2; i--) {
  assert.equal(core.mail_admit(a, i, i), 0);
  assert.equal(core.mail_admit(a, i, i+100), 0);
}
assert.equal(core.mail_claim(a), 0);
assert.equal(core.mail_buffered(a), 79);
assert.equal(core.mail_admit(b, 1, 43), 1);
assert.equal(core.mail_claim(b), 43);
assert.equal(core.mail_complete(b, 43), 1);
assert.equal(core.mail_admit(a, 1, 1), 80);
for (let i=1; i<=80; i++) {
  assert.equal(core.mail_claim(a), i);
  assert.equal(core.mail_claim(a), 0);
  assert.equal(core.mail_complete(a, i+1), -1);
  assert.equal(core.mail_complete(a, i), 1);
}
assert.equal(core.mail_drops()-before, 79);
assert.equal(core.mail_buffered(a), 0);
assert.equal(core.mail_close(a), 1);
assert.equal(core.mail_close(b), 1);
assert.equal(core.mail_claim(a), -1);

for (let rows=1; rows<=10; rows++) {
  for (let cols=1; cols<=12; cols++) {
    assert.equal(core.mesh_reset(1), 0);
    core.mesh_axis(rows, 2*cols, 0);
    core.mesh_axis(cols, 2, 0);
    assert.equal(core.mesh_build(), rows*cols);
    for(let n=0; n<rows*cols; n++) {
      const rank=core.mesh_get(n);
      assert.equal(rank, 2*n+1);
      assert.equal(core.mesh_index(rank), n);
      assert.equal(core.mesh_coordinates(rank), 2);
      assert.equal(core.mesh_coord(0), Math.floor(n/cols));
      assert.equal(core.mesh_coord(1), n%cols);
    }
    for (const policy of [0,1,2]) {
      assert.equal(core.cast_plan(rows,cols,policy,3), rows*cols);
      assert.equal(core.cast_parent(0),-1);
      for (let k=1; k<rows*cols; k++) {
        const parent=core.cast_parent(k);
        assert.ok(parent>=0 && parent<k);
      }
    }
  }
}
assert.equal(core.cast_plan(1,4097,1,0), -2);
assert.equal(core.cast_parent(0), -2);

const link = Array.from({length:13}, (_,i)=>core.wire_link_byte(1,0x01020304,0x05060708,9,i));
assert.deepEqual(link,[68,80,88,0,1,2,3,4,5,6,7,8,9]);
const frame = Array.from({length:8}, (_,i)=>core.wire_frame_byte(1,0x020304,0x05060708,i));
assert.deepEqual(frame,[1,2,3,4,5,6,7,8]);
for(let expected=0;expected<=40;expected++){
  for(let seq=0;seq<=40;seq++){
    const status = seq===expected ? 0 : seq<expected ? 1 : expected===0 ? 2 : 3;
    assert.equal(core.wire_accept(expected,seq),status);
  }
}
for(let trace=0;trace<65536;trace++){
  const seen=new Set([0,4,8,12].map(shift=>(trace>>shift)&15));
  let high=-1;
  while(seen.has(high+1))high++;
  assert.equal(core.wire_watermark(trace,4),high);
}
// A burst larger than Tokio's cooperative poll budget must not release the
// drain marker before the missing prefix and its buffered successors.
const box=core.mail_open(), prior=core.tokio_receives(), drains=core.tokio_drains();
const pending=core.tokio_arm();
assert.equal(core.tokio_waiting(),1);
for(let i=1024;i>=1;i--)assert.equal(core.mail_admit(box,i,i),i===1?1024:0);
assert.equal(core.tokio_receives()-prior,1024);
assert.equal(core.tokio_drains()-drains,1024);
assert.equal(core.tokio_signal(pending,42),42);
assert.equal(core.tokio_signal(pending,42),-1);
assert.equal(core.tokio_waiting(),0);
for(let i=1;i<=1024;i++){
  assert.equal(core.mail_claim(box),i);
  assert.equal(core.mail_complete(box,i),1);
}
assert.equal(core.mail_close(box),1);
for (const length of [0,1,17,63,257,4096]) {
  for (let capacity=1;capacity<=32;capacity++) {
    const turns=Math.ceil((length+8)/capacity);
    assert.equal(core.duplex_transfer(capacity,length,1,0),turns);
    assert.equal(core.duplex_transfer(capacity,length,1,1),turns===1?1:-2);
    if(length>0)assert.equal(core.duplex_transfer(capacity,length,1,2),-3);
  }
}
console.log('Pass · zero imports, mailbox isolation, 120 shapes, 360 cast trees, framing, 1,681 ordered pairs and 65,536 ACK traces');
console.log('Pass · Tokio task wakeup, 1,024 reversed tickets and 544 duplex transfers');

// Each mutating call can grow Wasm memory. Copy results before reserving again.
function reservePacket(data) {
  const ptr = core.packet_reserve(data.length);
  assert.ok(ptr >= 0);
  new Uint8Array(core.memory.buffer, ptr, data.length).set(data);
}
function readPacket(ptr, tag, len) {
  assert.ok(ptr >= 0);
  assert.equal(core.packet_tag(), tag);
  assert.equal(core.packet_len(), len);
  return new Uint8Array(core.memory.buffer, ptr, len).slice();
}
const limit = 8 * 1024 * 1024;
for (const [tag, len] of [[0, 0], [255, 257], [42, limit]]) {
  const body = new Uint8Array(len);
  for (let i=0; i<len; i++) body[i] = i;
  reservePacket(body);
  const wire = readPacket(core.packet_encode(tag), tag, len + 8);
  assert.deepEqual([...wire.slice(0, 8)], [tag, 0, 0, 0, 0, len>>16, len>>8&255, len&255]);
  reservePacket(wire);
  assert.deepEqual(readPacket(core.packet_decode(), tag, len), body);
  assert.equal(core.packet_decode(), -1); // already consumed
}
assert.equal(core.packet_reserve(limit + 9), -1);
reservePacket(new Uint8Array(limit + 1));
assert.equal(core.packet_encode(0), -1);
reservePacket([]);
assert.equal(core.packet_encode(256), -1);
for (const bad of [
  [1,0,0], [1,0,0,0,0,0,0,2,7], // truncated header or body
  [1,0,0,1,0,0,0,0],             // length 2^32 must not wrap to zero
  [1,0,0,0,0,0,0,0,7], new Uint8Array(16), // trailing byte or second frame
]) {
  reservePacket(bad);
  assert.equal(core.packet_decode(), -1);
  assert.equal(core.packet_len(), -1);
  assert.equal(core.packet_tag(), -1);
}

const portLen = core.port_format(1, 2, 3, 4);
assert.equal(core.port_matches(1, 2, 3, 4, portLen), 1);
assert.equal(core.port_matches(1, 2, 4, 4, portLen), 0); // replaced worker
assert.equal(core.port_matches(1, 2, 3, 4, 129), 0);
for (const bad of [new TextEncoder().encode('<3>.<2>:4junk'), [0xff]]) {
  const ptr = core.port_buffer();
  new Uint8Array(core.memory.buffer, ptr, bad.length).set(bad);
  assert.equal(core.port_matches(1, 2, 0, 4, bad.length), 0);
}

for (const terminal of [3, 4, 5, 6]) {
  core.health_reset();
  assert.equal(core.health_status(0), 0);
  assert.equal(core.health_terminating(), 0);
  assert.equal(core.health_update(0, 1, 1), 1);
  assert.equal(core.health_update(0, 2, 3), 1);
  assert.equal(core.health_update(0, 5, 2), 0); // stale failure
  assert.equal(core.health_status(0), 2);
  assert.equal(core.health_update(1, 2, 1), 1);
  assert.equal(core.health_update(0, terminal, 4), 1);
  assert.equal(core.health_terminating(), 1);
  assert.equal(core.health_update(0, 2, 5), 0); // late running report
  assert.equal(core.health_status(0), terminal);
  assert.equal(core.health_update(1, 4, 2), 1);
  assert.equal(core.health_terminating(), 2);
}
core.health_reset();
assert.equal(core.health_status(1), 0);
console.log('Pass · Wasm packet boundaries, PortId parsing, stale addresses and worker health');
