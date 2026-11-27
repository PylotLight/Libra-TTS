// G3: Japanese readings without Python.
// @yomiscript/ja-accent runs jpreprocess + NAIST-JDIC as WASM and returns NJD rows
// in the same CSV layout as pyopenjtalk.run_frontend. We only need fields 0/8/9,
// which is exactly what upstream frontend.py's _kana_run consumes.

import { DICT_URL, loadFrontend } from '@yomiscript/ja-accent';

let pending = null;

export function loadKanaFn() {
  if (!pending) {
    pending = loadFrontend(async (name) => {
      const res = await fetch(`${DICT_URL}${name}`);
      if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
      return new Uint8Array(await res.arrayBuffer());
    }).then((analyzer) => (text) => analyzer.analyze(text).njd.map((line) => {
      const f = line.split(',');
      return { string: f[0], read: f[8], pron: f[9] };
    })).catch((err) => {
      pending = null; // allow retry
      throw err;
    });
  }
  return pending;
}
