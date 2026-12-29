/**
 * Model v5: judol-guard.zip patterns were trained into the ML model.
 * There is no rule-based layer at inference — these verdicts come from
 * predict() (TF-IDF + Linear SVM weights) alone, including the hard
 * negatives the zip's keyword scoring used to flag as suspicious.
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import type { ModelArtifact } from "../src/lib/artifacts/schema";
import { predict } from "../src/lib/nlp/classifier";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const model = JSON.parse(
  readFileSync(join(ROOT, "public/artifacts/model.json"), "utf-8"),
) as ModelArtifact;

describe("model v5 (trained, no rule-based layer)", () => {
  it("is the v3 artifact with fancy-Unicode preprocessing", () => {
    expect(model.model_version).toBe("v5");
    expect(model.preprocessing.steps).toContain("fancy_unicode_map");
    expect(model.calibration).not.toBeNull();
  });

  it("flags the obfuscated zip spam sample via ML weights", () => {
    const p = predict(
      "Mantap videonya bang! Btw yang cari situs 𝐆𝐀𝐂𝐎𝐑 🅼🅰🆇🆆🅸🅽 d3p0 10rb langsung wd lancar, cek bio ZEUS88 anti rungkad bonus 100%!",
      model,
    );
    expect(p.cleaned).toContain("gacor");
    expect(p.cleaned).toContain("maxwin");
    expect(p.label).toBe(1);
  });

  it("hard negatives stay non-promotion", () => {
    for (const text of [
      "Info slot parkir di stasiun masih kosong ga ya?",
      "Jangan main judi online, itu merugikan dan bisa membuat kecanduan. Laporkan akun promosinya.",
      "Besok pagi kita latihan futsal di lapangan kampus, jangan lupa bawa air minum dan sepatu cadangan.",
      "ayo sholat, pahalanya gacor",
      "ayo ngaji biar pahalanya gacor",
      "rezekinya lagi gacor hari ini alhamdulillah",
      "nasgor semarang gacor",
      "Promo member baru di gym arka: bonus new member, klaim sekarang juga!",
    ]) {
      expect(predict(text, model).label, text).toBe(0);
    }
  });

  it("short brand invitation is promotion", () => {
    expect(predict("cek bio petir88 depo 10rb", model).label).toBe(1);
  });
});
