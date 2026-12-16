import fs from "node:fs";
import os from "node:os";
import path from "node:path";

/** 九槽位（画质尾缀单独追加，不参与随机） */
export type Slot =
  | "subject"
  | "action"
  | "clothing"
  | "setting"
  | "lighting"
  | "emotion"
  | "camera"
  | "body"
  | "style";

export const ORDER: Slot[] = ["subject", "action", "clothing", "setting", "lighting", "emotion", "camera", "body"];

export interface Theme {
  id: string;
  name: string;
  family: string;
  status: "active" | "excluded" | string;
  tierMin: number;
  tierMax: number;
  tierDefault: number;
  slots: Partial<Record<Slot, string[]>>;
  template?: string;
}

export interface Fragment {
  id: string;
  label?: string;
  slot: Slot;
  covers?: Slot[];
  text: string;
  tags?: string[];
  source?: string;
}

export interface TierRule {
  id: number;
  name: string;
  hints: string[];
}

export interface Rules {
  subject: { lock: string; lockRef?: string; features: string[]; ref_face_only?: string };
  style: { slot: string; tail: string; channel?: string };
  tiers: TierRule[];
  fallback: Partial<Record<Slot, string>>;
  explicitBody?: string;
  motion?: string[];
  notes?: Record<string, string>;
}

export interface PoolEntry {
  text: string;
  lang?: "zh" | "en";
  tier?: number;
  /** 只对这些题材生效；不写就是全库候选 */
  themes?: string[];
  source?: string;
}

export interface Corpus {
  dir: string;
  rules: Rules;
  themes: Theme[];
  fragments: Fragment[];
  pools: Partial<Record<Slot, PoolEntry[]>>;
}

export interface PickOptions {
  theme?: string;
  family?: string;
  tier?: number;
}

export interface SlotPick {
  slot: Slot;
  text: string;
  lang: "zh" | "en";
  source: string;
  /** 这条片段已经覆盖了哪些槽位（避免再补一遍） */
  covers?: Slot[];
}

export interface Sample {
  theme: Theme;
  tier: number;
  tierName: string;
  prompt: string;
  picks: SlotPick[];
}

export type Rng = () => number;

export function makeRng(seed: number): Rng {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function resolveCorpusDir(flag?: string): string {
  const raw = flag ?? process.env.INSTAFY_CORPUS ?? "data/corpus";
  const expanded = raw === "~" ? os.homedir() : raw.startsWith("~/") ? path.join(os.homedir(), raw.slice(2)) : raw;
  return path.resolve(expanded);
}

function readJsonl<T>(file: string): T[] {
  const text = fs.readFileSync(file, "utf8");
  const rows: T[] = [];
  text.split("\n").forEach((line, index) => {
    if (!line.trim()) return;
    try {
      rows.push(JSON.parse(line) as T);
    } catch (err) {
      throw new Error(`${file} 第 ${index + 1} 行不是合法 JSON: ${(err as Error).message}`);
    }
  });
  return rows;
}

export function loadCorpus(dir = resolveCorpusDir()): Corpus {
  if (!fs.existsSync(dir)) {
    throw new Error(
      `语料目录不存在: ${dir}\n` +
        `先在 aigc 仓库执行 python3 skills/instafy-images/scripts/build_corpus.py，或用 --corpus 指定目录`,
    );
  }
  const rulesFile = path.join(dir, "rules.json");
  const themesFile = path.join(dir, "themes.jsonl");
  const fragmentsFile = path.join(dir, "fragments.jsonl");
  for (const file of [rulesFile, themesFile, fragmentsFile]) {
    if (!fs.existsSync(file)) throw new Error(`语料目录缺少 ${path.basename(file)}: ${file}`);
  }
  const rules = JSON.parse(fs.readFileSync(rulesFile, "utf8")) as Rules;
  const themes = readJsonl<Theme>(themesFile);
  const fragments = readJsonl<Fragment>(fragmentsFile);
  const pools: Partial<Record<Slot, PoolEntry[]>> = {};
  for (const slot of ORDER) {
    if (slot === "style") continue;
    const file = path.join(dir, "pool", `${slot}.jsonl`);
    if (fs.existsSync(file)) pools[slot] = readJsonl<PoolEntry>(file);
  }
  return { dir, rules, themes, fragments, pools };
}

export function pickTheme(corpus: Corpus, opts: PickOptions, rng: Rng): Theme {
  let pool = corpus.themes;
  if (opts.theme) {
    const want = opts.theme.toLowerCase();
    pool = pool.filter((theme) => theme.id.toLowerCase() === want || theme.name.toLowerCase() === want);
    if (pool.length === 0) throw new Error(`语料里没有题材 "${opts.theme}"（用 instafy prompt --list --family <家族> 列题材）`);
  } else {
    pool = pool.filter((theme) => theme.status === "active");
  }
  if (opts.family) {
    pool = pool.filter((theme) => theme.family === opts.family);
    if (pool.length === 0) throw new Error(`语料里没有家族 "${opts.family}"`);
  }
  if (pool.length === 0) throw new Error("这个筛选条件下没有可抽的题材");
  return pool[Math.floor(rng() * pool.length)];
}

export function tierName(corpus: Corpus, tier: number): string {
  return corpus.rules.tiers.find((item) => item.id === tier)?.name ?? String(tier);
}

function hintMatches(text: string, hint: string): boolean {
  if (!/[a-z]/i.test(hint)) return text.includes(hint);
  return new RegExp(`\\b${hint.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "i").test(text);
}

function tierOf(corpus: Corpus, text: string): number {
  let level = 0;
  for (const tier of corpus.rules.tiers) {
    if (tier.hints.some((hint) => hintMatches(text, hint))) level = Math.max(level, tier.id);
  }
  return level;
}

/** 动作允许 ±1 档，其余槽位不越档 */
function withinTier(corpus: Corpus, slot: Slot, text: string, tier: number): boolean {
  const limit = slot === "action" ? tier + 1 : tier;
  return tierOf(corpus, text) <= limit;
}

function looksChinese(text: string): boolean {
  return /[\u4e00-\u9fff]/.test(text);
}

function poolText(entry: PoolEntry): { text: string; lang: "zh" | "en" } {
  return { text: entry.text, lang: entry.lang ?? (looksChinese(entry.text) ? "zh" : "en") };
}

function sampleTokens(pool: string[], count: number, rng: Rng): string[] {
  const copy = [...pool];
  const picked: string[] = [];
  while (picked.length < count && copy.length > 0) {
    picked.push(copy.splice(Math.floor(rng() * copy.length), 1)[0]);
  }
  return picked;
}

const ACCESSORY_LABELS = new Set(["首饰", "配饰", "手部"]);

const TOKEN_COUNT: Partial<Record<Slot, number>> = {
  subject: 2,
  action: 3,
  clothing: 3,
  setting: 3,
  lighting: 2,
  emotion: 2,
  camera: 2,
  body: 2,
};

const LABELS: Partial<Record<Slot, string>> = {
  action: "动作：",
  clothing: "着装：",
  setting: "场景：",
  lighting: "光线：",
  emotion: "表情：",
  camera: "机位：",
  body: "身体焦点：",
};

function pickSlot(
  corpus: Corpus,
  theme: Theme,
  slot: Slot,
  tier: number,
  rng: Rng,
): SlotPick | undefined {
  const pools = corpus.pools[slot] ?? [];
  const targeted = pools.filter(
    (entry) => entry.themes?.includes(theme.id) && withinTier(corpus, slot, entry.text, tier),
  );
  if (targeted.length > 0) {
    const entry = targeted[Math.floor(rng() * targeted.length)];
    const picked = poolText(entry);
    return { slot, ...picked, source: entry.source ?? `pool/${slot}` };
  }

  let tokens = (theme.slots[slot] ?? []).filter((token) => withinTier(corpus, slot, token, tier));
  // 全裸/解剖明确档：着装槽只留明确裸体词；没有就整槽跳过（衣服不穿）
  if (slot === "clothing" && tier >= 3) {
    tokens = tokens.filter((token) => tierOf(corpus, token) >= 3);
    if (tokens.length === 0) return undefined;
  }
  if (slot === "body" && tier === 4) {
    const explicit = tokens.filter((token) => tierOf(corpus, token) === 4);
    if (explicit.length > 0) tokens = explicit;
  }
  if (tokens.length > 0) {
    const limit = TOKEN_COUNT[slot] ?? 2;
    return { slot, text: sampleTokens(tokens, limit, rng).join(", "), lang: "en", source: "theme" };
  }

  const globals = pools.filter(
    (entry) => (!entry.themes || entry.themes.length === 0) && withinTier(corpus, slot, entry.text, tier),
  );
  if (globals.length > 0) {
    const entry = globals[Math.floor(rng() * globals.length)];
    const picked = poolText(entry);
    return { slot, ...picked, source: entry.source ?? `pool/${slot}` };
  }

  if (slot === "clothing" && tier >= 3) return undefined;

  const fragments = corpus.fragments.filter(
    (fragment) =>
      fragment.slot === slot &&
      !(slot === "clothing" && ACCESSORY_LABELS.has(fragment.label ?? "")) &&
      withinTier(corpus, slot, fragment.text, tier),
  );
  if (fragments.length > 0) {
    const fragment = fragments[Math.floor(rng() * fragments.length)];
    return { slot, text: fragment.text, lang: "zh", source: fragment.id, covers: fragment.covers };
  }

  const fallback = corpus.rules.fallback[slot];
  if (fallback) return { slot, text: fallback, lang: "zh", source: "fallback" };
  return undefined;
}

export function composeSample(
  corpus: Corpus,
  theme: Theme,
  tier: number,
  kind: "image" | "video",
  rng: Rng,
  refMode = false,
): Sample {
  const picks: SlotPick[] = [];
  const parts: string[] = [];

  const subject = corpus.rules.subject;
  let subjectPart = refMode && subject.lockRef ? subject.lockRef : subject.lock;
  if (!refMode && subject.features?.length) {
    subjectPart += `，${subject.features[Math.floor(rng() * subject.features.length)]}`;
  }
  const subjectTokens = (theme.slots.subject ?? []).filter((token) => withinTier(corpus, "subject", token, tier));
  if (subjectTokens.length > 0) subjectPart += `；${sampleTokens(subjectTokens, 2, rng).join(", ")}`;
  const skipName = new Set(["业余自拍/社群口吻", "合集/目录/元数据", "真人/厂牌频道"]);
  if (!skipName.has(theme.family) && theme.name.length <= 40) {
    parts.push(theme.name.replace(/_/g, " "));
  }
  parts.push(subjectPart);
  picks.push({ slot: "subject", text: subjectPart, lang: "zh", source: "lock" });

  const covered = new Set<Slot>();
  for (const slot of ORDER.slice(1)) {
    if (covered.has(slot)) continue;
    const pick = pickSlot(corpus, theme, slot, tier, rng);
    if (!pick) continue;
    picks.push(pick);
    for (const extra of pick.covers ?? []) covered.add(extra);
    parts.push(pick.lang === "zh" ? pick.text : `${LABELS[slot] ?? ""}${pick.text}`);
  }

  if (tier >= 3 && !picks.some((pick) => pick.slot === "clothing")) parts.push("全裸，无衣物");
  if (
    tier === 4 &&
    corpus.rules.explicitBody &&
    !picks.some((pick) => pick.slot === "body" && tierOf(corpus, pick.text) === 4)
  ) {
    parts.push(`身体焦点：${corpus.rules.explicitBody}`);
  }
  parts.push(`风格：${corpus.rules.style.slot}`);
  parts.push(corpus.rules.style.tail);

  if (kind === "video" && corpus.rules.motion?.length) {
    parts.unshift(corpus.rules.motion[Math.floor(rng() * corpus.rules.motion.length)]);
  }

  const prompt = parts.join("。").replace(/。+/g, "。");
  return { theme, tier, tierName: tierName(corpus, tier), prompt, picks };
}

export function pickTier(corpus: Corpus, theme: Theme, fixed: number | undefined, rng: Rng): number {
  if (fixed) return Math.max(1, Math.min(4, fixed));
  const lo = Math.max(1, theme.tierMin ?? 1);
  const hi = Math.min(4, theme.tierMax ?? lo);
  return lo + Math.floor(rng() * (hi - lo + 1));
}

export function slotSummary(sample: Sample): string {
  return sample.picks
    .filter((pick) => pick.slot !== "subject")
    .map((pick) => `${pick.slot}=${pick.source}`)
    .join(" / ");
}
