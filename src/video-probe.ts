import fs from "node:fs/promises";

export interface VideoMeta {
  width: number;
  height: number;
  /** 时长（秒） */
  duration: number;
  /** 平均帧率 */
  fps: number;
  /** 总帧数 */
  frameCount: number;
}

const MAX_METADATA_BOX_BYTES = 64 * 1024 * 1024;
const ISO_BMFF_SIGNATURES = new Set(["ftyp", "moov", "mdat", "free", "skip", "wide", "pnot"]);

interface BoxHeader {
  type: string;
  headerSize: number;
  totalSize: number;
}

function readBoxHeaderFromBuffer(buf: Buffer, offset: number, end: number): BoxHeader | undefined {
  if (offset + 8 > end) return undefined;
  const size32 = buf.readUInt32BE(offset);
  const type = buf.toString("ascii", offset + 4, offset + 8);
  if (size32 === 1) {
    if (offset + 16 > end) return undefined;
    const size64 = Number(buf.readBigUInt64BE(offset + 8));
    if (!Number.isFinite(size64) || size64 < 16) return undefined;
    return { type, headerSize: 16, totalSize: Math.min(size64, end - offset) };
  }
  if (size32 === 0) {
    return { type, headerSize: 8, totalSize: end - offset };
  }
  if (size32 < 8) return undefined;
  return { type, headerSize: 8, totalSize: Math.min(size32, end - offset) };
}

function findChildBoxes(buf: Buffer, start: number, end: number, targetType?: string): Array<{ type: string; start: number; end: number }> {
  const result: Array<{ type: string; start: number; end: number }> = [];
  let offset = start;
  while (offset + 8 <= end) {
    const header = readBoxHeaderFromBuffer(buf, offset, end);
    if (!header || header.totalSize < header.headerSize) break;
    const boxEnd = offset + header.totalSize;
    if (!targetType || header.type === targetType) {
      result.push({ type: header.type, start: offset + header.headerSize, end: boxEnd });
    }
    offset = boxEnd;
  }
  return result;
}

function parseMvhdDuration(buf: Buffer, start: number, end: number): number {
  if (start + 20 > end) return 0;
  const version = buf[start];
  if (version === 1) {
    if (start + 32 > end) return 0;
    const timescale = buf.readUInt32BE(start + 20);
    const duration = Number(buf.readBigUInt64BE(start + 24));
    return timescale > 0 && duration > 0 ? duration / timescale : 0;
  }
  const timescale = buf.readUInt32BE(start + 12);
  const duration = buf.readUInt32BE(start + 16);
  return timescale > 0 && duration > 0 ? duration / timescale : 0;
}

function parseTkhdDimensions(buf: Buffer, start: number, end: number): { width: number; height: number } {
  if (start + 84 > end) return { width: 0, height: 0 };
  const version = buf[start];
  const matrixOffset = start + (version === 1 ? 52 : 40);
  const dimsOffset = matrixOffset + 36;
  if (dimsOffset + 8 > end) return { width: 0, height: 0 };

  let width = Math.round(buf.readUInt32BE(dimsOffset) / 65536);
  let height = Math.round(buf.readUInt32BE(dimsOffset + 4) / 65536);

  // 3x3 变换矩阵 [a, b, u, c, d, v, x, y, w]：90°/270° 旋转时交换显示宽高
  const a = buf.readInt32BE(matrixOffset);
  const b = buf.readInt32BE(matrixOffset + 4);
  const c = buf.readInt32BE(matrixOffset + 12);
  const d = buf.readInt32BE(matrixOffset + 16);
  if (a === 0 && d === 0 && (b !== 0 || c !== 0)) {
    [width, height] = [height, width];
  }
  return { width, height };
}

function parseMdhd(buf: Buffer, start: number, end: number): { timescale: number; duration: number } {
  if (start + 20 > end) return { timescale: 0, duration: 0 };
  const version = buf[start];
  if (version === 1) {
    if (start + 32 > end) return { timescale: 0, duration: 0 };
    return {
      timescale: buf.readUInt32BE(start + 20),
      duration: Number(buf.readBigUInt64BE(start + 24)),
    };
  }
  return {
    timescale: buf.readUInt32BE(start + 12),
    duration: buf.readUInt32BE(start + 16),
  };
}

function parseStts(buf: Buffer, start: number, end: number): { frameCount: number; totalDelta: number; firstDelta: number } {
  if (start + 8 > end) return { frameCount: 0, totalDelta: 0, firstDelta: 0 };
  const entryCount = buf.readUInt32BE(start + 4);
  let frameCount = 0;
  let totalDelta = 0;
  let firstDelta = 0;
  let pos = start + 8;
  for (let i = 0; i < entryCount && pos + 8 <= end; i += 1) {
    const count = buf.readUInt32BE(pos);
    const delta = buf.readUInt32BE(pos + 4);
    if (i === 0) firstDelta = delta;
    frameCount += count;
    totalDelta += count * delta;
    pos += 8;
  }
  return { frameCount, totalDelta, firstDelta };
}

function parseStszCount(buf: Buffer, start: number, end: number): number {
  if (start + 12 > end) return 0;
  return buf.readUInt32BE(start + 8);
}

function parseStsdDimensions(buf: Buffer, start: number, end: number): { width: number; height: number } {
  // FullBox(4) + entry_count(4) + SampleEntry header(8) + reserved(6) + data_ref_idx(2) + visual pre_defined/reserved(16) = 40
  if (start + 44 > end) return { width: 0, height: 0 };
  return {
    width: buf.readUInt16BE(start + 40),
    height: buf.readUInt16BE(start + 42),
  };
}

function parseMoovPayload(buf: Buffer, start: number, end: number): VideoMeta | undefined {
  const mvhd = findChildBoxes(buf, start, end, "mvhd")[0];
  const movieDuration = mvhd ? parseMvhdDuration(buf, mvhd.start, mvhd.end) : 0;

  for (const trak of findChildBoxes(buf, start, end, "trak")) {
    const mdia = findChildBoxes(buf, trak.start, trak.end, "mdia")[0];
    if (!mdia) continue;
    const hdlr = findChildBoxes(buf, mdia.start, mdia.end, "hdlr")[0];
    if (!hdlr || hdlr.start + 12 > hdlr.end) continue;
    const handlerType = buf.toString("ascii", hdlr.start + 8, hdlr.start + 12);
    if (handlerType !== "vide") continue;

    const tkhd = findChildBoxes(buf, trak.start, trak.end, "tkhd")[0];
    let { width, height } = tkhd ? parseTkhdDimensions(buf, tkhd.start, tkhd.end) : { width: 0, height: 0 };

    const mdhd = findChildBoxes(buf, mdia.start, mdia.end, "mdhd")[0];
    const { timescale, duration: mediaDurationRaw } = mdhd ? parseMdhd(buf, mdhd.start, mdhd.end) : { timescale: 0, duration: 0 };

    let frameCount = 0;
    let sttsDuration = 0;
    let firstDelta = 0;
    const minf = findChildBoxes(buf, mdia.start, mdia.end, "minf")[0];
    const stbl = minf ? findChildBoxes(buf, minf.start, minf.end, "stbl")[0] : undefined;
    if (stbl) {
      const stts = findChildBoxes(buf, stbl.start, stbl.end, "stts")[0];
      if (stts) {
        const parsed = parseStts(buf, stts.start, stts.end);
        frameCount = parsed.frameCount;
        firstDelta = parsed.firstDelta;
        if (timescale > 0 && parsed.totalDelta > 0) sttsDuration = parsed.totalDelta / timescale;
      }
      if (frameCount === 0) {
        const stsz = findChildBoxes(buf, stbl.start, stbl.end, "stsz")[0];
        if (stsz) frameCount = parseStszCount(buf, stsz.start, stsz.end);
      }
      if (width === 0 || height === 0) {
        const stsd = findChildBoxes(buf, stbl.start, stbl.end, "stsd")[0];
        if (stsd) {
          const coded = parseStsdDimensions(buf, stsd.start, stsd.end);
          if (width === 0) width = coded.width;
          if (height === 0) height = coded.height;
        }
      }
    }

    let duration =
      (timescale > 0 && mediaDurationRaw > 0 ? mediaDurationRaw / timescale : 0) ||
      sttsDuration ||
      movieDuration;

    let fps = 0;
    if (frameCount > 0 && duration > 0) {
      fps = frameCount / duration;
    } else if (timescale > 0 && firstDelta > 0) {
      fps = timescale / firstDelta;
      if (duration <= 0 && frameCount > 0) duration = frameCount / fps;
    }

    if (fps <= 0 || !Number.isFinite(fps)) fps = 24;
    if (frameCount <= 0 && duration > 0) frameCount = Math.max(1, Math.round(duration * fps));
    if (duration <= 0 && frameCount > 0) duration = frameCount / fps;

    if (width > 0 && height > 0 && frameCount > 0) {
      return {
        width,
        height,
        duration,
        fps,
        frameCount,
      };
    }
  }
  return undefined;
}

function isIsoBmff(buf: Buffer): boolean {
  if (buf.length < 8) return false;
  return ISO_BMFF_SIGNATURES.has(buf.toString("ascii", 4, 8));
}

function parseMp4Buffer(buf: Buffer): VideoMeta | undefined {
  for (const box of findChildBoxes(buf, 0, buf.length, "moov")) {
    const meta = parseMoovPayload(buf, box.start, box.end);
    if (meta) return meta;
  }
  return undefined;
}

// --- EBML / WebM / MKV 解析 ---

function isEbml(buf: Buffer): boolean {
  return buf.length >= 4 && buf[0] === 0x1a && buf[1] === 0x45 && buf[2] === 0xdf && buf[3] === 0xa3;
}

function readEbmlId(buf: Buffer, offset: number, end: number): { id: number; length: number } | undefined {
  if (offset >= end) return undefined;
  const first = buf[offset];
  if (first === 0) return undefined;
  let length = 1;
  let mask = 0x80;
  while (length <= 4 && (first & mask) === 0) {
    mask >>= 1;
    length += 1;
  }
  if (length > 4 || offset + length > end) return undefined;
  let id = 0;
  for (let i = 0; i < length; i += 1) {
    id = id * 256 + buf[offset + i];
  }
  return { id, length };
}

function readEbmlSize(buf: Buffer, offset: number, end: number): { size: number; length: number; unknown: boolean } | undefined {
  if (offset >= end) return undefined;
  const first = buf[offset];
  if (first === 0) return undefined;
  let length = 1;
  let mask = 0x80;
  while (length <= 8 && (first & mask) === 0) {
    mask >>= 1;
    length += 1;
  }
  if (length > 8 || offset + length > end) return undefined;
  const firstVal = first & (mask - 1);
  let allOnes = firstVal === mask - 1;
  let size = firstVal;
  for (let i = 1; i < length; i += 1) {
    const byte = buf[offset + i];
    if (byte !== 0xff) allOnes = false;
    size = size * 256 + byte;
  }
  return { size, length, unknown: allOnes };
}

function readEbmlUint(buf: Buffer, start: number, len: number): number {
  let value = 0;
  for (let i = 0; i < len; i += 1) value = value * 256 + buf[start + i];
  return value;
}

function readEbmlFloat(buf: Buffer, start: number, len: number): number {
  if (len === 4) return buf.readFloatBE(start);
  if (len === 8) return buf.readDoubleBE(start);
  return 0;
}

interface EbmlInfo {
  timestampScale: number;
  durationTicks: number;
}

interface EbmlVideoTrack {
  width: number;
  height: number;
  defaultDurationNs: number;
}

function parseEbmlInfo(buf: Buffer, start: number, end: number): EbmlInfo {
  let timestampScale = 1_000_000;
  let durationTicks = 0;
  let pos = start;
  while (pos < end) {
    const id = readEbmlId(buf, pos, end);
    if (!id) break;
    pos += id.length;
    const sz = readEbmlSize(buf, pos, end);
    if (!sz || sz.unknown) break;
    pos += sz.length;
    const dataEnd = Math.min(end, pos + sz.size);
    if (id.id === 0x2ad7b1) timestampScale = readEbmlUint(buf, pos, dataEnd - pos);
    else if (id.id === 0x4489) durationTicks = readEbmlFloat(buf, pos, dataEnd - pos);
    pos = dataEnd;
  }
  return { timestampScale, durationTicks };
}

function parseEbmlVideoElement(buf: Buffer, start: number, end: number): { width: number; height: number } {
  let width = 0;
  let height = 0;
  let pos = start;
  while (pos < end) {
    const id = readEbmlId(buf, pos, end);
    if (!id) break;
    pos += id.length;
    const sz = readEbmlSize(buf, pos, end);
    if (!sz || sz.unknown) break;
    pos += sz.length;
    const dataEnd = Math.min(end, pos + sz.size);
    if (id.id === 0xb0) width = readEbmlUint(buf, pos, dataEnd - pos);
    else if (id.id === 0xba) height = readEbmlUint(buf, pos, dataEnd - pos);
    pos = dataEnd;
  }
  return { width, height };
}

function parseEbmlTracks(buf: Buffer, start: number, end: number): EbmlVideoTrack | undefined {
  let pos = start;
  while (pos < end) {
    const id = readEbmlId(buf, pos, end);
    if (!id) break;
    pos += id.length;
    const sz = readEbmlSize(buf, pos, end);
    if (!sz || sz.unknown) break;
    pos += sz.length;
    const entryEnd = Math.min(end, pos + sz.size);

    if (id.id === 0xae) {
      let trackType = 0;
      let defaultDurationNs = 0;
      let width = 0;
      let height = 0;
      let p = pos;
      while (p < entryEnd) {
        const cid = readEbmlId(buf, p, entryEnd);
        if (!cid) break;
        p += cid.length;
        const csz = readEbmlSize(buf, p, entryEnd);
        if (!csz || csz.unknown) break;
        p += csz.length;
        const cEnd = Math.min(entryEnd, p + csz.size);
        if (cid.id === 0x83) trackType = readEbmlUint(buf, p, cEnd - p);
        else if (cid.id === 0x23e383) defaultDurationNs = readEbmlUint(buf, p, cEnd - p);
        else if (cid.id === 0xe0) {
          const dims = parseEbmlVideoElement(buf, p, cEnd);
          width = dims.width;
          height = dims.height;
        }
        p = cEnd;
      }
      if (trackType === 1 && width > 0 && height > 0) {
        return { width, height, defaultDurationNs };
      }
    }
    pos = entryEnd;
  }
  return undefined;
}

function buildEbmlMeta(info: EbmlInfo | undefined, track: EbmlVideoTrack | undefined): VideoMeta | undefined {
  if (!track || track.width <= 0 || track.height <= 0) return undefined;
  const duration = info && info.durationTicks > 0 ? (info.durationTicks * info.timestampScale) / 1e9 : 0;
  const fps = track.defaultDurationNs > 0 ? 1e9 / track.defaultDurationNs : 24;
  const frameCount = duration > 0 ? Math.max(1, Math.round(duration * fps)) : 0;
  if (frameCount <= 0) return undefined;
  return { width: track.width, height: track.height, duration, fps, frameCount };
}

function parseEbmlBuffer(buf: Buffer): VideoMeta | undefined {
  let pos = 0;
  let info: EbmlInfo | undefined;
  let track: EbmlVideoTrack | undefined;

  while (pos < buf.length) {
    const id = readEbmlId(buf, pos, buf.length);
    if (!id) break;
    pos += id.length;
    const sz = readEbmlSize(buf, pos, buf.length);
    if (!sz) break;
    pos += sz.length;
    const elemEnd = sz.unknown ? buf.length : Math.min(buf.length, pos + sz.size);

    if (id.id === 0x18538067) {
      // Segment：遍历直接子节点，跳过 Cluster（视频帧数据）
      let p = pos;
      while (p < elemEnd) {
        const cid = readEbmlId(buf, p, elemEnd);
        if (!cid) break;
        p += cid.length;
        const csz = readEbmlSize(buf, p, elemEnd);
        if (!csz) break;
        p += csz.length;
        if (csz.unknown) break;
        const cEnd = Math.min(elemEnd, p + csz.size);
        if (cid.id === 0x1549a966) info = parseEbmlInfo(buf, p, cEnd);
        else if (cid.id === 0x1654ae6b) track = parseEbmlTracks(buf, p, cEnd);
        if (info && track) return buildEbmlMeta(info, track);
        p = cEnd;
      }
      break;
    }
    pos = elemEnd;
  }
  return buildEbmlMeta(info, track);
}

/** 从内存缓冲区解析常见视频容器（MP4 / MOV / M4V / WebM / MKV）的元数据。 */
export function probeVideoBuffer(buf: Buffer): VideoMeta | undefined {
  if (isIsoBmff(buf)) return parseMp4Buffer(buf);
  if (isEbml(buf)) return parseEbmlBuffer(buf);
  return undefined;
}

async function readChunk(handle: fs.FileHandle, offset: number, length: number): Promise<Buffer> {
  const buf = Buffer.alloc(length);
  const { bytesRead } = await handle.read(buf, 0, length, offset);
  return buf.subarray(0, bytesRead);
}

async function probeMp4Handle(handle: fs.FileHandle, fileSize: number): Promise<VideoMeta | undefined> {
  let offset = 0;
  while (offset + 8 <= fileSize) {
    const head = await readChunk(handle, offset, Math.min(16, fileSize - offset));
    const header = readBoxHeaderFromBuffer(head, 0, head.length);
    if (!header) break;

    let totalSize = header.totalSize;
    // size32 === 0 表示直到文件末尾
    if (head.readUInt32BE(0) === 0) totalSize = fileSize - offset;
    else if (head.readUInt32BE(0) === 1 && head.length >= 16) totalSize = Number(head.readBigUInt64BE(8));
    else totalSize = head.readUInt32BE(0);
    if (!Number.isFinite(totalSize) || totalSize < header.headerSize) break;

    if (header.type === "moov") {
      const payloadSize = Math.min(totalSize - header.headerSize, fileSize - offset - header.headerSize);
      if (payloadSize <= 0 || payloadSize > MAX_METADATA_BOX_BYTES) return undefined;
      const moov = await readChunk(handle, offset + header.headerSize, payloadSize);
      return parseMoovPayload(moov, 0, moov.length);
    }
    offset += totalSize;
  }
  return undefined;
}

async function probeEbmlHandle(handle: fs.FileHandle, fileSize: number): Promise<VideoMeta | undefined> {
  let offset = 0;
  let info: EbmlInfo | undefined;
  let track: EbmlVideoTrack | undefined;

  while (offset < fileSize) {
    const head = await readChunk(handle, offset, Math.min(16, fileSize - offset));
    const id = readEbmlId(head, 0, head.length);
    if (!id) break;
    const sz = readEbmlSize(head, id.length, head.length);
    if (!sz) break;
    const payloadStart = offset + id.length + sz.length;
    const elemEnd = sz.unknown ? fileSize : Math.min(fileSize, payloadStart + sz.size);

    if (id.id === 0x18538067) {
      let p = payloadStart;
      while (p < elemEnd) {
        const chead = await readChunk(handle, p, Math.min(16, elemEnd - p));
        const cid = readEbmlId(chead, 0, chead.length);
        if (!cid) break;
        const csz = readEbmlSize(chead, cid.length, chead.length);
        if (!csz || csz.unknown) break;
        const cStart = p + cid.length + csz.length;
        const cEnd = Math.min(elemEnd, cStart + csz.size);

        if (cid.id === 0x1549a966 && csz.size <= MAX_METADATA_BOX_BYTES) {
          const data = await readChunk(handle, cStart, cEnd - cStart);
          info = parseEbmlInfo(data, 0, data.length);
        } else if (cid.id === 0x1654ae6b && csz.size <= MAX_METADATA_BOX_BYTES) {
          const data = await readChunk(handle, cStart, cEnd - cStart);
          track = parseEbmlTracks(data, 0, data.length);
        }
        if (info && track) return buildEbmlMeta(info, track);
        p = cEnd;
      }
      break;
    }
    offset = elemEnd;
  }
  return buildEbmlMeta(info, track);
}

/**
 * 纯 Node.js 本地解析常见视频文件（MP4 / MOV / M4V / WebM / MKV）的宽高、时长、帧率与总帧数，
 * 不依赖 ffprobe 或 ComfyUI 插件接口，且只按容器头跳转读取，不把整个视频读入内存。
 */
export async function probeVideoFile(filePath: string): Promise<VideoMeta> {
  const handle = await fs.open(filePath, "r");
  try {
    const stat = await handle.stat();
    if (stat.size < 12) throw new Error(`视频文件过小，无法解析元数据: ${filePath}`);
    const head = await readChunk(handle, 0, Math.min(16, stat.size));

    let meta: VideoMeta | undefined;
    if (isIsoBmff(head)) meta = await probeMp4Handle(handle, stat.size);
    else if (isEbml(head)) meta = await probeEbmlHandle(handle, stat.size);
    else {
      throw new Error(`暂不支持解析该视频容器（仅支持 MP4 / MOV / M4V / WebM / MKV）: ${filePath}`);
    }

    if (!meta) {
      throw new Error(`无法从视频文件中解析出宽高/帧率/帧数元数据: ${filePath}`);
    }
    return meta;
  } finally {
    await handle.close();
  }
}
