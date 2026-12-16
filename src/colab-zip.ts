/**
 * Minimal zero-dependency STORED ZIP writer & reader compatible with Python's zipfile.
 */
import fs from "node:fs";
import zlib from "node:zlib";

const LOCAL_FILE_HEADER_SIG = 0x04034b50;
const CENTRAL_DIR_HEADER_SIG = 0x02014b50;
const EOCD_SIG = 0x06054b50;
const UTF8_FLAG = 0x0800;
const UNIX_REGULAR_FILE_ATTR = 0o100644 << 16;

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

export function crc32(data: Buffer, initial = 0): number {
  if (typeof zlib.crc32 === "function") {
    return zlib.crc32(data, initial) >>> 0;
  }
  let crc = (initial ^ 0xffffffff) >>> 0;
  for (let i = 0; i < data.length; i++) {
    crc = CRC_TABLE[(crc ^ data[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

export interface ZipWriteEntry {
  name: string;
  data?: Buffer;
  filePath?: string;
}

export interface ZipReadEntry {
  name: string;
  compression: number;
  crc32: number;
  compressedSize: number;
  uncompressedSize: number;
  externalAttr: number;
  localHeaderOffset: number;
  isDir: boolean;
  isSymlink: boolean;
}

export function writeStoredZip(outputPath: string, entries: ZipWriteEntry[]): void {
  const fd = fs.openSync(outputPath, "wx");
  let offset = 0;
  const centralRecords: Buffer[] = [];
  let succeeded = false;

  try {
    for (const entry of entries) {
      const nameBuf = Buffer.from(entry.name, "utf8");
      const data = entry.data ?? (entry.filePath ? fs.readFileSync(entry.filePath) : Buffer.alloc(0));
      const size = data.length;
      if (size > 0xffffffff || offset > 0xffffffff) {
        throw new Error("ZIP entry exceeds ZIP32 size limit");
      }
      const checksum = crc32(data);

      const localHeader = Buffer.alloc(30);
      localHeader.writeUInt32LE(LOCAL_FILE_HEADER_SIG, 0);
      localHeader.writeUInt16LE(20, 4); // version needed to extract
      localHeader.writeUInt16LE(UTF8_FLAG, 6);
      localHeader.writeUInt16LE(0, 8); // method: STORED
      localHeader.writeUInt16LE(0, 10); // mod time
      localHeader.writeUInt16LE(0x21, 12); // mod date (1980-01-01)
      localHeader.writeUInt32LE(checksum, 14);
      localHeader.writeUInt32LE(size, 18);
      localHeader.writeUInt32LE(size, 22);
      localHeader.writeUInt16LE(nameBuf.length, 26);
      localHeader.writeUInt16LE(0, 28); // extra len

      fs.writeSync(fd, localHeader);
      fs.writeSync(fd, nameBuf);
      if (size > 0) fs.writeSync(fd, data);

      const central = Buffer.alloc(46);
      central.writeUInt32LE(CENTRAL_DIR_HEADER_SIG, 0);
      central.writeUInt16LE((3 << 8) | 20, 4); // version made by: Unix 2.0
      central.writeUInt16LE(20, 6); // version needed
      central.writeUInt16LE(UTF8_FLAG, 8);
      central.writeUInt16LE(0, 10); // method: STORED
      central.writeUInt16LE(0, 12); // mod time
      central.writeUInt16LE(0x21, 14); // mod date
      central.writeUInt32LE(checksum, 16);
      central.writeUInt32LE(size, 20);
      central.writeUInt32LE(size, 24);
      central.writeUInt16LE(nameBuf.length, 28);
      central.writeUInt16LE(0, 30); // extra len
      central.writeUInt16LE(0, 32); // comment len
      central.writeUInt16LE(0, 34); // disk number start
      central.writeUInt16LE(0, 36); // internal attrs
      central.writeUInt32LE(UNIX_REGULAR_FILE_ATTR >>> 0, 38);
      central.writeUInt32LE(offset >>> 0, 42);
      centralRecords.push(central, nameBuf);

      offset += localHeader.length + nameBuf.length + size;
    }

    const centralDir = Buffer.concat(centralRecords);
    const eocd = Buffer.alloc(22);
    eocd.writeUInt32LE(EOCD_SIG, 0);
    eocd.writeUInt16LE(0, 4);
    eocd.writeUInt16LE(0, 6);
    eocd.writeUInt16LE(entries.length, 8);
    eocd.writeUInt16LE(entries.length, 10);
    eocd.writeUInt32LE(centralDir.length >>> 0, 12);
    eocd.writeUInt32LE(offset >>> 0, 16);
    eocd.writeUInt16LE(0, 20);

    if (centralDir.length > 0) fs.writeSync(fd, centralDir);
    fs.writeSync(fd, eocd);
    succeeded = true;
  } finally {
    fs.closeSync(fd);
    if (!succeeded) {
      fs.rmSync(outputPath, { force: true });
    }
  }
}

export interface ParsedZip {
  entries: ZipReadEntry[];
  readEntry(entry: ZipReadEntry): Buffer;
}

export function readZip(zipPath: string): ParsedZip {
  const buf = fs.readFileSync(zipPath);
  const minEocd = buf.length - 22;
  if (minEocd < 0) throw new Error("Invalid ZIP archive: file too small");

  const searchStart = Math.max(0, buf.length - 65557);
  let eocdOffset = -1;
  for (let pos = minEocd; pos >= searchStart; pos--) {
    if (buf.readUInt32LE(pos) === EOCD_SIG) {
      const commentLen = buf.readUInt16LE(pos + 20);
      if (pos + 22 + commentLen === buf.length) {
        eocdOffset = pos;
        break;
      }
    }
  }
  if (eocdOffset === -1) throw new Error("Invalid ZIP archive: EOCD not found");

  const entryCount = buf.readUInt16LE(eocdOffset + 10);
  const cdSize = buf.readUInt32LE(eocdOffset + 12);
  const cdOffset = buf.readUInt32LE(eocdOffset + 16);
  if (cdOffset + cdSize > eocdOffset) throw new Error("Invalid ZIP archive: central directory out of bounds");

  const entries: ZipReadEntry[] = [];
  let cursor = cdOffset;
  for (let i = 0; i < entryCount; i++) {
    if (cursor + 46 > cdOffset + cdSize || buf.readUInt32LE(cursor) !== CENTRAL_DIR_HEADER_SIG) {
      throw new Error("Invalid ZIP archive: corrupt central directory header");
    }
    const compression = buf.readUInt16LE(cursor + 10);
    const expectedCrc = buf.readUInt32LE(cursor + 16);
    const compressedSize = buf.readUInt32LE(cursor + 20);
    const uncompressedSize = buf.readUInt32LE(cursor + 24);
    const nameLen = buf.readUInt16LE(cursor + 28);
    const extraLen = buf.readUInt16LE(cursor + 30);
    const commentLen = buf.readUInt16LE(cursor + 32);
    const externalAttr = buf.readUInt32LE(cursor + 38);
    const localHeaderOffset = buf.readUInt32LE(cursor + 42);
    const name = buf.subarray(cursor + 46, cursor + 46 + nameLen).toString("utf8");
    const mode = externalAttr >>> 16;
    const isSymlink = (mode & 0o170000) === 0o120000;
    const isDir = name.endsWith("/") || (mode & 0o170000) === 0o040000;

    entries.push({
      name,
      compression,
      crc32: expectedCrc,
      compressedSize,
      uncompressedSize,
      externalAttr,
      localHeaderOffset,
      isDir,
      isSymlink,
    });
    cursor += 46 + nameLen + extraLen + commentLen;
  }

  function readEntry(entry: ZipReadEntry): Buffer {
    const lh = entry.localHeaderOffset;
    if (lh + 30 > buf.length || buf.readUInt32LE(lh) !== LOCAL_FILE_HEADER_SIG) {
      throw new Error(`Invalid ZIP archive: corrupt local header for ${entry.name}`);
    }
    const nameLen = buf.readUInt16LE(lh + 26);
    const extraLen = buf.readUInt16LE(lh + 28);
    const dataStart = lh + 30 + nameLen + extraLen;
    const dataEnd = dataStart + entry.compressedSize;
    if (dataEnd > buf.length) throw new Error(`Invalid ZIP archive: truncated data for ${entry.name}`);
    const raw = buf.subarray(dataStart, dataEnd);
    let data: Buffer;
    if (entry.compression === 0) {
      data = Buffer.from(raw);
    } else if (entry.compression === 8) {
      data = zlib.inflateRawSync(raw);
    } else {
      throw new Error(`Unsupported ZIP compression method ${entry.compression} for ${entry.name}`);
    }
    if (data.length !== entry.uncompressedSize || crc32(data) !== entry.crc32) {
      throw new Error(`ZIP CRC/size mismatch for ${entry.name}`);
    }
    return data;
  }

  return { entries, readEntry };
}
