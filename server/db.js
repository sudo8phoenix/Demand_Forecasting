const fs = require("fs");
const path = require("path");
const initSqlJs = require("sql.js");

async function initDb(dbPath) {
  const SQL = await initSqlJs();
  const resolved = path.resolve(dbPath);
  fs.mkdirSync(path.dirname(resolved), { recursive: true });
  const db = fs.existsSync(resolved) ? new SQL.Database(fs.readFileSync(resolved)) : new SQL.Database();
  return { db, dbPath: resolved };
}

function persist(db, dbPath) {
  fs.mkdirSync(path.dirname(dbPath), { recursive: true });
  fs.writeFileSync(dbPath, Buffer.from(db.export()));
}

function dbRun(db, dbPath, sql, params = []) {
  db.run(sql, params);
  persist(db, dbPath);
}

function dbInsert(db, dbPath, sql, params = []) {
  db.run(sql, params);
  const result = db.exec("SELECT last_insert_rowid()");
  persist(db, dbPath);
  return result[0].values[0][0];
}

function dbGet(db, sql, params = []) {
  const stmt = db.prepare(sql);
  stmt.bind(params);
  const row = stmt.step() ? stmt.getAsObject() : null;
  stmt.free();
  return row;
}

function dbAll(db, sql, params = []) {
  const stmt = db.prepare(sql);
  stmt.bind(params);
  const rows = [];
  while (stmt.step()) rows.push(stmt.getAsObject());
  stmt.free();
  return rows;
}

module.exports = { initDb, persist, dbRun, dbInsert, dbGet, dbAll };
